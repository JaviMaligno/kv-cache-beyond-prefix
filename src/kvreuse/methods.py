"""Three reuse schemes beyond "cache each chunk in isolation" (Experiments C, D, E).

C  stale-context reuse     the passages' K/V are taken from a PREVIOUS call whose
                           prompt differed only in a short volatile header; only the
                           header and the question are recomputed.
D  layer-split reuse       per passage, cache the lower layers (K/V of layers < k and
                           the hidden state entering layer k), computed in isolation;
                           online, run layers k..L-1 for all context tokens with full
                           causal attention across passages.
E  pairwise-additive       K/V(i | everything before) ~= base(i) + sum_j delta(i|j),
                           with base(i) = i encoded alone after the prefix and
                           delta(i|j) = (i encoded as [prefix][j][i]) - base(i).
                           The plain sum overshoots (softmax normalisation); the
                           odds-normalised sum weights each delta by the attention
                           mass recorded in the pair encode. The gate test that
                           measures the omitted interaction directly is in ``gate``.

All three go through ``core.forward_tokens``; exactness is checked in
``tests/test_new_methods.py``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import torch

from . import arms as A
from .arms import BLEND_LAYER, Ctx, Encodings
from .core import KV, Blend, ModelWrap, Timer, forward_tokens, kv_cos_distance, rerotate, rerotate_kv
from .data import contains_words
from .metrics import normalize_answer
from .prompts import Parts

# ----------------------------------------------------------------------------
# Prompts of Experiment C: [system + instruction][volatile header][passages][question]
# ----------------------------------------------------------------------------

C_HEAD = (
    "Answer the question based on the given passages. Only give me the answer and do not "
    "output any other words.\n\nThe request header comes first, then the passages.\n\n"
)
C2_TAIL = (
    "\nAnswer the question. Only give me the answer and do not output any other words.\n\n"
    "Question: {q}\nAnswer:"
)
C3_HEAD = (
    "Answer the question based on the given passages. Follow the format instruction in the "
    "request header.\n\nThe request header comes first, then the passages.\n\n"
)
C3_TAIL = (
    "\nAnswer the question based on the given passages, following the format instruction in the "
    "request header.\n\nQuestion: {q}\nAnswer:"
)
C3_NEUTRAL = "Format: not specified.\n\n"   # control header: the model's default format
C3_FORMATS = {
    "length": {"short": "Format: answer in one word.\n\n", "sentence": "Format: answer in a full sentence.\n\n"},
    "case": {"upper": "Format: answer in UPPERCASE letters only.\n\n",
             "lower": "Format: answer in lowercase letters only.\n\n"},
}


# ----------------------------------------------------------------------------
# C: stale-context reuse
# ----------------------------------------------------------------------------

def stale_call1(mw: ModelWrap, prefix, h_old, chunks, extra: int = 64) -> KV:
    """Call 1: the true computation of [prefix][H_old][passages]. Its passage K/V are
    what a provider would still hold when call 2 arrives with another header."""
    ids = list(prefix) + list(h_old) + [t for c in chunks for t in c]
    c = KV.empty(mw, len(ids) + extra)
    forward_tokens(mw, c, torch.arange(len(ids)), torch.tensor(ids), want_logits=False, force_mask=True)
    return c


def prepare_stale(mw: ModelWrap, prefix, n_h_old: int, h_new, chunks, old: KV, blend_ratio=None,
                  extra: int = 64) -> Ctx:
    """Call 2 context cache for [prefix][H_new][passages], reusing call 1.

    * [prefix]: exact prefix of both calls, reused.
    * [H_new]: recomputed (it only attends to the prefix, so it is exact).
    * [passages]: K/V copied from call 1 AS THEY ARE: they attended to H_old. If the
      header token count changed, their keys are re-rotated by the shift.
    * ``blend_ratio`` r: additionally recompute the passage tokens with the largest
      value deviation at layer BLEND_LAYER (same rule as the ``blend`` arm): all
      passage tokens get fresh K/V at layers 0..BLEND_LAYER, the top r continue.

    ``n_recomputed`` counts header + selected passage tokens; ``flops_frac`` is
    layer-weighted over header + passage tokens (the part an API would recompute today).
    """
    P0, nh = len(prefix), len(h_new)
    n_pass = sum(len(c) for c in chunks)
    e_old = P0 + n_h_old + n_pass
    Pn, E = P0 + nh, P0 + nh + n_pass
    L = mw.n_layers
    flat = torch.tensor([t for c in chunks for t in c])
    with Timer(mw) as tm:
        head = old.slice(0, P0)
        forward_tokens(mw, head, torch.arange(P0, Pn), torch.tensor(list(h_new)), want_logits=False)
        passages = rerotate_kv(mw, old.slice(P0 + n_h_old, e_old), nh - n_h_old)
        c = KV.concat([head, passages], extra_capacity=extra)
        assert c.length == E
        sel = []
        flops = nh / (nh + n_pass)
        if blend_ratio is not None:
            b = Blend(layer=BLEND_LAYER, ratio=blend_ratio, candidates=torch.ones(n_pass, dtype=torch.bool))
            forward_tokens(mw, c, torch.arange(Pn, E), flat, blend=b, want_logits=False)
            sel = b.selected_slots.tolist()
            flops = (L * nh + BLEND_LAYER * n_pass + (L - BLEND_LAYER) * len(sel)) / (L * (nh + n_pass))
    return Ctx(c, tm.dt, nh + len(sel), flops, sel)


def leak_label(pred: str, new: str, old: str) -> str:
    """Which header value the answer contains: 'new', 'old', 'both' or 'neither'.
    Strict: the WHOLE value, as whole words, on LongBench-normalized text."""
    p = normalize_answer(pred)
    has_new = contains_words(p, normalize_answer(new))
    has_old = contains_words(p, normalize_answer(old))
    return "both" if has_new and has_old else "new" if has_new else "old" if has_old else "neither"


def name_tokens(pred: str, new: str, old: str) -> dict:
    """C2 name family, token level: does the answer contain the new / old FIRST or LAST
    name as a whole word. A partial leak ('old first + new last') is visible here."""
    p = normalize_answer(pred)
    (nf, nl), (of, ol) = new.split(" ", 1), old.split(" ", 1)
    has = lambda v: bool(contains_words(p, normalize_answer(v)))
    return {"new_first": has(nf), "new_last": has(nl), "old_first": has(of), "old_last": has(ol)}


def leak_label_lenient(pred: str, new: str, old: str, family: str) -> str:
    """Secondary, lenient label. name family: ANY new / old name token counts (so a
    first-name-only answer is 'new' and any old token is a leak); other families: the
    strict label."""
    if family != "name":
        return leak_label(pred, new, old)
    t = name_tokens(pred, new, old)
    has_new, has_old = t["new_first"] or t["new_last"], t["old_first"] or t["old_last"]
    return "both" if has_new and has_old else "new" if has_new else "old" if has_old else "neither"


def format_class(pred: str, family: str) -> str:
    """Mechanical format check.
    length: 'short' = 1 to 3 words; 'sentence' = at least 5 words, ending in sentence
    punctuation (. ! ?, an optional closing quote/bracket after it) and not starting
    with 'Passage' (a regurgitated passage is not an answer sentence); else 'neither'.
    case: 'upper' / 'lower' if every letter has that case, else 'neither'."""
    if family == "length":
        t = pred.strip()
        n = len(t.split())
        if 1 <= n <= 3:
            return "short"
        ends = t.rstrip("\"')]»”’")[-1:] in (".", "!", "?")
        return "sentence" if n >= 5 and ends and not t.lower().startswith("passage") else "neither"
    letters = [ch for ch in pred if ch.isalpha()]
    if not letters:
        return "neither"
    if all(ch.isupper() for ch in letters):
        return "upper"
    if all(ch.islower() for ch in letters):
        return "lower"
    return "neither"


def follows(pred: str, family: str, new: str, old: str) -> str:
    c = format_class(pred, family)
    return "new" if c == new else "old" if c == old else "neither"


# ----------------------------------------------------------------------------
# D: layer-split reuse
# ----------------------------------------------------------------------------

def split_layers(n_layers: int):
    """k in {6, 12, 18, 24, 30} of 36, scaled proportionally to the model's depth."""
    return sorted({max(1, round(n_layers * f / 6)) for f in (1, 2, 3, 4, 5)})


def parse_split(arm: str):
    m = re.fullmatch(r"split(\d+)(?:b(\d+))?", arm)
    return (int(m.group(1)), int(m.group(2)) / 100 if m.group(2) else None) if m else None


class SplitStore:
    """Offline per-passage store: each passage is encoded in isolation after the shared
    system+instruction prefix (exactly the ``shared`` arm's encoding) and the hidden
    states ENTERING each layer in ``layers`` are kept. A deployed store for split point
    k holds K/V of layers < k plus one hidden-state tensor; here the same pass also
    fills ``enc``'s shared encodings so the ``shared`` arm costs nothing extra."""

    def __init__(self, mw: ModelWrap, parts: Parts, enc: Encodings, layers):
        assert enc.memo is None
        self.layers = sorted({k for k in layers if k < mw.n_layers})
        self.hidden = []
        sysc = enc.sys_prefix()
        P = sysc.length
        with Timer(mw) as tm:
            for i, ch in enumerate(parts.chunks):
                n = len(ch)
                c = sysc.clone(extra_capacity=n)
                cap = {k: None for k in self.layers}
                forward_tokens(mw, c, torch.arange(P, P + n), torch.tensor(ch), want_logits=False, capture=cap)
                enc._d[("shared", i)] = c.slice(P, P + n)
                self.hidden.append(cap)
        enc.t["shared"] = enc.t.get("shared", 0.0) + tm.dt


def prepare_split(mw: ModelWrap, parts: Parts, enc: Encodings, store: SplitStore, k: int, blend_ratio=None,
                  extra: int = 64) -> Ctx:
    """Layers < k: the isolated K/V of every passage, keys re-rotated to the true
    positions (what ``shared`` uses at every layer). Layers k..L-1: recomputed online
    for ALL context tokens, starting from the stored layer-k hidden states, with full
    causal attention across passages (and to the exact prefix). The question later
    reads isolated K/V below k and recomputed K/V from k up.

    ``blend_ratio`` r (split+blend): every context token still runs layer k (that is
    where cross-passage attention first happens); at layer k+1 the value deviation
    against the isolated V is measured and only the top r tokens continue through
    layers k+2..L-1, the rest keep their isolated K/V there.

    flops_frac = (L-k)/L, or (n + (L-k-1) * n_selected) / (L * n) with blend (same
    convention as the ``blend`` arm: the selection layer is charged to selected rows).
    """
    L, P, E, starts = mw.n_layers, len(parts.prefix), parts.ctx_end, parts.starts
    n_ctx = E - P
    ids = torch.tensor(parts.all_ids()[:E])
    encs = [(enc.shared(i), starts[i] - P) for i in range(len(parts.chunks))]
    exact = enc.sys_prefix()
    with Timer(mw) as tm:
        c = KV.concat([exact] + [rerotate_kv(mw, kv, d) for kv, d in encs], extra_capacity=extra)
        n_rec, flops, sel = 0, 0.0, []
        if k < L:
            S = torch.arange(P, E)
            h = torch.cat([store.hidden[i][k] for i in range(len(parts.chunks))], 0)
            if blend_ratio is None:
                forward_tokens(mw, c, S, ids[S], h_in=h, layer_start=k, want_logits=False)
                n_rec, flops = n_ctx, (L - k) / L
            else:
                assert k + 1 < L
                b = Blend(layer=k + 1, ratio=blend_ratio, candidates=torch.ones(n_ctx, dtype=torch.bool))
                forward_tokens(mw, c, S, ids[S], h_in=h, layer_start=k, blend=b, want_logits=False)
                sel = b.selected_slots.tolist()
                n_rec, flops = len(sel), (n_ctx + (L - k - 1) * len(sel)) / (L * n_ctx)
    return Ctx(c, tm.dt, n_rec, flops, sel)


def parse_shared_blend(arm: str):
    m = re.fullmatch(r"shared_blend(\d+)", arm)
    return int(m.group(1)) / 100 if m else None


def prepare_shared_blend(mw: ModelWrap, parts: Parts, enc: Encodings, ratio: float, extra: int = 64) -> Ctx:
    """The TOKEN dial on the same base cache as the split arms (amendment 2026-12-02):
    the ``shared`` encodings (each passage after the system+instruction prefix, keys
    re-rotated) + exactly the ``blend`` arm's selection rule and cost convention: every
    context token is recomputed at layers 0..BLEND_LAYER, the top ``ratio`` by value
    deviation at BLEND_LAYER continue through the remaining layers. ``blend{r}`` does
    the same on the ``rerot`` base (passage encoded alone at position 0, no
    instruction), so split-vs-blend there also changes the base."""
    L, P, E, starts = mw.n_layers, len(parts.prefix), parts.ctx_end, parts.starts
    n_ctx = E - P
    ids = torch.tensor(parts.all_ids()[:E])
    encs = [(enc.shared(i), starts[i] - P) for i in range(len(parts.chunks))]
    exact = enc.sys_prefix()
    with Timer(mw) as tm:
        c = KV.concat([exact] + [rerotate_kv(mw, kv, d) for kv, d in encs], extra_capacity=extra)
        S = torch.arange(P, E)
        b = Blend(layer=BLEND_LAYER, ratio=ratio, candidates=torch.ones(n_ctx, dtype=torch.bool))
        forward_tokens(mw, c, S, ids[S], blend=b, want_logits=False)
        sel = b.selected_slots.tolist()
        flops = (BLEND_LAYER * n_ctx + (L - BLEND_LAYER) * len(sel)) / (L * n_ctx)
    return Ctx(c, tm.dt, len(sel), flops, sel)


# ----------------------------------------------------------------------------
# E: pairwise-additive deltas
# ----------------------------------------------------------------------------

def encode_after(mw: ModelWrap, pre: KV, tokens, pos: int, inplace: bool = False) -> KV:
    """K/V of ``tokens`` appended after ``pre`` (they attend to all of it), encoded at
    RoPE positions ``pos..`` whatever their slot is."""
    n, s = len(tokens), pre.length
    c = pre if inplace else pre.clone(extra_capacity=n)
    forward_tokens(mw, c, torch.arange(s, s + n), torch.tensor(list(tokens)), pos_offset=pos - s,
                   want_logits=False)
    return c.slice(s, s + n)


# ---- odds-normalised sum (second amendment of 2026-12-02) -------------------------

ODDS_EPS = 1e-6   # masses are clamped to [0, 1 - ODDS_EPS]


def odds_weights(m: torch.Tensor, eps: float = ODDS_EPS) -> torch.Tensor:
    """Weights of the odds-normalised sum. ``m``: [S, ...], the attention mass that the
    receiving token puts on source j when j is its ONLY predecessor. With odds
    o_j = m_j / (1 - m_j):  w_j = [o_j / (1 + sum_l o_l)] / m_j
                               = 1 / ((1 - m_j) (1 + sum_l o_l)),
    the second form being finite at m_j = 0. One source gives w = 1."""
    m = m.clamp(0.0, 1.0 - eps)
    a = 1.0 / (1.0 - m)
    return a / (1.0 + (m * a).sum(0, keepdim=True))


def compose_odds(base: torch.Tensor, deltas, masses) -> torch.Tensor:
    """base + sum_j w_j * delta_j. ``deltas[j]`` has base's shape [..., d]; ``masses[j]``
    its shape without the last dimension."""
    w = odds_weights(torch.stack(list(masses)))
    out = base.clone()
    for j, d in enumerate(deltas):
        out = out + w[j].unsqueeze(-1).to(d.dtype) * d
    return out


def layer_mass(M_: torch.Tensor, mode: str = "cum") -> torch.Tensor:
    """Which attention mass weights the K/V delta of layer l. ``M_``: [L, n], the mass
    of each layer's attention on the predecessor (head mean).
    ``cum``  the K/V of layer l are computed from the hidden state ENTERING layer l,
             which the attention of layers 0..l-1 produced: their mean mass (layer 0:
             0, its K/V carry no delta at all). This is what ``odds`` uses.
    ``same`` layer l's own mass (the literal reading; diagnostic ``odds_same``)."""
    if mode == "same":
        return M_
    assert mode == "cum"
    L = M_.shape[0]
    cs = torch.cumsum(M_, 0)
    out = torch.zeros_like(M_)
    if L > 1:
        out[1:] = cs[:-1] / torch.arange(1, L, device=M_.device, dtype=M_.dtype)[:, None]
    return out


class AttnProbe:
    """Attention probabilities of the rows of the LAST ``forward_tokens`` call, without
    touching ``core``: forward hooks on every layer's ``q_proj`` keep the query
    projections; the keys are read from the cache afterwards (at layer l the cache
    holds exactly the keys that layer's attention used).

        with AttnProbe(mw) as probe:
            forward_tokens(mw, cache, slots, ids, pos_offset=...)
            mass = probe.mass(cache, slots, slots + pos_offset, spans)   # [L, H, n, S]
    """

    def __init__(self, mw: ModelWrap):
        self.mw, self.q, self._h = mw, {}, []

    def __enter__(self):
        for li, layer in enumerate(self.mw.model.model.layers):
            self._h.append(layer.self_attn.q_proj.register_forward_hook(
                lambda mod, inp, out, li=li: self.q.__setitem__(li, out.detach())))
        return self

    def __exit__(self, *a):
        for h in self._h:
            h.remove()
        self._h, self.q = [], {}

    @torch.no_grad()
    def mass(self, cache: KV, slots: torch.Tensor, positions: torch.Tensor, spans) -> torch.Tensor:
        """Per layer and head, the softmax mass each row puts on each (start, end) slot
        span: float32 [L, H, n, len(spans)]. Causal by slot, like the forward."""
        mw = self.mw
        slots, positions = slots.to(mw.device).long(), positions.to(mw.device).long()
        n, T = slots.numel(), int(slots[-1]) + 1
        if not spans:
            return torch.zeros(mw.n_layers, mw.n_heads, n, 0)
        n_rep = mw.n_heads // mw.n_kv_heads
        cos, sin = mw.rotary(self.q[0], positions[None])
        allowed = torch.arange(T, device=mw.device)[None, :] <= slots[:, None]
        out = []
        for li, layer in enumerate(mw.model.model.layers):
            attn = layer.self_attn
            q = self.q[li]
            assert q.shape[1] == n, "the probe holds another forward's rows"
            q = q.view(1, n, mw.n_heads, mw.head_dim).transpose(1, 2)
            if hasattr(attn, "q_norm"):
                q = attn.q_norm(q)
            q, _ = mw._apply_rope(q, q, cos, sin)
            K = cache.k[li][:, :, :T]
            K = K if n_rep == 1 else K.repeat_interleave(n_rep, dim=1)
            sc = torch.matmul(q.float(), K.float().transpose(-1, -2)) * attn.scaling
            p = torch.softmax(sc.masked_fill(~allowed[None, None], float("-inf")), dim=-1)[0]
            out.append(torch.stack([p[:, :, a:b].sum(-1) for a, b in spans], -1))
        return torch.stack(out)


class PairStore:
    """What a deployed pair store would hold for the ADJACENT scheme, keyed by token
    ids so that a pair is found again wherever the two passages sit (dynamic few-shot:
    the same ordered pair recurs across prompt assemblies).
    (i, j)    -> raw delta of i after j at the common position (K, V per layer), the
                 attention mass of i's tokens on j [L, n] and its per-head mean [L, H]
    (i, n_j)  -> gap-only delta of i moved n_j positions (the positional control)
    Tensors are kept on the CPU. One store serves ONE prefix."""

    def __init__(self):
        self.pairs, self.gaps, self.prefix = {}, {}, None

    def __len__(self):
        return len(self.pairs)

    def mass(self, i_tokens, j_tokens) -> torch.Tensor:
        return self.pairs[(tuple(i_tokens), tuple(j_tokens))][2]


ADD_VARIANTS = ("base", "all", "mean", "top1", "top2", "gap", "c_all", "c_mean", "c_top1", "cg_all",
                "odds", "odds_top2", "odds_same")
TG_VARIANTS = ("base", "all", "mean", "top1", "top2", "odds")


@dataclass
class AddResult:
    caches: dict                     # variant -> context KV for slots [0, E)
    resid: dict                      # variant -> {"k": [L], "v": [L]} relative squared error
    scores: list                     # m x m, row i | col j: the score top-k and the graph use
                                     # (adj with the gap control: CONTENT delta; else the raw delta)
    scores_raw: list = None          # m x m: relative value norm of the raw pair delta
    scores_gap: list = None          # m x m: same for the gap-only delta (i moved len(j) away, no j)
    n_pairs: int = 0                 # pair encodes done (each = len(chunk i) token-forwards)
    pair_tokens: int = 0
    n_gap: int = 0                   # gap-only control encodes (adj only; same unit)
    gap_tokens: int = 0
    base_tokens: int = 0             # extra base encodes (true-gap variant only)
    t_pairs: float = 0.0
    top: list = field(default_factory=list)   # per chunk: predecessors ranked by ``scores``
    mass: list = None                # m x m: attention mass of i's tokens on j in the pair encode
                                     # (mean over layers, heads and tokens)
    top_odds: list = field(default_factory=list)   # per chunk: predecessors ranked by ``mass`` (= by odds)
    mass_head: list = None           # [L][H]: that mass per layer and head, mean over the pairs used
    n_pair_hits: int = 0             # pairs / gap-only controls taken from a ``PairStore``
    n_gap_hits: int = 0


def additive_kv(mw: ModelWrap, parts: Parts, enc: Encodings, true_cache: KV | None = None, gap: str = "adj",
                matrix: bool = False, variants=None, gap_control: bool = True, extra: int = 64,
                store: PairStore | None = None) -> AddResult:
    """Assemble the context K/V of every chunk i as base(i) + (a sum of) pair deltas.

    Definitions (P = prefix length, n_j = len(chunk j), s_i = true start of chunk i):

    * ``gap="adj"`` (the cacheable scheme: nothing depends on where i and j end up).
      base(i)   = K/V of i encoded as [prefix][i], i at positions P.. (= ``shared``).
      pair(i|j) = K/V of i encoded as [prefix][j][i]: j at P.., i RIGHT AFTER j, at
                  positions P+n_j.. (j's own K/V there are base(j), reused).
      Keys are brought to a COMMON position before subtracting: pair keys are rotated
      by -n_j so that i sits at P.. as in base. d_raw(i|j) = R(-n_j) K_pair - K_base for
      keys, V_pair - V_base for values. Sums are formed at the common position and
      rotated ONCE by s_i - P to the true position (rotation is linear).

      THE RAW DELTA IS NOT ONLY THE EFFECT OF j (amendment 2026-12-02). In the pair,
      i also sits n_j positions farther from the prefix than in base(i), and under
      RoPE that alone changes its K/V. With ``gap_control`` the positional part is
      measured and removed:
      gaponly(i, n_j) = K/V of i encoded as [prefix][--- n_j empty positions ---][i]
                        (i at P+n_j.., attending to the prefix only), rotated by -n_j;
      d_gap(i|j) = gaponly(i, n_j) - base(i)          the positional term
      d_c(i|j)   = d_raw(i|j) - d_gap(i|j)            the CONTENT delta: pair minus
                   the same passage at the same position without j.
      One extra encode of i per (i, j). Scores, top-k and the dependency graph use d_c.

      Remaining gap mismatch, stated plainly: the pair is encoded with j adjacent to
      i, while in the real prompt j usually ends farther back (other passages in
      between). d_c(i|j) is the effect of j AT DISTANCE ZERO standing in for its effect
      at the true distance; and the true prompt has ONE gap term (i is s_i - P away
      from the prefix), which no single adjacent pair reproduces.
    * ``gap="true"`` (upper bound for both mismatches; not cacheable across prompts):
      base(i) = i after the prefix at its true positions s_i..; pair(i|j) = i at s_i..
      attending to the prefix and to j encoded at its true positions s_j.. (positions
      in between are simply empty). No rotation and no positional term: the delta is
      already a content delta. Only j < i exists.

    Variants (per chunk i, predecessors j < i; R = sum of d_raw, G = sum of d_gap):
      base    no delta
      all     base + R            every raw delta: the positional term enters i times
      mean    base + R / i
      top1 / top2   base + the raw delta of the 1 / 2 predecessors with the largest
              score (content score when the gap control is on)
      adj with the gap control only:
      gap     base + G / i        CONTROL: the mean positional term, no content at all
      c_all   base + (R - G)      every content delta, no positional term
      c_mean  base + (R - G) / i
      c_top1  base + the content delta of the top-1 predecessor
      cg_all  base + G / i + (R - G)   one positional term + every content delta: the
              additive hypothesis with the gap counted once, as in the real prompt
      both schemes (second amendment of 2026-12-02; no gap control needed):
      odds    base + sum_j w_j d_raw(i|j), the odds-normalised sum: w_j from the
              attention mass of i's tokens on j in the pair encode (``odds_weights``),
              per token and per layer, layer l using the mean mass of layers < l
              (``layer_mass``). One predecessor: w = 1.
      adj only:
      odds_top2   the same over the two predecessors with the largest mean mass
      odds_same   diagnostic: layer l weighted with its OWN mass
    Score of (i|j): sqrt of the layer-mean of ||dV_l||^2 / ||V_base,l||^2 (relative
    value-delta norm), for the raw, gap-only and content deltas.

    ``store`` (adj only): a ``PairStore`` shared across prompts; pairs and gap-only
    controls found there are not encoded again (``n_pair_hits``, ``n_gap_hits``).

    ``matrix=True`` (adj only) also encodes pairs with j AFTER i in the prompt, to fill
    the full m x m score matrices; those never enter the sums.

    ``variants``: which caches to build (default: all of the scheme). Residuals are
    always computed for every variant of the scheme when ``true_cache`` (the full
    prefill) is given: per layer, over the tokens of chunks 1..m-1 (those with a
    predecessor), sum ||X - X_true||^2 / sum ||X_true||^2; plus ``oracle1`` = the
    single raw pair delta that minimises the value residual (chosen WITH the truth: a
    bound on what one pair can do).
    """
    assert gap in ("adj", "true") and not (matrix and gap == "true") and not (store is not None and gap == "true")
    ctrl = gap_control and gap == "adj"
    scheme = [v for v in (ADD_VARIANTS if gap == "adj" else TG_VARIANTS)
              if ctrl or v not in ("gap", "c_all", "c_mean", "c_top1", "cg_all")]
    variants = scheme if variants is None else list(variants)
    assert set(variants) <= set(scheme), (variants, scheme)
    P, starts, chunks, L = len(parts.prefix), parts.starts, parts.chunks, mw.n_layers
    m = len(chunks)
    sysc = enc.sys_prefix()
    grid = lambda: [[None] * m for _ in range(m)]
    res = AddResult(caches={}, resid={}, scores=grid(), scores_raw=grid(), scores_gap=grid() if ctrl else None,
                    mass=grid())
    tbase = {}
    modes = ("cum", "same") if gap == "adj" else ("cum",)
    mh_sum, mh_n = torch.zeros(L, mw.n_heads), 0
    if store is not None:
        assert store.prefix in (None, tuple(parts.prefix)), "one PairStore serves one prefix"
        store.prefix = tuple(parts.prefix)
    dev = mw.device
    wide = lambda x: x[None, None, :, None]     # [n] -> broadcast over heads and dims

    def base(i) -> KV:
        if gap == "adj" or starts[i] == P:
            return enc.shared(i)
        if i not in tbase:
            tbase[i] = encode_after(mw, sysc, chunks[i], pos=starts[i])
            res.base_tokens += len(chunks[i])
        return tbase[i]

    def pair(i, j):
        """K/V of i after j, and the attention mass of i's rows on j: [L, H, n]."""
        bj = base(j)
        n = len(chunks[i])
        pre = KV.concat([sysc, bj], extra_capacity=n)
        pos = P + bj.length if gap == "adj" else starts[i]
        s = pre.length
        kv = encode_after(mw, pre, chunks[i], pos=pos, inplace=True)
        mass = probe.mass(pre, torch.arange(s, s + n), torch.arange(pos, pos + n), [(P, s)])[..., 0]
        return kv, mass

    f = lambda x: x.float()
    sq = lambda x: float(f(x).pow(2).sum())
    pieces = {v: [] for v in variants}
    names = scheme + ["oracle1"]
    num = {v: {"k": [0.0] * L, "v": [0.0] * L} for v in names}
    den = {"k": [0.0] * L, "v": [0.0] * L}

    with Timer(mw) as tm, AttnProbe(mw) as probe:
        for i in range(m):
            b = base(i)
            n, s = b.length, starts[i]
            cp = P if gap == "adj" else s          # common position of chunk i
            bK = [b.k[l][:, :, :n] for l in range(L)]
            bV = [b.v[l][:, :, :n] for l in range(L)]
            nV = [max(sq(x), 1e-30) for x in bV]
            rel = lambda dV: math.sqrt(sum(sq(dV[l]) / nV[l] for l in range(L)) / L)
            if true_cache is not None:
                tK = [rerotate(mw, true_cache.k[l][:, :, s:s + n], cp - s) for l in range(L)]
                tV = [true_cache.v[l][:, :, s:s + n] for l in range(L)]
            zeros = lambda: ([torch.zeros_like(x) for x in bK], [torch.zeros_like(x) for x in bV])
            (sumK, sumV), (gsK, gsV) = zeros(), zeros()
            fz = lambda: ([torch.zeros_like(x, dtype=torch.float32) for x in bK],
                          [torch.zeros_like(x, dtype=torch.float32) for x in bV])
            acc = {md: fz() for md in modes}                       # sum_j d_j / (1 - m_j), float32
            osum = {md: torch.zeros(L, n, device=dev) for md in modes}   # sum_j o_j
            top, topo, best = [], [], None
            js = list(range(i)) + ([j for j in range(i + 1, m)] if matrix else [])
            for j in js:
                back = -base(j).length if gap == "adj" else 0
                pkey = (tuple(chunks[i]), tuple(chunks[j]))
                if store is not None and pkey in store.pairs:
                    dK, dV, Mj, Mh = store.pairs[pkey]
                    dK, dV, Mj = [x.to(dev) for x in dK], [x.to(dev) for x in dV], Mj.to(dev)
                    res.n_pair_hits += 1
                else:
                    pk, mass = pair(i, j)
                    res.n_pairs += 1
                    res.pair_tokens += n
                    dK = [rerotate(mw, pk.k[l][:, :, :n], back) - bK[l] for l in range(L)]
                    dV = [pk.v[l][:, :, :n] - bV[l] for l in range(L)]
                    Mj, Mh = mass.mean(1), mass.mean(2).cpu()      # [L, n] head mean; [L, H] token mean
                    del pk, mass
                    if store is not None:
                        store.pairs[pkey] = ([x.cpu() for x in dK], [x.cpu() for x in dV], Mj.cpu(), Mh)
                res.scores_raw[i][j] = score = rel(dV)
                res.mass[i][j] = mscore = float(Mj.mean())
                gK = gV = None
                if ctrl:
                    gkey = (tuple(chunks[i]), -back)
                    if store is not None and gkey in store.gaps:
                        gK, gV = ([x.to(dev) for x in y] for y in store.gaps[gkey])
                        res.n_gap_hits += 1
                    else:
                        go = encode_after(mw, sysc, chunks[i], pos=P - back)   # i alone, len(j) positions later
                        res.n_gap += 1
                        res.gap_tokens += n
                        gK = [rerotate(mw, go.k[l][:, :, :n], back) - bK[l] for l in range(L)]
                        gV = [go.v[l][:, :, :n] - bV[l] for l in range(L)]
                        del go
                        if store is not None:
                            store.gaps[gkey] = ([x.cpu() for x in gK], [x.cpu() for x in gV])
                    res.scores_gap[i][j] = rel(gV)
                    score = rel([a - g for a, g in zip(dV, gV)])
                res.scores[i][j] = score
                if j > i:
                    continue
                mh_sum += Mh
                mh_n += 1
                for md in modes:
                    ml = layer_mass(Mj, md).clamp(0.0, 1.0 - ODDS_EPS)
                    a = 1.0 / (1.0 - ml)
                    osum[md] += ml * a
                    for l in range(L):
                        acc[md][0][l] += dK[l].float() * wide(a[l])
                        acc[md][1][l] += dV[l].float() * wide(a[l])
                topo.append((mscore, j, dK, dV, Mj))
                topo.sort(key=lambda x: -x[0])
                del topo[2:]
                for l in range(L):
                    sumK[l] += dK[l]
                    sumV[l] += dV[l]
                    if ctrl:
                        gsK[l] += gK[l]
                        gsV[l] += gV[l]
                if true_cache is not None:
                    eK = [sq(bK[l] + dK[l] - tK[l]) for l in range(L)]
                    eV = [sq(bV[l] + dV[l] - tV[l]) for l in range(L)]
                    tot = sum(eV[l] / max(sq(tV[l]), 1e-30) for l in range(L))
                    if best is None or tot < best[0]:
                        best = (tot, eK, eV, j)
                top.append((score, j, dK, dV, gK, gV))
                top.sort(key=lambda x: -x[0])
                del top[2:]
            res.top.append([j for _, j, *_ in top])
            res.top_odds.append([j for _, j, *_ in topo])

            def build(v):
                add = lambda X, D, w=1.0: [a + d * w for a, d in zip(X, D)]
                if v == "base" or i == 0:
                    return bK, bV
                if v in ("odds", "odds_same"):
                    md = "cum" if v == "odds" else "same"
                    den_ = 1.0 + osum[md]
                    return ([(bK[l].float() + acc[md][0][l] / wide(den_[l])).to(bK[l].dtype) for l in range(L)],
                            [(bV[l].float() + acc[md][1][l] / wide(den_[l])).to(bV[l].dtype) for l in range(L)])
                if v == "odds_top2":
                    w = odds_weights(torch.stack([layer_mass(Mj, "cum") for *_, Mj in topo]))   # [S, L, n]
                    K, V = [x.float() for x in bK], [x.float() for x in bV]
                    for s_, (_, _, dK, dV, _) in enumerate(topo):
                        K = [K[l] + dK[l].float() * wide(w[s_, l]) for l in range(L)]
                        V = [V[l] + dV[l].float() * wide(w[s_, l]) for l in range(L)]
                    return [x.to(bK[0].dtype) for x in K], [x.to(bV[0].dtype) for x in V]
                if v == "all":
                    return add(bK, sumK), add(bV, sumV)
                if v == "mean":
                    return add(bK, sumK, 1 / i), add(bV, sumV, 1 / i)
                if v == "gap":
                    return add(bK, gsK, 1 / i), add(bV, gsV, 1 / i)
                if v in ("c_all", "c_mean"):
                    w = 1.0 if v == "c_all" else 1 / i
                    return add(add(bK, sumK, w), gsK, -w), add(add(bV, sumV, w), gsV, -w)
                if v == "cg_all":
                    return add(add(bK, sumK), gsK, 1 / i - 1), add(add(bV, sumV), gsV, 1 / i - 1)
                if v == "c_top1":
                    _, _, dK, dV, gK, gV = top[0]
                    return add(add(bK, dK), gK, -1.0), add(add(bV, dV), gV, -1.0)
                K, V = list(bK), list(bV)
                for _, _, dK, dV, _, _ in top[: int(v[3:])]:
                    K, V = add(K, dK), add(V, dV)
                return K, V

            for v in scheme:
                if v not in variants and (true_cache is None or i == 0):
                    continue
                K, V = build(v)
                if true_cache is not None and i > 0:
                    for l in range(L):
                        num[v]["k"][l] += sq(K[l] - tK[l])
                        num[v]["v"][l] += sq(V[l] - tV[l])
                if v in variants:
                    pieces[v].append(KV([rerotate(mw, x, s - cp) for x in K], list(V), n))
                del K, V
            if true_cache is not None and i > 0:
                for l in range(L):
                    den["k"][l] += sq(tK[l])
                    den["v"][l] += sq(tV[l])
                    num["oracle1"]["k"][l] += best[1][l]
                    num["oracle1"]["v"][l] += best[2][l]
            del top, topo, acc, osum, sumK, sumV, gsK, gsV
    res.t_pairs = tm.dt
    res.mass_head = (mh_sum / max(mh_n, 1)).tolist()
    for v in variants:
        res.caches[v] = KV.concat([sysc] + pieces[v], extra_capacity=extra)
    if true_cache is not None and m > 1:
        res.resid = {v: {x: [num[v][x][l] / max(den[x][l], 1e-30) for l in range(L)] for x in ("k", "v")}
                     for v in names}
    return res


# ----------------------------------------------------------------------------
# Running arms on one prompt (generalises arms.run_prompt to custom builders)
# ----------------------------------------------------------------------------

def run_arms(mw: ModelWrap, parts: Parts, arms, build, max_new: int = 32, dist_span=None):
    """``build(arm, full_ctx)`` returns a ``Ctx`` (``full`` is always built first, with
    full_ctx=None). Records are the same as ``arms.run_prompt``'s, plus the raw
    ``n_recomputed``."""
    starts, E, P = parts.starts, parts.ctx_end, len(parts.prefix)
    spans = [(s, s + len(c)) for s, c in zip(starts, parts.chunks)]
    dist_span = dist_span or (P, E)
    out, full_ctx, ref = {}, None, None
    for arm in ["full"] + [a for a in arms if a != "full"]:
        ctx = build(arm, full_ctx)
        if arm == "full":
            full_ctx = ctx
            kd = vd = [0.0] * mw.n_layers
        else:
            kd, vd = kv_cos_distance(ctx.cache, full_ctx.cache, *dist_span)
        ans = A.answer(mw, ctx.cache, E, parts.suffix, spans, max_new=max_new, pos_offset=ctx.q_pos_offset,
                       ref=ref, keep_logits=(arm == "full"))
        if arm == "full":
            ref = ans.pop("_ref")
        rec = {"arm": arm, **ans, "n_recomputed": ctx.n_recomputed,
               "frac_recomputed": ctx.n_recomputed / max(1, E - P), "flops_frac": ctx.flops_frac,
               "t_ctx": ctx.t_ctx, "t_online": ctx.t_ctx + ans["t_q"], "kdist": A._r(kd), "vdist": A._r(vd)}
        if ctx.selected:
            rec["n_selected"] = len(ctx.selected)
        out[arm] = rec
        if arm != "full":
            del ctx
    t_full = out["full"]["t_online"]
    for rec in out.values():
        rec["t_rel"] = rec["t_online"] / t_full
    return out, ref


STALE_ARMS = ["full", "stale", "stale_blend5", "rerot", "old"]


def run_stale_item(mw: ModelWrap, prefix, h_old, h_new, chunks, suffix, arms=STALE_ARMS, max_new: int = 32,
                   h_default=None):
    """One two-call item of Experiment C. Arms, all answering call 2 (header H_new):

    full          true computation with H_new (reference)
    stale         passages reused from call 1 (they read H_old); header + question new
    stale_blend5  stale + the 5 % of passage tokens with the largest KV deviation
    rerot         passages cached in ISOLATION, re-rotated (prefix + header exact)
    old           call 1's own cache and header (H_old) answering the same question: the
                  distance between two TRUE computations whose headers differ, i.e. the
                  yardstick for how much the header edit itself moves the answer
    default       (C3, needs ``h_default``) a TRUE computation with a neutral header that
                  carries no format instruction: the model's default format, against
                  which "followed the old instruction" is told apart from "ignored the
                  header"

    Costs are fractions of header + passage tokens (what follows the edit and an API
    recomputes today); K/V distances are over the passage tokens, against ``full``.
    """
    P0, nh, n_pass = len(prefix), len(h_new), sum(len(c) for c in chunks)
    with Timer(mw) as t1:
        old = stale_call1(mw, prefix, h_old, chunks)
    parts = Parts(prefix=list(prefix) + list(h_new), chunks=chunks, suffix=suffix)
    enc = Encodings(mw, parts)

    def build(arm, full_ctx):
        if arm == "stale":
            return prepare_stale(mw, prefix, len(h_old), h_new, chunks, old)
        m = re.fullmatch(r"stale_blend(\d+)", arm)
        if m:
            return prepare_stale(mw, prefix, len(h_old), h_new, chunks, old, blend_ratio=int(m.group(1)) / 100)
        return A.prepare_context(mw, parts, enc, arm)

    out, ref = run_arms(mw, parts, [a for a in arms if a != "old"], build, max_new=max_new,
                        dist_span=(P0 + nh, parts.ctx_end))
    denom = nh + n_pass
    for arm, rec in out.items():
        if arm == "full":
            rec["frac_recomputed"] = rec["flops_frac"] = 1.0
        elif arm.startswith("stale"):
            rec["frac_recomputed"] = rec["n_recomputed"] / denom
        else:  # isolated caches: the header is new, so it is computed online too
            rec["frac_recomputed"] = rec["flops_frac"] = (nh + rec["n_recomputed"]) / denom
    def true_answer(cache, nh_x):
        s0 = P0 + nh_x
        spans, st = [], s0
        for c in chunks:
            spans.append((st, st + len(c)))
            st += len(c)
        ans = A.answer(mw, cache, s0 + n_pass, suffix, spans, max_new=max_new, ref=ref)
        return {**ans, "n_recomputed": 0, "frac_recomputed": 0.0, "flops_frac": 0.0, "t_ctx": 0.0,
                "t_online": ans["t_q"], "t_rel": ans["t_q"] / out["full"]["t_online"]}

    if "old" in arms:
        out["old"] = {"arm": "old", **true_answer(old, len(h_old)),
                      "kdist": out["stale"]["kdist"] if "stale" in out else None,
                      "vdist": out["stale"]["vdist"] if "stale" in out else None}
    if "default" in arms:
        assert h_default is not None
        dc = stale_call1(mw, prefix, h_default, chunks)
        out["default"] = {"arm": "default", **true_answer(dc, len(h_default)), "kdist": None, "vdist": None}
        del dc
    info = {"n_header_old": len(h_old), "n_header_new": nh, "shift": nh - len(h_old), "passage_tokens": n_pass,
            "offline_s": {"call1": t1.dt, **enc.t}}
    return out, info
