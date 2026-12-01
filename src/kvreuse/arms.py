"""The arms: how the context cache is assembled before the question is prefilled.

Every arm produces a KV cache for slots [0, E) (system/instruction prefix + chunks);
then ``answer`` prefills the question suffix at slots E.. and decodes greedily.
``full`` is the ground truth; all other arms are compared to it.

Arm names
---------
full            normal prefill of everything (ground truth, cost reference 1.0).
                Timed on the same explicit-mask SDPA path as the other arms.
prefix          [prefix + first reusable chunk] reused as an exact true prefix
                (precomputed), the remaining chunks computed online
naive           chunks encoded independently at position 0, concatenated, NO rotation
rerot           same independent encodings, keys re-rotated to their true positions
epic{k}         rerot + recompute the first k tokens of every reused chunk
sink            each chunk encoded after a CONTENT-FREE prefix (the bare chat-template
                system header: generic system message, no task instruction), then
                re-rotated. Absorbs the attention sink without giving the chunk any
                task-relevant text to attend to.
shared          each chunk encoded after the real system+instruction prefix
                (APE-lite: absorbs the sink AND sees the task instruction; no
                temperature/scale), re-rotated to SEQUENTIAL true positions
parallel        APE's naive parallel encoding (no temperature/scale): the ``shared``
                encodings all kept at positions P.. (delta 0, chunks overlap in
                position); the question is placed right after the LONGEST chunk,
                at position P + max_len (slots stay sequential, positions do not)
blend{r}        rerot + CacheBlend-lite: full recompute of reused tokens at layers
                0..BLEND_LAYER, keep the top r% by value deviation at BLEND_LAYER for
                the remaining layers

Ladder for attributing the gap: rerot -> sink (attention sink) -> shared (instruction
context) -> full (cross-chunk attention). ``parallel`` is the APE baseline.

Reused range: chunks [reuse_from, reuse_to) are the independently cached ones.
Chunks [0, reuse_from) are part of the exact (true-prefix) cache in all reuse arms;
chunks [reuse_to, n) are computed online after the reused ones (they attend to the
reused cache, as a real system would) and count as recomputed. Experiment A reuses
every chunk; B1 reuses only the answer doc.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from .core import (KV, Blend, ModelWrap, Stats, Timer, encode_chunk, forward_tokens, greedy,
                   kv_cos_distance, ref_compare, rerotate_kv, teacher_forced_logprob)
from .prompts import Parts, enc as tok_enc, template_halves

BLEND_LAYER = 1  # first layer at which reused KV can deviate after re-rotation
ARMS_A = ["full", "prefix", "naive", "rerot", "epic2", "epic16", "sink", "shared", "blend5", "blend15"]
ARMS_B1 = ["full", "rerot", "sink", "shared", "blend15"]
ARMS_B2 = ["full", "rerot", "sink", "shared", "parallel", "blend15"]


def stats_layers(n_layers: int):
    return sorted({0, 1, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1})


class Encodings:
    """Lazily computed, offline (cacheable) encodings for one prompt, with timing."""

    def __init__(self, mw: ModelWrap, parts: Parts, reuse_from: int = 0, memo: dict | None = None,
                 reuse_to: int | None = None):
        self.mw, self.p, self.rf = mw, parts, reuse_from
        self.rt = len(parts.chunks) if reuse_to is None else reuse_to
        assert 0 <= self.rf <= self.rt <= len(parts.chunks)
        self._d = {}
        self.t = {}
        # ``memo`` shares chunk encodings across prompts (keyed by kind + token ids):
        # a chunk cached once is reused wherever it is placed (Experiment B1).
        self.memo = memo

    def _get(self, key, fn, memo_key=None):
        store = self.memo if (memo_key is not None and self.memo is not None) else self._d
        k = memo_key if store is self.memo else key
        if k not in store:
            with Timer(self.mw) as tm:
                store[k] = fn()
            self.t[key[0]] = self.t.get(key[0], 0.0) + tm.dt
        return store[k]

    def ids_upto(self, n_chunks):
        out = list(self.p.prefix)
        for c in self.p.chunks[:n_chunks]:
            out += c
        return out

    def sys_prefix(self) -> KV:
        return self._get(("sys",), lambda: encode_chunk(self.mw, self.p.prefix))

    def neutral_ids(self):
        """Content-free prefix: the chat template up to the user turn, generic system
        message, no task instruction."""
        return tok_enc(self.mw.tokenizer, template_halves(self.mw.tokenizer)[0])

    def neutral_prefix(self) -> KV:
        ids = self.neutral_ids()
        return self._get(("neutral",), lambda: encode_chunk(self.mw, ids), ("neutral", tuple(ids)))

    def exact_prefix(self) -> KV:
        if self.rf == 0:
            return self.sys_prefix()
        return self._get(("exact",), lambda: encode_chunk(self.mw, self.ids_upto(self.rf)))

    def prefix_plus_first(self) -> KV:
        return self._get(("prefix1",), lambda: encode_chunk(self.mw, self.ids_upto(self.rf + 1)))

    def indep(self, i) -> KV:
        return self._get(("indep", i), lambda: encode_chunk(self.mw, self.p.chunks[i]),
                         ("indep", tuple(self.p.chunks[i])))

    def sink(self, i) -> KV:
        return self._get(("sink", i),
                         lambda: encode_chunk(self.mw, self.p.chunks[i], prefix_cache=self.neutral_prefix()),
                         ("sink", tuple(self.neutral_ids()), tuple(self.p.chunks[i])))

    def shared(self, i) -> KV:
        return self._get(("shared", i),
                         lambda: encode_chunk(self.mw, self.p.chunks[i], prefix_cache=self.sys_prefix()),
                         ("shared", tuple(self.p.prefix), tuple(self.p.chunks[i])))


@dataclass
class Ctx:
    cache: KV
    t_ctx: float
    n_recomputed: int
    flops_frac: float
    selected: list
    q_pos_offset: int = 0  # RoPE position shift for the question/answer rows


def parse_arm(arm):
    m = re.fullmatch(r"(epic|blend)(\d+)", arm)
    return (m.group(1), int(m.group(2))) if m else (arm, None)


def prepare_context(mw: ModelWrap, parts: Parts, enc: Encodings, arm: str, extra: int = 64) -> Ctx:
    p, rf, rt = parts, enc.rf, enc.rt
    starts, E, P = p.starts, p.ctx_end, len(p.prefix)
    n_ctx = E - P
    all_ids = torch.tensor(p.all_ids()[:E])
    kind, val = parse_arm(arm)
    reused = range(rf, rt)
    E0 = starts[rf] if rf < len(p.chunks) else E   # first reused slot
    E1 = starts[rt] if rt < len(p.chunks) else E   # end of reused slots

    if kind == "full":
        with Timer(mw) as tm:
            c = KV.empty(mw, E + extra)
            forward_tokens(mw, c, torch.arange(E), all_ids, want_logits=False, force_mask=True)
        return Ctx(c, tm.dt, n_ctx, 1.0, [])

    if kind == "prefix":
        pre = enc.prefix_plus_first()
        s1 = pre.length
        with Timer(mw) as tm:
            c = pre.clone(extra_capacity=E - s1 + extra)
            if E > s1:
                forward_tokens(mw, c, torch.arange(s1, E), all_ids[s1:E], want_logits=False)
        return Ctx(c, tm.dt, E - s1, (E - s1) / n_ctx, [])

    # Reuse arms: offline encodings first (not timed as online cost).
    exact = enc.exact_prefix()
    q_off = 0
    if kind == "shared":
        encs = [(enc.shared(i), starts[i] - P) for i in reused]
    elif kind == "sink":
        nP = len(enc.neutral_ids())
        encs = [(enc.sink(i), starts[i] - nP) for i in reused]
    elif kind == "parallel":
        assert rf == 0 and rt == len(p.chunks), "parallel arm: all chunks must be reused"
        encs = [(enc.shared(i), 0) for i in reused]  # all keep positions P..P+len-1
        q_off = (P + max(len(p.chunks[i]) for i in reused)) - E
    else:
        encs = [(enc.indep(i), 0 if kind == "naive" else starts[i]) for i in reused]

    with Timer(mw) as tm:
        pieces = [exact] + [rerotate_kv(mw, kv, d) for kv, d in encs]
        c = KV.concat(pieces, extra_capacity=(E - E1) + extra)
        assert c.length == E1
        n_rec, flops, sel = 0, 0.0, []
        if kind == "epic":
            S = torch.cat([torch.arange(starts[i], starts[i] + min(val, len(p.chunks[i]))) for i in reused])
            forward_tokens(mw, c, S, all_ids[S], want_logits=False)
            n_rec = S.numel()
            flops = n_rec / n_ctx
        elif kind == "blend":
            S = torch.arange(E0, E1)
            b = Blend(layer=BLEND_LAYER, ratio=val / 100.0, candidates=torch.ones(S.numel(), dtype=torch.bool))
            forward_tokens(mw, c, S, all_ids[S], blend=b, want_logits=False)
            sel = b.selected_slots.tolist()
            n_rec = len(sel)
            L = mw.n_layers
            flops = (BLEND_LAYER * S.numel() + (L - BLEND_LAYER) * n_rec) / (L * n_ctx)
        if E > E1:  # chunks after the reused range: computed online on top of it
            forward_tokens(mw, c, torch.arange(E1, E), all_ids[E1:E], want_logits=False)
            n_rec += E - E1
            flops += (E - E1) / n_ctx
    return Ctx(c, tm.dt, n_rec, flops, sel, q_off)


def answer(mw: ModelWrap, cache: KV, E: int, suffix, spans, max_new: int = 32, pos_offset: int = 0,
           ref: dict | None = None, stop_newline: bool = False, keep_logits: bool = False,
           return_logits: bool = False):
    """Prefill the question suffix at slots E.. on ``cache`` and decode greedily.
    Resets ``cache.length`` to E first so a context cache can be reused across questions.

    ``ref`` (from the ``full`` arm: {"logp": first-token log-probs, "tokens": greedy
    answer, "pred": text}) adds the paired, fine-grained measures of distance to full:
    ``kl_full`` = KL(full || arm) on the first generated token, ``lp_full_top1`` =
    log-prob of full's first token, ``top1_agree``, ``same_text`` (whole generation
    equals full's) and ``tf_lp_full`` = mean log-prob of full's whole answer under the
    arm (teacher forced). For ``full`` itself, pass ref=None: the record then carries
    its own reference."""
    cache.length = E
    Q = len(suffix)
    st = Stats(layers=stats_layers(mw.n_layers), rows=torch.ones(Q, dtype=torch.bool), spans=spans)
    with Timer(mw) as tq:
        logits = forward_tokens(mw, cache, torch.arange(E, E + Q), torch.tensor(suffix), stats=st,
                                pos_offset=pos_offset)
    with Timer(mw) as tg:
        out, nonfinite = greedy(mw, cache, logits, max_new=max_new, pos_offset=pos_offset,
                                stop_newline=stop_newline)
    text = mw.tokenizer.decode(out, skip_special_tokens=True)
    rec = {"pred": text, "n_gen": len(out), "t_q": tq.dt, "t_gen": tg.dt, "nonfinite": nonfinite,
           "attn": {str(k): _r(v) for k, v in st.out.items()}}
    own = {"logp": torch.log_softmax(logits.float(), -1).cpu(), "tokens": out, "pred": text}
    r = ref or own
    rec.update(ref_compare(logits, r["logp"]))
    rec["same_text"] = text == r["pred"]
    rec["tf_lp_full"] = teacher_forced_logprob(mw, cache, E + Q, logits, r["tokens"], pos_offset=pos_offset)
    if keep_logits:
        rec["_ref"] = own
    if return_logits:
        rec["first_logits"] = logits
    return rec


def _r(x, nd=5):
    if isinstance(x, float):
        return float(f"{x:.{nd}g}")
    if isinstance(x, list):
        return [_r(y, nd) for y in x]
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    return x


def run_prompt(mw: ModelWrap, parts: Parts, arms, reuse_from: int = 0, max_new: int = 32,
               dist_span=None, enc: Encodings | None = None, reuse_to: int | None = None):
    """Run all arms on one prompt; returns {arm: record}. KV distances are measured
    against the ``full`` context cache over ``dist_span`` (default: the reused chunks)."""
    enc = enc or Encodings(mw, parts, reuse_from, reuse_to=reuse_to)
    starts, E = parts.starts, parts.ctx_end
    spans = [(s, s + len(c)) for s, c in zip(starts, parts.chunks)]
    if dist_span is None:
        a = starts[enc.rf] if enc.rf < len(starts) else E
        b = starts[enc.rt] if enc.rt < len(starts) else E
        dist_span = (a, b)
    order = ["full"] + [a for a in arms if a != "full"]
    full_ctx, out, ref = None, {}, None
    for arm in order:
        ctx = prepare_context(mw, parts, enc, arm)
        if arm == "full":
            full_ctx = ctx
            kd = vd = [0.0] * mw.n_layers
        else:
            kd, vd = kv_cos_distance(ctx.cache, full_ctx.cache, *dist_span)
        ans = answer(mw, ctx.cache, E, parts.suffix, spans, max_new=max_new, pos_offset=ctx.q_pos_offset,
                     ref=ref, keep_logits=(arm == "full"))
        if arm == "full":
            ref = ans.pop("_ref")
        rec = {"arm": arm, **ans, "frac_recomputed": ctx.n_recomputed / max(1, E - len(parts.prefix)),
               "flops_frac": ctx.flops_frac, "t_ctx": ctx.t_ctx, "t_online": ctx.t_ctx + ans["t_q"],
               "kdist": _r(kd), "vdist": _r(vd)}
        if arm.startswith("blend"):
            rec["selected_slots"] = ctx.selected
        out[arm] = rec
        if arm != "full":
            del ctx
    t_full = out["full"]["t_online"]
    for rec in out.values():
        rec["t_rel"] = rec["t_online"] / t_full
    out["_offline"] = dict(enc.t)
    return out
