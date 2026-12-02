"""Core mechanics: a manual, layer-by-layer decoder forward over a Hugging Face
Llama-family model (Qwen2/Qwen2.5, Llama-3.x, Qwen3), a position-indexed KV cache,
RoPE re-rotation of cached keys, and selective recomputation.

Everything goes through ``forward_tokens``: full prefill, chunk encoding, selective
recomputation (EPIC-lite, CacheBlend-lite), question prefill and greedy decoding all
use the same code path, which is validated against the model's own forward in
``tests/``.

Conventions
-----------
* A ``KV`` holds, per layer, keys and values of shape ``[1, H_kv, capacity, head_dim]``
  and a ``length``. Slot ``i`` holds the token at sequence index ``i``. Keys are stored
  already rotated (as HF does) at whatever RoPE position they were *encoded* with;
  that position is usually ``i`` but not for the ``naive`` arm, which is the point.
* Newly computed rows get RoPE position ``slot + pos_offset`` (``pos_offset`` is only
  non-zero when encoding a chunk "as if" it started at another position with no
  preceding text, see ``encode_chunk``).
* Causality is by slot: a row at slot ``i`` attends to slots ``0..i`` of the cache as
  it stands at that layer (reused entries for slots that are not recomputed, freshly
  written entries for slots that are).
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Model wrapper
# ----------------------------------------------------------------------------

_COMPOSABLE_ROPE = {"default", "linear", "llama3", "yarn", None}


@dataclass
class ModelWrap:
    model: torch.nn.Module
    tokenizer: object
    device: torch.device
    dtype: torch.dtype
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    eos_ids: tuple
    _apply_rope: object = field(repr=False, default=None)

    @property
    def inner(self):
        return self.model.model

    @property
    def rotary(self):
        return self.model.model.rotary_emb


def load_model(name: str, device: str = "cpu", dtype: str = "float32", attn_impl: str = "sdpa") -> ModelWrap:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    tdtype = getattr(torch, dtype)
    kw = {"attn_implementation": attn_impl}
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw["dtype" if (major, minor) >= (4, 56) else "torch_dtype"] = tdtype
    model = AutoModelForCausalLM.from_pretrained(name, **kw).to(device).eval()
    tok = AutoTokenizer.from_pretrained(name)
    return wrap_model(model, tok)


def wrap_model(model, tok) -> ModelWrap:
    cfg = model.config
    if getattr(cfg, "use_sliding_window", False):
        raise NotImplementedError("sliding-window attention is not supported by the manual forward")
    attn0 = model.model.layers[0].self_attn
    head_dim = getattr(attn0, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    # Use the model's own RoPE application function (from its modeling module).
    mod = sys.modules[type(attn0).__module__]
    rope_type = getattr(model.model.rotary_emb, "rope_type", "default")
    if rope_type not in _COMPOSABLE_ROPE:
        # dynamic NTK / longrope make the angle depend on sequence length, so
        # R(p+d) = R(d) R(p) does not hold with a fixed table.
        raise NotImplementedError(f"rope_type={rope_type!r}: re-rotation is not a pure composition")
    eos = model.generation_config.eos_token_id
    eos = tuple(eos) if isinstance(eos, (list, tuple)) else (eos,)
    p = next(model.parameters())
    return ModelWrap(
        model=model, tokenizer=tok, device=p.device, dtype=p.dtype,
        n_layers=cfg.num_hidden_layers, n_heads=cfg.num_attention_heads,
        n_kv_heads=cfg.num_key_value_heads, head_dim=head_dim, eos_ids=eos,
        _apply_rope=mod.apply_rotary_pos_emb,
    )


def sync(mw: ModelWrap):
    if mw.device.type == "cuda":
        torch.cuda.synchronize(mw.device)


class Timer:
    def __init__(self, mw):
        self.mw = mw

    def __enter__(self):
        sync(self.mw)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync(self.mw)
        self.dt = time.perf_counter() - self.t0


# ----------------------------------------------------------------------------
# KV cache
# ----------------------------------------------------------------------------

class KV:
    """Position-indexed per-layer KV store with preallocated capacity."""

    def __init__(self, k: list, v: list, length: int):
        self.k, self.v, self.length = k, v, length

    @property
    def capacity(self) -> int:
        return self.k[0].shape[2]

    @classmethod
    def empty(cls, mw: ModelWrap, capacity: int) -> "KV":
        shape = (1, mw.n_kv_heads, max(capacity, 1), mw.head_dim)
        k = [torch.zeros(shape, dtype=mw.dtype, device=mw.device) for _ in range(mw.n_layers)]
        v = [torch.zeros(shape, dtype=mw.dtype, device=mw.device) for _ in range(mw.n_layers)]
        return cls(k, v, 0)

    def ensure(self, capacity: int, slack: int = 64):
        if capacity <= self.capacity:
            return
        extra = capacity - self.capacity + slack
        for i in range(len(self.k)):
            z = self.k[i].new_zeros(self.k[i].shape[:2] + (extra,) + self.k[i].shape[3:])
            self.k[i] = torch.cat([self.k[i], z], 2)
            self.v[i] = torch.cat([self.v[i], z.clone()], 2)

    def slice(self, a: int, b: int) -> "KV":
        return KV([x[:, :, a:b].clone() for x in self.k], [x[:, :, a:b].clone() for x in self.v], b - a)

    def clone(self, extra_capacity: int = 0) -> "KV":
        out = self.slice(0, self.length)
        out.ensure(self.length + extra_capacity, slack=0)
        return out

    @staticmethod
    def concat(parts: Sequence["KV"], extra_capacity: int = 0) -> "KV":
        n_layers = len(parts[0].k)
        k, v = [], []
        for l in range(n_layers):
            kk = [p.k[l][:, :, : p.length] for p in parts]
            vv = [p.v[l][:, :, : p.length] for p in parts]
            if extra_capacity:
                kk.append(kk[0].new_zeros(kk[0].shape[:2] + (extra_capacity,) + kk[0].shape[3:]))
                vv.append(vv[0].new_zeros(vv[0].shape[:2] + (extra_capacity,) + vv[0].shape[3:]))
            k.append(torch.cat(kk, 2))
            v.append(torch.cat(vv, 2))
        return KV(k, v, sum(p.length for p in parts))

    def to_dynamic_cache(self):
        """Export to a transformers DynamicCache (for use with ``model.generate`` /
        ``model(...)``); used in the tests to cross-check the manual forward."""
        from transformers import DynamicCache

        dc = DynamicCache()
        for l in range(len(self.k)):
            dc.update(self.k[l][:, :, : self.length].clone(), self.v[l][:, :, : self.length].clone(), l)
        return dc


# ----------------------------------------------------------------------------
# RoPE re-rotation
# ----------------------------------------------------------------------------

def rope_cos_sin(mw: ModelWrap, positions: torch.Tensor):
    """cos/sin from the model's own rotary module (float32), shape [1, n, head_dim].
    Includes the module's ``attention_scaling`` (1.0 except YaRN-style scaling)."""
    x = torch.zeros(1, dtype=torch.float32, device=mw.device)
    return mw.rotary(x, positions.view(1, -1).to(mw.device))


def rerotate(mw: ModelWrap, K: torch.Tensor, delta: int) -> torch.Tensor:
    """Rotate cached keys (already rotated at positions p) to positions p + delta.

    RoPE is a block-diagonal rotation R(p) with angles p * inv_freq, so
    R(p + delta) = R(delta) R(p): we apply R(delta) with the model's own rotary
    module evaluated at position ``delta``. ``attention_scaling`` is divided out so
    the magnitude scaling (YaRN) is not applied twice. Values are never touched.
    """
    if delta == 0:
        return K
    cos, sin = rope_cos_sin(mw, torch.tensor([delta]))
    s = float(getattr(mw.rotary, "attention_scaling", 1.0))
    cos, sin = cos / s, sin / s
    kf = K.float()
    out, _ = mw._apply_rope(kf, kf, cos, sin)
    return out.to(K.dtype)


def rerotate_kv(mw: ModelWrap, kv: KV, delta: int) -> KV:
    if delta == 0:
        return kv
    return KV([rerotate(mw, k[:, :, : kv.length], delta) for k in kv.k],
              [v[:, :, : kv.length] for v in kv.v], kv.length)


# ----------------------------------------------------------------------------
# Manual forward
# ----------------------------------------------------------------------------

@dataclass
class Blend:
    """CacheBlend-lite selection. Rows flagged in ``candidates`` are recomputed in full
    at layers 0..layer; at ``layer`` the per-token value deviation
    ``sum_{heads,dims} (V_new - V_reused)^2`` is computed and only the top ``ratio``
    fraction of candidates (plus all non-candidate rows) continue to later layers."""
    layer: int
    ratio: float
    candidates: torch.Tensor  # bool [nq]
    selected_slots: Optional[torch.Tensor] = None  # filled in


@dataclass
class Stats:
    """Attention-mass probe: at ``layers``, for query rows flagged in ``rows``, compute
    softmax attention probabilities averaged over heads and rows; record the mass on
    slot 0, on the first slot of each span and on each whole span."""
    layers: Sequence[int]
    rows: torch.Tensor  # bool [nq]
    spans: Sequence[tuple]  # (start, end) slots
    out: dict = field(default_factory=dict)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


@torch.no_grad()
def forward_tokens(
    mw: ModelWrap,
    cache: KV,
    slots: torch.Tensor,
    ids: torch.Tensor,
    *,
    pos_offset: int = 0,
    blend: Optional[Blend] = None,
    stats: Optional[Stats] = None,
    want_logits: bool = True,
    all_logits: bool = False,
    force_mask: bool = False,
    h_in: Optional[torch.Tensor] = None,
    layer_start: int = 0,
    capture: Optional[dict] = None,
):
    """Run the decoder for the query rows ``ids`` placed at cache ``slots``.

    Rows with ``slot < cache.length`` overwrite (recompute) that slot's K/V at every
    layer they reach; rows with ``slot >= cache.length`` are appended and must be
    exactly ``cache.length .. T-1``. ``slots`` must be strictly increasing.
    Returns float32 logits of the last row (or None); ``all_logits=True`` returns
    logits of every row, shape [nq, V]. ``force_mask=True`` uses the explicit-mask
    SDPA path even for a pure causal prefill, so ``full`` is timed on the same kernel
    path as every other arm (``t_rel`` comparability).

    Layer-split reuse (Experiment D): ``capture`` is a dict whose keys are layer
    indices; it is filled with the hidden states ENTERING that layer, shape [nq, D]
    (key 0 = the token embeddings). ``h_in`` ([nq, D]) with ``layer_start=k`` re-enters
    the stack at layer k from stored hidden states: layers < k are skipped (their
    cached K/V are left untouched) and layers k.. run normally, overwriting the rows'
    K/V there. ``h_in`` from layer 0 with ``layer_start=0`` is a normal forward.
    """
    m = mw.model
    slots = slots.to(mw.device).long()
    ids = ids.to(mw.device).long()
    nq = slots.numel()
    if nq == 0:
        return None
    T = max(cache.length, int(slots[-1]) + 1)
    n_app = T - cache.length
    if n_app > 0:
        app = slots[slots >= cache.length]
        assert app.numel() == n_app and int(app[0]) == cache.length, "appended rows must be contiguous"
    cache.ensure(T)
    n_rep = mw.n_heads // mw.n_kv_heads

    if h_in is None:
        assert layer_start == 0, "layer_start > 0 needs the hidden states entering that layer"
        h = m.model.embed_tokens(ids)[None]  # [1, nq, D]
    else:
        assert h_in.shape[0] == nq
        h = h_in.to(device=mw.device, dtype=mw.dtype)[None]
    cos, sin = mw.rotary(h, (slots + pos_offset)[None])
    key_slots = torch.arange(T, device=mw.device)
    pure_causal = bool(nq == T and cache.length == 0) and not force_mask
    mask = None if pure_causal else (key_slots[None, :] <= slots[:, None])  # [nq, T]
    if blend is not None:
        cand = blend.candidates.to(mw.device)
    if stats is not None:
        srows = stats.rows.to(mw.device)

    for li, layer in enumerate(m.model.layers):
        if capture is not None and li in capture:
            capture[li] = h[0].clone()
        if li < layer_start:
            continue
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        q = attn.q_proj(x).view(1, -1, mw.n_heads, mw.head_dim).transpose(1, 2)
        k = attn.k_proj(x).view(1, -1, mw.n_kv_heads, mw.head_dim).transpose(1, 2)
        v = attn.v_proj(x).view(1, -1, mw.n_kv_heads, mw.head_dim).transpose(1, 2)
        if hasattr(attn, "q_norm"):  # Qwen3-style QK norm
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = mw._apply_rope(q, k, cos, sin)

        Kl, Vl = cache.k[li], cache.v[li]
        if blend is not None and li == blend.layer:
            cslots = slots[cand]
            dev = ((v[:, :, cand].float() - Vl[:, :, cslots].float()) ** 2).sum(dim=(0, 1, 3))
            n_keep = int(math.ceil(round(blend.ratio * int(cand.sum()), 6)))  # 0.15*100 -> 15, not 16
            top = torch.topk(dev, n_keep).indices if n_keep > 0 else dev.new_zeros(0, dtype=torch.long)
            keep_c = torch.zeros_like(dev, dtype=torch.bool)
            keep_c[top] = True
            keep = ~cand
            keep[cand] = keep_c
        else:
            keep = None
        Kl.index_copy_(2, slots, k.to(Kl.dtype))
        Vl.index_copy_(2, slots, v.to(Vl.dtype))
        if keep is not None:
            # From here on only kept rows continue (all candidates already got new
            # K/V at layers <= blend.layer).
            blend.selected_slots = slots[keep & cand].clone()
            h, q = h[:, keep], q[:, :, keep]
            slots = slots[keep]
            cos, sin = cos[:, keep], sin[:, keep]
            mask = key_slots[None, :] <= slots[:, None]
            if stats is not None:
                srows = srows[keep]
            cand = cand[keep]
            blend = None  # selection done
            nq = slots.numel()
            if nq == 0:
                return None

        Kr = _repeat_kv(Kl[:, :, :T], n_rep)
        Vr = _repeat_kv(Vl[:, :, :T], n_rep)
        if mask is None:
            o = F.scaled_dot_product_attention(q, Kr, Vr, is_causal=True, scale=attn.scaling)
        else:
            o = F.scaled_dot_product_attention(q, Kr, Vr, attn_mask=mask[None, None], scale=attn.scaling)

        if stats is not None and li in stats.layers and bool(srows.any()):
            qs = q[:, :, srows].float()
            sc = torch.matmul(qs, Kr.float().transpose(-1, -2)) * attn.scaling
            mrows = key_slots[None, :] <= slots[srows][:, None]
            sc = sc.masked_fill(~mrows[None, None], float("-inf"))
            p = torch.softmax(sc, dim=-1).mean(dim=(0, 1, 2))  # [T]
            stats.out[li] = {
                "pos0": float(p[0]),
                "first": [float(p[s]) for s, e in stats.spans],
                "span": [float(p[s:e].sum()) for s, e in stats.spans],
            }

        o = o.transpose(1, 2).reshape(1, nq, -1)
        h = h + attn.o_proj(o)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    cache.length = max(cache.length, T)
    if not want_logits:
        return None
    if all_logits:
        return m.lm_head(m.model.norm(h))[0].float()
    hl = m.model.norm(h[:, -1:])
    return m.lm_head(hl)[0, -1].float()


# ----------------------------------------------------------------------------
# Chunk encoding, assembly, generation
# ----------------------------------------------------------------------------

def encode_chunk(mw: ModelWrap, tokens, start_pos: int = 0, prefix_cache: Optional[KV] = None) -> KV:
    """Encode ``tokens`` and return the KV of the chunk only.

    * ``prefix_cache=None``: the chunk is encoded alone with RoPE positions
      ``start_pos .. start_pos+n-1`` (no preceding text).
    * ``prefix_cache`` given: the chunk attends to it and gets positions
      ``P .. P+n-1`` with ``P = prefix_cache.length`` (``start_pos`` must be 0 or P).
    Returned keys are rotated at the positions they were encoded with.
    """
    ids = torch.as_tensor(tokens, dtype=torch.long)
    n = ids.numel()
    if prefix_cache is None:
        c = KV.empty(mw, n)
        forward_tokens(mw, c, torch.arange(n), ids, pos_offset=start_pos, want_logits=False)
        return c
    P = prefix_cache.length
    assert start_pos in (0, P)
    c = prefix_cache.clone(extra_capacity=n)
    forward_tokens(mw, c, torch.arange(P, P + n), ids, want_logits=False)
    return c.slice(P, P + n)


@torch.no_grad()
def greedy(mw: ModelWrap, cache: KV, first_logits: torch.Tensor, max_new: int = 32,
           pos_offset: int = 0, stop_newline: bool = False):
    """Greedy decode from ``first_logits``. Returns (tokens, nonfinite) where
    ``nonfinite`` is True if the logits of ANY step (first included) had a NaN/inf
    (argmax of NaN logits silently returns token 0, so this must be flagged).
    ``stop_newline``: stop once a generated token contains a newline after some
    non-whitespace text (the newline token itself is dropped). ``pos_offset`` shifts
    RoPE positions of the decoded rows (APE-style parallel arm)."""
    out = []
    nonfinite = not bool(torch.isfinite(first_logits).all())
    tok = int(first_logits.argmax())
    text = ""
    while tok not in mw.eos_ids:
        if stop_newline:
            piece = mw.tokenizer.decode([tok])
            if "\n" in piece and text.strip():
                break
            text += piece
        out.append(tok)
        if len(out) >= max_new:
            break
        lg = forward_tokens(mw, cache, torch.tensor([cache.length]), torch.tensor([tok]), pos_offset=pos_offset)
        nonfinite = nonfinite or not bool(torch.isfinite(lg).all())
        tok = int(lg.argmax())
    return out, nonfinite


def ref_compare(first_logits: torch.Tensor, ref_logp: torch.Tensor) -> dict:
    """First-token comparison of an arm against the ``full`` reference distribution:
    KL(full || arm), log-prob under the arm of full's top-1 token, top-1 agreement."""
    lp = torch.log_softmax(first_logits.float().cpu(), -1)
    rp = ref_logp.float().cpu()
    top = int(rp.argmax())
    kl = float((rp.exp() * (rp - lp)).sum())
    return {"kl_full": max(kl, 0.0), "lp_full_top1": float(lp[top]), "top1_agree": int(lp.argmax()) == top}


@torch.no_grad()
def teacher_forced_logprob(mw: ModelWrap, cache: KV, start: int, first_logits: torch.Tensor,
                           tokens, pos_offset: int = 0) -> float:
    """Mean per-token log-prob of ``tokens`` (full's greedy answer) under the cache
    state at ``start`` (question already prefilled up to ``start``). Overwrites cache
    slots >= start."""
    if not tokens:
        return 0.0
    cache.length = start
    lps = [float(torch.log_softmax(first_logits.float(), -1)[tokens[0]])]
    if len(tokens) > 1:
        lg = forward_tokens(mw, cache, torch.arange(start, start + len(tokens) - 1),
                            torch.tensor(tokens[:-1]), pos_offset=pos_offset, all_logits=True)
        lp = torch.log_softmax(lg, -1)
        lps += [float(lp[i, t]) for i, t in enumerate(tokens[1:])]
    return sum(lps) / len(lps)


def kv_cos_distance(a: KV, b: KV, start: int, end: int):
    """Per-layer mean over slots [start, end) of 1 - cos(a, b), where each slot's
    vector is the concatenation of all KV heads. Returns (k_dist[L], v_dist[L])."""
    kd, vd = [], []
    for l in range(len(a.k)):
        for src, dst, acc in ((a.k[l], b.k[l], kd), (a.v[l], b.v[l], vd)):
            x = src[0, :, start:end].float().transpose(0, 1).reshape(end - start, -1)
            y = dst[0, :, start:end].float().transpose(0, 1).reshape(end - start, -1)
            acc.append(float((1 - F.cosine_similarity(x, y, dim=-1)).mean()))
    return kd, vd
