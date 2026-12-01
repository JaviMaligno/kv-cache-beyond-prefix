"""The arms: how the context cache is assembled before the question is prefilled.

Every arm produces a KV cache for slots [0, E) (system/instruction prefix + chunks);
then ``answer`` prefills the question suffix at its true positions E.. and decodes
greedily. ``full`` is the ground truth; all other arms are compared to it.

Arm names
---------
full            normal prefill of everything (ground truth, cost reference 1.0)
prefix          [prefix + first reusable chunk] reused as an exact true prefix
                (precomputed), the remaining chunks computed online
naive           chunks encoded independently at position 0, concatenated, NO rotation
rerot           same independent encodings, keys re-rotated to their true positions
epic{k}         rerot + recompute the first k tokens of every reused chunk
shared          each chunk encoded after the shared system/instruction prefix
                (APE-lite: absorbs the attention sink; no temperature/scale), re-rotated
blend{r}        rerot + CacheBlend-lite: full recompute of reused tokens at layers
                0..BLEND_LAYER, keep the top r% by value deviation at BLEND_LAYER for
                the remaining layers

``reuse_from``: chunks [0, reuse_from) are part of the exact (true-prefix) cache in all
reuse arms (Experiment B1 puts the neighbours there); chunks >= reuse_from are the
independently cached ones.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from .core import (KV, Blend, ModelWrap, Stats, Timer, encode_chunk, forward_tokens,
                   greedy, kv_cos_distance, rerotate_kv)
from .prompts import Parts

BLEND_LAYER = 1  # first layer at which reused KV can deviate after re-rotation
ARMS_A = ["full", "prefix", "naive", "rerot", "epic2", "epic16", "shared", "blend5", "blend15"]
ARMS_B1 = ["full", "rerot", "shared", "blend15"]
ARMS_B2 = ["full", "rerot", "shared", "blend15"]


def stats_layers(n_layers: int):
    return sorted({0, 1, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1})


class Encodings:
    """Lazily computed, offline (cacheable) encodings for one prompt, with timing."""

    def __init__(self, mw: ModelWrap, parts: Parts, reuse_from: int = 0, memo: dict | None = None):
        self.mw, self.p, self.rf = mw, parts, reuse_from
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

    def exact_prefix(self) -> KV:
        if self.rf == 0:
            return self.sys_prefix()
        return self._get(("exact",), lambda: encode_chunk(self.mw, self.ids_upto(self.rf)))

    def prefix_plus_first(self) -> KV:
        return self._get(("prefix1",), lambda: encode_chunk(self.mw, self.ids_upto(self.rf + 1)))

    def indep(self, i) -> KV:
        return self._get(("indep", i), lambda: encode_chunk(self.mw, self.p.chunks[i]),
                         ("indep", tuple(self.p.chunks[i])))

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


def parse_arm(arm):
    m = re.fullmatch(r"(epic|blend)(\d+)", arm)
    return (m.group(1), int(m.group(2))) if m else (arm, None)


def prepare_context(mw: ModelWrap, parts: Parts, enc: Encodings, arm: str, extra: int = 64) -> Ctx:
    p, rf = parts, enc.rf
    starts, E, P = p.starts, p.ctx_end, len(p.prefix)
    n_ctx = E - P
    all_ids = torch.tensor(p.all_ids()[:E])
    kind, val = parse_arm(arm)
    reused = range(rf, len(p.chunks))
    E0 = starts[rf] if rf < len(p.chunks) else E

    if kind == "full":
        with Timer(mw) as tm:
            c = KV.empty(mw, E + extra)
            forward_tokens(mw, c, torch.arange(E), all_ids, want_logits=False)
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
    if kind == "shared":
        encs = [(enc.shared(i), starts[i] - P) for i in reused]
    else:
        encs = [(enc.indep(i), 0 if kind == "naive" else starts[i]) for i in reused]

    with Timer(mw) as tm:
        pieces = [exact] + [rerotate_kv(mw, kv, d) for kv, d in encs]
        c = KV.concat(pieces, extra_capacity=extra)
        assert c.length == E
        n_rec, flops, sel = 0, 0.0, []
        if kind == "epic":
            S = torch.cat([torch.arange(starts[i], starts[i] + min(val, len(p.chunks[i]))) for i in reused])
            forward_tokens(mw, c, S, all_ids[S], want_logits=False)
            n_rec = S.numel()
            flops = n_rec / n_ctx
        elif kind == "blend":
            S = torch.arange(E0, E)
            b = Blend(layer=BLEND_LAYER, ratio=val / 100.0, candidates=torch.ones(S.numel(), dtype=torch.bool))
            forward_tokens(mw, c, S, all_ids[S], blend=b, want_logits=False)
            sel = b.selected_slots.tolist()
            n_rec = len(sel)
            L = mw.n_layers
            flops = (BLEND_LAYER * S.numel() + (L - BLEND_LAYER) * n_rec) / (L * n_ctx)
    return Ctx(c, tm.dt, n_rec, flops, sel)


def answer(mw: ModelWrap, cache: KV, E: int, suffix, spans, max_new: int = 32):
    """Prefill the question suffix at slots E.. on ``cache`` and decode greedily.
    Resets ``cache.length`` to E first so a context cache can be reused across questions."""
    cache.length = E
    Q = len(suffix)
    st = Stats(layers=stats_layers(mw.n_layers), rows=torch.ones(Q, dtype=torch.bool), spans=spans)
    with Timer(mw) as tq:
        logits = forward_tokens(mw, cache, torch.arange(E, E + Q), torch.tensor(suffix), stats=st)
    with Timer(mw) as tg:
        out = greedy(mw, cache, logits, max_new=max_new)
    text = mw.tokenizer.decode(out, skip_special_tokens=True)
    return {"pred": text, "n_gen": len(out), "t_q": tq.dt, "t_gen": tg.dt,
            "nonfinite": not bool(torch.isfinite(logits).all()),
            "attn": {str(k): _r(v) for k, v in st.out.items()}, "first_logits": logits}


def _r(x, nd=5):
    if isinstance(x, float):
        return float(f"{x:.{nd}g}")
    if isinstance(x, list):
        return [_r(y, nd) for y in x]
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    return x


def run_prompt(mw: ModelWrap, parts: Parts, arms, reuse_from: int = 0, max_new: int = 32,
               dist_span=None, enc: Encodings | None = None):
    """Run all arms on one prompt; returns {arm: record}. KV distances are measured
    against the ``full`` context cache over ``dist_span`` (default: all reused chunks)."""
    enc = enc or Encodings(mw, parts, reuse_from)
    starts, E = parts.starts, parts.ctx_end
    spans = [(s, s + len(c)) for s, c in zip(starts, parts.chunks)]
    if dist_span is None:
        dist_span = (starts[reuse_from] if reuse_from < len(starts) else E, E)
    order = ["full"] + [a for a in arms if a != "full"]
    full_ctx, out = None, {}
    for arm in order:
        ctx = prepare_context(mw, parts, enc, arm)
        if arm == "full":
            full_ctx = ctx
            kd = vd = [0.0] * mw.n_layers
        else:
            kd, vd = kv_cos_distance(ctx.cache, full_ctx.cache, *dist_span)
        ans = answer(mw, ctx.cache, E, parts.suffix, spans, max_new=max_new)
        ans.pop("first_logits")
        rec = {"arm": arm, **ans, "frac_recomputed": ctx.n_recomputed / max(1, E - len(parts.prefix)),
               "flops_frac": ctx.flops_frac, "t_ctx": ctx.t_ctx, "t_online": ctx.t_ctx + ans["t_q"],
               "kdist": _r(kd), "vdist": _r(vd)}
        if arm.startswith("blend"):
            rec["selected_slots"] = ctx.selected
        out[arm] = rec
        del ctx
    t_full = out["full"]["t_online"]
    for rec in out.values():
        rec["t_rel"] = rec["t_online"] / t_full
    out["_offline"] = dict(enc.t)
    return out
