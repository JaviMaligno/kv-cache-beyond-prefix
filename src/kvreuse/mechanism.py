"""Experiment I: controls for the boundary of stale reuse (asked by an external review).

I1  where does the old answer live?  ``prepare_stale_spans`` recomputes chosen token
    spans of the reused text and nothing else (``stale_target`` on the spans that hold
    the candidate facts, ``stale_target_other`` on as many tokens elsewhere);
    ``run_mechanism_item`` also answers from the note alone and the passages alone.
I2  the two exact controls of a mid-prompt edit: ``prepare_prefix_only`` (reuse the
    exact common prefix, recompute everything from the edit on: what a prefix cache does
    today) and ``prepare_split_same`` (the same prompt prefilled in two calls, nothing
    reused: the numerical floor of a two-call path); ``timed`` repeats a context build.

Built on Experiment C's ``methods.stale_call1`` / ``prepare_stale``, unchanged. Checked
in ``tests/test_mechanism.py``; design and analysis in ``analyze_i``.
"""

from __future__ import annotations

import random
import statistics

import torch

from . import arms as A
from . import methods as M
from .arms import Ctx, Encodings
from .core import KV, ModelWrap, Timer, forward_tokens
from .prompts import Parts

I1_ARMS = ["note_only", "passages_only", "full", "old", "stale", "stale_blend15", "stale_target",
           "stale_target_other"]
I2_ARMS = ["full", "old", "stale", "prefix_only", "split_same"]


def prepare_stale_spans(mw: ModelWrap, prefix, n_h_old: int, h_new, chunks, old: KV, spans, extra: int = 64) -> Ctx:
    """``stale`` + a full recompute (all layers) of the tokens in ``spans`` and of nothing
    else. ``spans``: (start, end) token offsets inside the reused text (the concatenation
    of ``chunks``). The recomputed rows read the stale cache around them and each other.
    Cost: (block + span tokens) / (block + reused tokens)."""
    ctx = M.prepare_stale(mw, prefix, n_h_old, h_new, chunks, old, extra=extra)
    Pn = len(prefix) + len(h_new)
    n_post = sum(len(c) for c in chunks)
    flat = torch.tensor([t for c in chunks for t in c])
    off = sorted({i for a, b in spans for i in range(a, b)})
    assert all(0 <= i < n_post for i in off)
    with Timer(mw) as tm:
        if off:
            sel = torch.tensor(off)
            forward_tokens(mw, ctx.cache, sel + Pn, flat[sel], want_logits=False)
    nh = len(h_new)
    return Ctx(ctx.cache, ctx.t_ctx + tm.dt, nh + len(off), (nh + len(off)) / (nh + n_post), [i + Pn for i in off])


def other_spans(chunk_lens, exclude, n_tokens: int, seed: str) -> list:
    """Control spans for ``stale_target_other``: ``n_tokens`` tokens as contiguous runs
    inside chunks NOT in ``exclude``, one run per chunk, chunks and start offsets drawn
    with ``seed``. Returns (start, end) offsets in the concatenation; clipped to the
    pool if it holds fewer tokens."""
    rng = random.Random(f"other-{seed}")
    starts, s = [], 0
    for n in chunk_lens:
        starts.append(s)
        s += n
    pool = [i for i in range(len(chunk_lens)) if i not in exclude and chunk_lens[i] > 0]
    rng.shuffle(pool)
    out, left = [], n_tokens
    for i in pool:
        if left <= 0:
            break
        n = min(left, chunk_lens[i])
        a = starts[i] + rng.randrange(chunk_lens[i] - n + 1)
        out.append((a, a + n))
        left -= n
    return sorted(out)


def prepare_prefix_only(mw: ModelWrap, pre, b_new, post, old: KV, extra: int = 64) -> Ctx:
    """Today's prefix cache: ``pre`` (everything before the edit) is taken from call 1,
    where it is exact, and the block and everything after it are computed. Exact."""
    P = len(pre)
    ids = torch.tensor(list(b_new) + [t for c in post for t in c])
    with Timer(mw) as tm:
        c = old.slice(0, P)
        c.ensure(P + ids.numel() + extra, slack=0)
        forward_tokens(mw, c, torch.arange(P, P + ids.numel()), ids, want_logits=False)
    return Ctx(c, tm.dt, int(ids.numel()), 1.0, [])


def prepare_split_same(mw: ModelWrap, pre, b_new, post, extra: int = 64) -> Ctx:
    """The new prompt prefilled from scratch in TWO calls split at the edit point: [pre],
    then [block][post]. Nothing is reused; it measures what a two-call path alone does to
    the numbers."""
    P = len(pre)
    ids = torch.tensor(list(b_new) + [t for c in post for t in c])
    with Timer(mw) as tm:
        c = KV.empty(mw, P + ids.numel() + extra)
        forward_tokens(mw, c, torch.arange(P), torch.tensor(list(pre)), want_logits=False, force_mask=True)
        forward_tokens(mw, c, torch.arange(P, P + ids.numel()), ids, want_logits=False)
    return Ctx(c, tm.dt, P + int(ids.numel()), 1.0, [])


def timed(build, repeats: int = 3) -> dict:
    """Run ``build()`` (a function returning a ``Ctx``) ``repeats`` times and return the
    wall times of the context build and their median. The caller runs it AFTER the arm
    has been built once for the answer, so every repeat is warm."""
    runs = []
    for _ in range(repeats):
        ctx = build()
        runs.append(ctx.t_ctx)
        del ctx
    return {"runs": runs, "median": statistics.median(runs)}


def _true_answer(mw, ids_ctx, suffix, max_new, ref):
    """Answer of a true computation of an arbitrary context (no passages / no note)."""
    parts = Parts(prefix=list(ids_ctx), chunks=[], suffix=suffix)
    ctx = A.prepare_context(mw, parts, Encodings(mw, parts), "full")
    ans = A.answer(mw, ctx.cache, parts.ctx_end, suffix, [], max_new=max_new, ref=ref)
    return {**ans, "n_recomputed": 0, "frac_recomputed": 1.0, "flops_frac": 1.0, "t_ctx": ctx.t_ctx,
            "kdist": None, "vdist": None}


def run_mechanism_item(mw: ModelWrap, pre, b_old, b_new, post, suffix, target_spans, control_spans,
                       max_new: int = 24):
    """All arms of one I1 item (see ``analyze_i``). Costs of the stale arms are fractions
    of the tokens from the edit on (note + passages)."""
    P, nb, n_post = len(pre), len(b_new), sum(len(c) for c in post)
    old = M.stale_call1(mw, pre, b_old, post)
    parts = Parts(prefix=list(pre) + list(b_new), chunks=post, suffix=suffix)
    enc = Encodings(mw, parts)

    def build(arm, full_ctx):
        if arm == "full":
            return A.prepare_context(mw, parts, enc, arm)
        if arm == "stale":
            return M.prepare_stale(mw, pre, len(b_old), b_new, post, old)
        if arm == "stale_blend15":
            return M.prepare_stale(mw, pre, len(b_old), b_new, post, old, blend_ratio=0.15)
        return prepare_stale_spans(mw, pre, len(b_old), b_new, post, old,
                                   target_spans if arm == "stale_target" else control_spans)

    out, ref = M.run_arms(mw, parts, ["full", "stale", "stale_blend15", "stale_target", "stale_target_other"],
                          build, max_new=max_new, dist_span=(P + nb, parts.ctx_end))
    for arm, rec in out.items():
        rec["frac_recomputed"] = 1.0 if arm == "full" else rec["n_recomputed"] / (nb + n_post)
        if arm == "full":
            rec["flops_frac"] = 1.0
    s0 = P + len(b_old)
    spans, st = [], s0
    for c in post:
        spans.append((st, st + len(c)))
        st += len(c)
    ans = A.answer(mw, old, s0 + n_post, suffix, spans, max_new=max_new, ref=ref)
    out["old"] = {"arm": "old", **ans, "n_recomputed": 0, "frac_recomputed": 0.0, "flops_frac": 0.0, "t_ctx": 0.0,
                  "kdist": out["stale"]["kdist"], "vdist": out["stale"]["vdist"]}
    del old
    out["note_only"] = {"arm": "note_only", **_true_answer(mw, list(pre) + list(b_new), suffix, max_new, ref)}
    out["passages_only"] = {"arm": "passages_only",
                            **_true_answer(mw, list(pre) + [t for c in post for t in c], suffix, max_new, ref)}
    info = {"n_block_old": len(b_old), "n_block_new": nb, "shift": nb - len(b_old), "stale_tokens": n_post,
            "pre_tokens": P, "target_share": sum(b - a for a, b in target_spans) / n_post,
            "control_tokens": sum(b - a for a, b in control_spans)}
    return out, info
