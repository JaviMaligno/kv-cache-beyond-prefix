"""Experiment F, the boundary of stale-context reuse: edits the later text depends on,
edits of any size anywhere in the prompt, and chains of stale calls.

Everything is built on Experiment C's two functions, used unchanged:
``methods.stale_call1`` (the true computation of call 1) and ``methods.prepare_stale``
(reuse what follows the edited block, re-rotated by the token shift). A prompt is

    [pre][block][post passages][question]

``pre`` = everything before the edit (instruction, a fixed header, earlier passages): an
exact prefix of both calls. ``block`` = the edited text (a header, a note, a passage):
recomputed, and exact, because it only reads ``pre``. ``post`` = the stale part.

New here:
* ``prepare_stale_sel``  the ``stale_sel`` arm (selective repair by layer-1 deviation);
* ``run_edit_item``      all arms of one two-call item;
* ``stale_chain``        call d reuses the cache produced by call d-1.

Checked in ``tests/test_boundary.py``.
"""

from __future__ import annotations

import math
import re

import torch

from . import arms as A
from . import methods as M
from .arms import BLEND_LAYER, Ctx, Encodings
from .core import KV, Blend, ModelWrap, Timer, forward_tokens, rerotate_kv
from .prompts import Parts

SEL_LAYER = BLEND_LAYER   # 1: the first layer whose K/V can see the edit
F1_ARMS = ["full", "old", "stale", "stale_blend5", "stale_blend15", "stale_sel5"]
F2_ARMS = ["full", "old", "stale"]
F3_CHAINS = {"stale": None, "stale_blend5": 0.05}


def sel_scores(fresh: KV, reused: KV, lo: int, hi: int, layer: int = SEL_LAYER) -> torch.Tensor:
    """``stale_sel``'s per-token score over slots [lo, hi): the squared deviation of the
    freshly computed layer-``layer`` K and V from the reused ones (sums over heads and
    dims; keys in the same RoPE frame), each divided by the mean squared norm of the
    reused tensor over those tokens, so that K and V weigh the same:
        score_t = |K_fresh,t - K_reused,t|^2 / mean_t |K_reused,t|^2  +  (same for V)."""
    sq = lambda x: (x.float() ** 2).sum(dim=(0, 1, 3))
    out = 0.0
    for f, r in ((fresh.k[layer], reused.k[layer]), (fresh.v[layer], reused.v[layer])):
        f, r = f[:, :, lo:hi], r[:, :, lo:hi]
        out = out + sq(f - r) / sq(r).mean().clamp_min(1e-30)
    return out


def prepare_stale_sel(mw: ModelWrap, prefix, n_h_old: int, h_new, chunks, old: KV, ratio: float,
                      extra: int = 64) -> Ctx:
    """``stale`` + recompute ONLY the reused tokens whose layer-1 K/V moved most.

    1. Assemble the stale cache exactly as ``methods.prepare_stale`` does.
    2. Probe: on a scratch copy, run the existing CacheBlend-lite pass with ratio 0 (all
       reused tokens through layers 0..SEL_LAYER, nobody continues). The scratch then
       holds the TRUE layer-1 K/V of call 2 (layer 1 only depends on layer 0, which is
       context-free); the stale cache is not touched.
    3. Score every reused token with ``sel_scores`` and fully recompute the top
       ceil(ratio * n) at ALL layers, each reading the stale cache around it.

    Against ``stale_blend`` (same probe, same budget, same cost convention): the score
    uses K and V instead of V alone, and non-selected tokens keep call 1's K/V at every
    layer instead of being left with fresh layer-0/1 K/V. ``flops_frac`` follows
    ``prepare_stale``'s blend convention (the probe is charged SEL_LAYER layers on all
    reused tokens; the re-run of layers 0..SEL_LAYER for the selected ones is an
    implementation detail and is not charged twice)."""
    P0, nh = len(prefix), len(h_new)
    n_pass = sum(len(c) for c in chunks)
    Pn, E = P0 + nh, P0 + nh + n_pass
    L = mw.n_layers
    flat = torch.tensor([t for c in chunks for t in c])
    with Timer(mw) as tm:
        head = old.slice(0, P0)
        forward_tokens(mw, head, torch.arange(P0, Pn), torch.tensor(list(h_new)), want_logits=False)
        passages = rerotate_kv(mw, old.slice(P0 + n_h_old, P0 + n_h_old + n_pass), nh - n_h_old)
        c = KV.concat([head, passages], extra_capacity=extra)
        assert c.length == E
        # scratch shares the layers the probe does not write
        scratch = KV([x.clone() if l <= SEL_LAYER else x for l, x in enumerate(c.k)],
                     [x.clone() if l <= SEL_LAYER else x for l, x in enumerate(c.v)], E)
        probe = Blend(layer=SEL_LAYER, ratio=0.0, candidates=torch.ones(n_pass, dtype=torch.bool))
        forward_tokens(mw, scratch, torch.arange(Pn, E), flat, blend=probe, want_logits=False)
        score = sel_scores(scratch, c, Pn, E)
        n_keep = int(math.ceil(round(ratio * n_pass, 6)))
        sel = torch.sort(torch.topk(score, n_keep).indices).values if n_keep > 0 else torch.zeros(0, dtype=torch.long)
        del scratch
        if n_keep > 0:
            forward_tokens(mw, c, sel.to(torch.long) + Pn, flat[sel.cpu()], want_logits=False)
        flops = (L * nh + SEL_LAYER * n_pass + (L - SEL_LAYER) * n_keep) / (L * (nh + n_pass))
    return Ctx(c, tm.dt, nh + n_keep, flops, (sel + Pn).tolist())


def parse_stale_arm(arm: str):
    """'stale' -> ('stale', None); 'stale_blend15' -> ('blend', 0.15); 'stale_sel5' -> ('sel', 0.05)."""
    if arm == "stale":
        return "stale", None
    m = re.fullmatch(r"stale_(blend|sel)(\d+)", arm)
    return (m.group(1), int(m.group(2)) / 100) if m else None


def run_edit_item(mw: ModelWrap, pre, b_old, b_new, post, suffix, arms=F1_ARMS, max_new: int = 32,
                  dep_spans=()):
    """One two-call item with the edit anywhere. All arms answer call 2:

    full            true computation of [pre][b_new][post]
    old             call 1's own cache ([pre][b_old][post]) answering the same question
    stale           post reused from call 1; only b_new (and the question) computed
    stale_blend{r}  + CacheBlend-lite repair of r % of the reused tokens (existing arm)
    stale_sel{r}    + ``prepare_stale_sel`` with the same budget

    Costs are fractions of the tokens from the edit on (block + post): what an API with
    a prefix cache recomputes today. K/V distances are over ``post``, against full.
    ``dep_spans``: (start, end) token offsets inside ``post`` of the passages that depend
    on the block; for the repair arms ``sel_in_dep`` is the share of selected tokens that
    fall in them (``dep_share`` = their share of the reused tokens)."""
    P, nb, n_post = len(pre), len(b_new), sum(len(c) for c in post)
    with Timer(mw) as t1:
        old = M.stale_call1(mw, pre, b_old, post)
    parts = Parts(prefix=list(pre) + list(b_new), chunks=post, suffix=suffix)
    enc = Encodings(mw, parts)
    E = parts.ctx_end
    dep = torch.zeros(n_post, dtype=torch.bool)
    for a, b in dep_spans:
        dep[a:b] = True
    selected = {}

    def build(arm, full_ctx):
        kind = parse_stale_arm(arm)
        if kind is None:
            return A.prepare_context(mw, parts, enc, arm)
        if kind[0] == "sel":
            ctx = prepare_stale_sel(mw, pre, len(b_old), b_new, post, old, kind[1])
        else:
            ctx = M.prepare_stale(mw, pre, len(b_old), b_new, post, old, blend_ratio=kind[1])
        if kind[1] is not None:
            selected[arm] = ctx.selected
        return ctx

    out, ref = M.run_arms(mw, parts, [a for a in arms if a != "old"], build, max_new=max_new,
                          dist_span=(P + nb, E))
    denom = nb + n_post
    for arm, rec in out.items():
        if arm == "full":
            rec["frac_recomputed"] = rec["flops_frac"] = 1.0
        elif arm.startswith("stale"):
            rec["frac_recomputed"] = rec["n_recomputed"] / denom
        else:
            rec["frac_recomputed"] = rec["flops_frac"] = (nb + rec["n_recomputed"]) / denom
        if arm in selected:
            s = torch.tensor(selected[arm], dtype=torch.long) - (P + nb)
            rec["n_selected"] = int(s.numel())
            rec["sel_in_dep"] = float(dep[s].float().mean()) if s.numel() and dep_spans else None
            rec["sel_offsets"] = s.tolist()
    if "old" in arms:
        s0 = P + len(b_old)
        spans, st = [], s0
        for c in post:
            spans.append((st, st + len(c)))
            st += len(c)
        ans = A.answer(mw, old, s0 + n_post, suffix, spans, max_new=max_new, ref=ref)
        out["old"] = {"arm": "old", **ans, "n_recomputed": 0, "frac_recomputed": 0.0, "flops_frac": 0.0,
                      "t_ctx": 0.0, "t_online": ans["t_q"], "t_rel": ans["t_q"] / out["full"]["t_online"],
                      "kdist": out["stale"]["kdist"] if "stale" in out else None,
                      "vdist": out["stale"]["vdist"] if "stale" in out else None}
    info = {"n_block_old": len(b_old), "n_block_new": nb, "shift": nb - len(b_old), "stale_tokens": n_post,
            "pre_tokens": P, "dep_share": float(dep.float().mean()) if dep_spans else None,
            "offline_s": {"call1": t1.dt, **enc.t}}
    return out, info


def stale_chain(mw: ModelWrap, prefix, headers, chunks, call0: KV, blend_ratio=None):
    """Chained stale calls. ``headers`` = [H0, H1, ..., Hn]; ``call0`` = the true
    computation of [prefix][H0][chunks]. Yields (d, Ctx) for d = 1..n: the context cache
    of call d, built by ``methods.prepare_stale`` from the cache call d-1 PRODUCED
    (call 0's for d = 1), never from a fresh computation. With ``blend_ratio`` the
    tokens repaired at step d stay in the cache that step d+1 reuses.

    The yielded cache may be answered on (``arms.answer`` writes beyond the context
    end and the next step only reads slots below it)."""
    prev = call0
    for d in range(1, len(headers)):
        ctx = M.prepare_stale(mw, prefix, len(headers[d - 1]), headers[d], chunks, prev, blend_ratio=blend_ratio)
        yield d, ctx
        prev = ctx.cache


def chain_rot_err(mw: ModelWrap, prefix, headers, d: int, chunks, call0: KV, chain: KV) -> float:
    """Largest absolute difference between the keys of a pure stale chain after ``d``
    steps and ONE rotation of call 0's keys by the total shift, relative to the keys'
    RMS: the rounding of d composed rotations (0 in exact arithmetic)."""
    P0, n_pass = len(prefix), sum(len(c) for c in chunks)
    a0, a = P0 + len(headers[0]), P0 + len(headers[d])
    direct = rerotate_kv(mw, call0.slice(a0, a0 + n_pass), len(headers[d]) - len(headers[0]))
    num = max((chain.k[l][:, :, a:a + n_pass].float() - direct.k[l][:, :, :n_pass].float()).abs().max().item()
              for l in range(mw.n_layers))
    rms = sum((direct.k[l][:, :, :n_pass].float() ** 2).mean().item() for l in range(mw.n_layers)) / mw.n_layers
    return num / max(rms ** 0.5, 1e-30)
