"""V0-V5 and T1-T5 validation on Qwen2.5-0.5B-Instruct, CPU, fp32.

Run with ``uv run pytest -s tests/`` to see the printed numbers.

What each check can catch:
* V0, V5: the manual forward equals HF's own forward.
* V1, V3: PLUMBING checks. V1 has delta=0 (rerotate is skipped) and V3 recomputes every
  context row, which overwrites its own slot at every layer before attention, so
  neither can fail on a re-rotation bug.
* V2, V4, T5: rotation. V2 isolates rerotate at every layer; V4 checks the layer-0
  profile; T5 recomputes a subset whose attention reads re-rotated keys from the cache.
* T1-T4: the PARTIAL recomputation path (rows outside S read from the reused cache),
  which EPIC-lite and CacheBlend-lite depend on.
"""

import os

import pytest
import torch

from kvreuse.arms import BLEND_LAYER, Encodings, answer, prepare_context
from kvreuse.core import KV, encode_chunk, forward_tokens, greedy, kv_cos_distance, load_model, rerotate_kv
from kvreuse.prompts import QA_HEAD, QA_TAIL, Parts, build_parts

MODEL = os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LOGIT_TOL = 1e-4

P1 = ("Passage 1:\nGates v. Collier\nGates v. Collier was a case decided in federal court in 1972 "
      "that ended the trusty system at Mississippi State Penitentiary and the abuse of inmates.\n")
P2 = ("Passage 2:\nMiller v. California\nMiller v. California was a landmark decision of the US "
      "Supreme Court in 1973 that redefined its definition of obscenity.\n")
P3 = ("Passage 3:\nRoe v. Wade\nRoe v. Wade was a decision of the US Supreme Court in 1973 on "
      "the constitutional right to abortion.\n")
Q = QA_TAIL.format(q="Which case was decided first, Miller v. California or Gates v. Collier?")


@pytest.fixture(scope="module")
def mw():
    torch.manual_seed(0)
    return load_model(MODEL, device="cpu", dtype="float32")


def _two_chunk(mw):
    return build_parts(mw.tokenizer, QA_HEAD, [P1, P2], Q)


def _hf_last_logits(mw, ids):
    with torch.no_grad():
        return mw.model(torch.tensor([ids])).logits[0, -1].float()


def _arm_logits(mw, parts, arm, enc=None):
    enc = enc or Encodings(mw, parts)
    ctx = prepare_context(mw, parts, enc, arm)
    spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
    a = answer(mw, ctx.cache, parts.ctx_end, parts.suffix, spans, max_new=1, pos_offset=ctx.q_pos_offset,
               return_logits=True)
    return a["first_logits"], ctx


def test_v0_manual_forward_matches_hf(mw):
    parts = _two_chunk(mw)
    mine, _ = _arm_logits(mw, parts, "full")
    ref = _hf_last_logits(mw, parts.all_ids())
    d = (mine - ref).abs().max().item()
    print(f"\n[V0] manual full prefill vs HF model(): max|dlogit| = {d:.3e} over vocab {ref.numel()}")
    assert d < LOGIT_TOL


def test_v1_single_chunk_offset0_equals_full(mw):
    """Plumbing: one chunk at offset 0 (delta 0, rerotate is not exercised)."""
    tok = mw.tokenizer
    parts = Parts(prefix=[], chunks=[tok(P1 + P2, add_special_tokens=False)["input_ids"]],
                  suffix=tok(Q, add_special_tokens=False)["input_ids"])
    enc = Encodings(mw, parts)
    full, fctx = _arm_logits(mw, parts, "full", enc)
    reuse, rctx = _arm_logits(mw, parts, "rerot", enc)
    d = (full - reuse).abs().max().item()
    kd, vd = kv_cos_distance(rctx.cache, fctx.cache, 0, parts.ctx_end)
    print(f"\n[V1] single chunk at offset 0, reused vs full: max|dlogit| = {d:.3e}; "
          f"max per-layer cos dist K={max(kd):.2e} V={max(vd):.2e}")
    assert d < LOGIT_TOL


def test_v2_rotation_isolated(mw):
    """Encode at p0 with no preceding text vs encode at 0 and rotate by p0."""
    ids = mw.tokenizer(P1, add_special_tokens=False)["input_ids"]
    worst_abs, worst_rel = 0.0, 0.0
    for p0 in (1, 37, 500, 4000):
        direct = encode_chunk(mw, ids, start_pos=p0)
        rot = rerotate_kv(mw, encode_chunk(mw, ids, start_pos=0), p0)
        per_layer = []
        for l in range(mw.n_layers):
            a, b = direct.k[l][:, :, : direct.length], rot.k[l][:, :, : rot.length]
            da = (a - b).abs().max().item()
            dr = da / a.abs().max().item()
            dv = (direct.v[l][:, :, : direct.length] - rot.v[l][:, :, : rot.length]).abs().max().item()
            per_layer.append((da, dr, dv))
        mabs = max(x[0] for x in per_layer)
        mrel = max(x[1] for x in per_layer)
        mv = max(x[2] for x in per_layer)
        # Reference: layer-0 pre-RoPE keys rotated exactly in float64 at p0+i. Both the
        # direct encoding and encode-then-rotate carry the fp32 rounding of RoPE angles
        # (p * inv_freq in float32), which grows with p; the test requires the two
        # paths to agree with each other no worse than the reference fp32 RoPE agrees
        # with exact rotation.
        e64 = _exact_layer0_keys(mw, ids, p0)
        err_direct = (direct.k[0][:, :, : direct.length].double() - e64).abs().max().item()
        err_rot = (rot.k[0][:, :, : rot.length].double() - e64).abs().max().item()
        print(f"\n[V2] p0={p0:5d}: K max|direct - rotated| over {mw.n_layers} layers = {mabs:.2e} "
              f"(rel to max|K| {mrel:.2e}; layer0 {per_layer[0][0]:.2e}); V max|diff| = {mv:.2e}; "
              f"layer0 vs exact fp64 rotation: direct {err_direct:.2e}, rotated {err_rot:.2e}")
        assert mabs <= max(1e-4, 4 * max(err_direct, err_rot)), "rotation error beyond fp32 RoPE precision"
        assert mv < 1e-3
        worst_abs, worst_rel = max(worst_abs, mabs), max(worst_rel, mrel)
    assert worst_rel < 1e-4


def _exact_layer0_keys(mw, ids, p0):
    layer = mw.model.model.layers[0]
    with torch.no_grad():
        x = layer.input_layernorm(mw.model.model.embed_tokens(torch.tensor([ids])))
        k = layer.self_attn.k_proj(x).view(1, -1, mw.n_kv_heads, mw.head_dim).transpose(1, 2).double()
    inv = mw.rotary.inv_freq.double()
    ang = (torch.arange(len(ids), dtype=torch.float64) + p0)[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    half = mw.head_dim // 2
    rot_half = torch.cat([-k[..., half:], k[..., :half]], -1)
    return k * emb.cos() + rot_half * emb.sin()


@pytest.mark.parametrize("arm", ["epic100000", "blend100"])
def test_v3_recompute_all_equals_full(mw, arm):
    """Plumbing: S = every context row, so reused cache contents never matter."""
    parts = _two_chunk(mw)
    enc = Encodings(mw, parts)
    full, fctx = _arm_logits(mw, parts, "full", enc)
    rec, rctx = _arm_logits(mw, parts, arm, enc)
    d = (full - rec).abs().max().item()
    P = len(parts.prefix)
    kd, vd = kv_cos_distance(rctx.cache, fctx.cache, P, parts.ctx_end)
    print(f"\n[V3] {arm}: rerot + recompute ALL {parts.ctx_end - P} context tokens vs full: "
          f"max|dlogit| = {d:.3e}; max per-layer cos dist K={max(kd):.2e} V={max(vd):.2e}; "
          f"recomputed={rctx.n_recomputed}")
    assert d < LOGIT_TOL
    assert rctx.n_recomputed == parts.ctx_end - P


def test_v4_deviation_profile(mw):
    parts = _two_chunk(mw)
    enc = Encodings(mw, parts)
    P, E = len(parts.prefix), parts.ctx_end
    full = prepare_context(mw, parts, enc, "full").cache
    prof = {}
    for arm in ("naive", "rerot"):
        c = prepare_context(mw, parts, enc, arm).cache
        prof[arm] = kv_cos_distance(c, full, P, E)
    print(f"\n[V4] per-layer mean cosine distance to full prefill over the {E - P} context tokens "
          f"(prefix {P} tokens, 2 chunks)")
    print("layer  naive_K    naive_V    rerot_K    rerot_V")
    for l in range(mw.n_layers):
        print(f"{l:5d}  {prof['naive'][0][l]:.3e}  {prof['naive'][1][l]:.3e}  "
              f"{prof['rerot'][0][l]:.3e}  {prof['rerot'][1][l]:.3e}")
    nk, nv = prof["naive"]
    rk, rv = prof["rerot"]
    # layer 0: rerot exact; naive keys wrong (positions), values exact
    assert rk[0] < 1e-6 and rv[0] < 1e-6
    assert nv[0] < 1e-6 and nk[0] > 1e-3
    # layers >= 1: both deviate (missing cross-attention to the preceding text)
    assert min(rk[1:]) > 1e-5 and min(rv[1:]) > 1e-5
    assert min(nk[1:]) > 1e-5 and min(nv[1:]) > 1e-5


def test_v5_dynamic_cache_crosscheck(mw):
    """Assembled (rerot) cache exported to a DynamicCache and fed to HF's own forward
    gives the same question logits as the manual forward."""
    parts = _two_chunk(mw)
    enc = Encodings(mw, parts)
    mine, _ = _arm_logits(mw, parts, "rerot", enc)
    ctx = prepare_context(mw, parts, enc, "rerot")
    ctx.cache.length = parts.ctx_end
    dc = ctx.cache.to_dynamic_cache()
    E, Q = parts.ctx_end, len(parts.suffix)
    with torch.no_grad():
        out = mw.model(input_ids=torch.tensor([parts.suffix]), past_key_values=dc,
                       position_ids=torch.arange(E, E + Q)[None], cache_position=torch.arange(E, E + Q))
    ref = out.logits[0, -1].float()
    d = (mine - ref).abs().max().item()
    print(f"\n[V5] rerot cache -> DynamicCache -> HF forward vs manual: max|dlogit| = {d:.3e}")
    assert d < LOGIT_TOL


# ----------------------------------------------------------------------------
# Partial recomputation (T1-T4) and rotation through the partial path (T5)
# ----------------------------------------------------------------------------

def _max_kv_diff(a: KV, b: KV, lo, hi, layers=None):
    layers = range(len(a.k)) if layers is None else layers
    return max(max((a.k[l][:, :, lo:hi] - b.k[l][:, :, lo:hi]).abs().max().item(),
                   (a.v[l][:, :, lo:hi] - b.v[l][:, :, lo:hi]).abs().max().item()) for l in layers)


def _three_chunk(mw):
    return build_parts(mw.tokenizer, QA_HEAD, [P1, P2, P3], Q)


def test_t1_fixed_point_any_subset(mw):
    """Recomputing an arbitrary non-contiguous subset S on the EXACT full cache leaves
    the KV unchanged: rows in S read the other rows from the cache."""
    parts = _three_chunk(mw)
    enc = Encodings(mw, parts)
    full = prepare_context(mw, parts, enc, "full").cache
    E, P = parts.ctx_end, len(parts.prefix)
    c = full.clone(extra_capacity=8)
    S = torch.tensor([P + 1, P + 5, P + 6, P + 7, P + 30, E - 2])
    forward_tokens(mw, c, S, torch.tensor(parts.all_ids())[S], want_logits=False)
    d = _max_kv_diff(c, full, 0, E)
    print(f"\n[T1] recompute {S.numel()} scattered rows on the exact cache: max|dKV| = {d:.2e}")
    assert d < 1e-4


def test_t2_exact_prefix_plus_rerot_recompute_later(mw):
    """Chunk 1 kept as an exact prefix, chunks 2-3 re-rotated, then only chunks 2-3
    recomputed: equals full (rows outside S are the exact prefix, read from cache)."""
    parts = _three_chunk(mw)
    enc = Encodings(mw, parts, reuse_from=1)
    full_l, fctx = _arm_logits(mw, parts, "full", enc)
    rec_l, rctx = _arm_logits(mw, parts, "epic100000", enc)
    E = parts.ctx_end
    d = (full_l - rec_l).abs().max().item()
    dkv = _max_kv_diff(rctx.cache, fctx.cache, 0, E)
    print(f"\n[T2] exact [prefix+chunk1] + rerot chunks 2-3, recompute chunks 2-3: max|dlogit| = {d:.2e}, "
          f"max|dKV| = {dkv:.2e}; recomputed {rctx.n_recomputed} of {E - len(parts.prefix)}")
    assert d < LOGIT_TOL and dkv < 1e-4
    assert rctx.n_recomputed == len(parts.chunks[1]) + len(parts.chunks[2])


def test_t2b_recompute_in_place_equals_append(mw):
    """Recomputing rows in place (slot < length) equals computing them appended."""
    parts = _three_chunk(mw)
    ids = torch.tensor(parts.all_ids())
    s2 = parts.starts[1]
    E = parts.ctx_end
    pre = encode_chunk(mw, parts.all_ids()[:s2])
    app = pre.clone(extra_capacity=E - s2)
    forward_tokens(mw, app, torch.arange(s2, E), ids[s2:E], want_logits=False)
    junk = KV.concat([pre, rerotate_kv(mw, encode_chunk(mw, parts.all_ids()[s2:E]), s2)])
    forward_tokens(mw, junk, torch.arange(s2, E), ids[s2:E], want_logits=False)
    d = _max_kv_diff(app, junk, 0, E)
    print(f"\n[T2b] in-place recompute vs append: max|dKV| = {d:.2e}")
    assert d < 1e-5


def test_t3_context_cache_reused_across_questions(mw):
    """B2-style: answering a second question on a context cache already used for a
    first question equals answering it on a fresh cache."""
    parts = _two_chunk(mw)
    enc = Encodings(mw, parts)
    E = parts.ctx_end
    spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
    q2 = mw.tokenizer(QA_TAIL.format(q="Who was Gates v. Collier about?"), add_special_tokens=False)["input_ids"]
    ctx = prepare_context(mw, parts, enc, "rerot")
    answer(mw, ctx.cache, E, parts.suffix, spans, max_new=4)
    used = answer(mw, ctx.cache, E, q2, spans, max_new=1, return_logits=True)["first_logits"]
    fresh_ctx = prepare_context(mw, parts, enc, "rerot")
    fresh = answer(mw, fresh_ctx.cache, E, q2, spans, max_new=1, return_logits=True)["first_logits"]
    d = (used - fresh).abs().max().item()
    print(f"\n[T3] second question on a reused context cache vs fresh: max|dlogit| = {d:.2e}")
    assert d < 1e-5


def test_t4_blend_keeps_unselected_rows(mw):
    """blend15: non-selected rows keep the rerot KV at layers > BLEND_LAYER, and the
    KV of ALL rows at layers <= BLEND_LAYER equals full prefill."""
    parts = _three_chunk(mw)
    enc = Encodings(mw, parts)
    P, E = len(parts.prefix), parts.ctx_end
    full = prepare_context(mw, parts, enc, "full").cache
    rer = prepare_context(mw, parts, enc, "rerot").cache
    bl = prepare_context(mw, parts, enc, "blend15")
    sel = set(bl.selected)
    uns = [i for i in range(P, E) if i not in sel]
    later = range(BLEND_LAYER + 1, mw.n_layers)
    d_keep = max(max((bl.cache.k[l][:, :, uns] - rer.k[l][:, :, uns]).abs().max().item(),
                     (bl.cache.v[l][:, :, uns] - rer.v[l][:, :, uns]).abs().max().item()) for l in later)
    d_early = _max_kv_diff(bl.cache, full, P, E, layers=range(BLEND_LAYER + 1))
    print(f"\n[T4] blend15: {len(sel)} selected of {E - P}; unselected rows vs rerot at layers > "
          f"{BLEND_LAYER}: {d_keep:.2e}; all rows vs full at layers <= {BLEND_LAYER}: {d_early:.2e}")
    assert d_keep == 0.0 and d_early < 1e-4
    assert len(sel) == -(-15 * (E - P) // 100)


def test_t5_partial_recompute_reads_rotated_keys(mw):
    """Rotation through the partial path. Reference: [c1 c2] encoded with no preceding
    text at positions p0.. . Reuse: c1 and c2 each encoded alone at 0 and re-rotated to
    p0 and p0+len(c1); recompute only c2. c2's rows attend to c1's RE-ROTATED reused
    keys, so a wrong rotation breaks equality (unlike V1/V3)."""
    tok = mw.tokenizer
    c1 = tok(P1, add_special_tokens=False)["input_ids"]
    c2 = tok(P2, add_special_tokens=False)["input_ids"]
    for p0 in (13, 900):
        ref = encode_chunk(mw, c1 + c2, start_pos=p0)
        c = KV.concat([rerotate_kv(mw, encode_chunk(mw, c1), p0),
                       rerotate_kv(mw, encode_chunk(mw, c2), p0 + len(c1))])
        n = len(c1) + len(c2)
        forward_tokens(mw, c, torch.arange(len(c1), n), torch.tensor(c2), pos_offset=p0, want_logits=False)
        d = _max_kv_diff(c, ref, 0, n)
        rel = d / max(x.abs().max().item() for x in ref.k)
        print(f"\n[T5] p0={p0}: recompute c2 over re-rotated c1 vs encoded together: max|dKV| = {d:.2e} "
              f"(rel {rel:.1e})")
        assert rel < 1e-4


# ----------------------------------------------------------------------------
# New arms and reuse ranges
# ----------------------------------------------------------------------------

def test_sink_and_parallel_arms(mw):
    parts = _three_chunk(mw)
    enc = Encodings(mw, parts)
    P, E = len(parts.prefix), parts.ctx_end
    full = prepare_context(mw, parts, enc, "full").cache
    sink = prepare_context(mw, parts, enc, "sink")
    par = prepare_context(mw, parts, enc, "parallel")
    # sink: layer-0 K/V exact after re-rotation (no attention below layer 0's output)
    d0 = _max_kv_diff(sink.cache, full, P, E, layers=[0])
    # parallel: every chunk keeps positions P..; question goes after the longest chunk
    max_len = max(len(c) for c in parts.chunks)
    s3 = parts.starts[2]
    par_k0 = rerotate_kv(mw, KV([par.cache.k[0][:, :, s3:E]], [par.cache.v[0][:, :, s3:E]], E - s3), s3 - P)
    dpar = (par_k0.k[0] - full.k[0][:, :, s3:E]).abs().max().item()
    print(f"\n[arms] sink layer-0 KV vs full: {d0:.2e}; parallel q_pos_offset={par.q_pos_offset} "
          f"(P+max_len-E = {P + max_len - E}); parallel chunk-3 layer-0 K rotated by +{s3 - P} vs full: {dpar:.2e}")
    assert d0 < 1e-4 and dpar < 1e-4
    assert par.q_pos_offset == P + max_len - E < 0
    logits, _ = _arm_logits(mw, parts, "parallel", enc)
    assert torch.isfinite(logits).all()


def test_answer_first_reuse_range(mw):
    """B1 'answer_first': the reused chunk is first and the next chunk is computed
    online on top of it. Recomputing the reused chunk too gives back full."""
    parts = _two_chunk(mw)
    enc = Encodings(mw, parts, reuse_from=0, reuse_to=1)
    full_l, fctx = _arm_logits(mw, parts, "full", enc)
    rer_l, rctx = _arm_logits(mw, parts, "rerot", enc)
    all_l, actx = _arm_logits(mw, parts, "epic100000", enc)
    assert rctx.n_recomputed == len(parts.chunks[1])
    d = (full_l - all_l).abs().max().item()
    kd, _ = kv_cos_distance(rctx.cache, fctx.cache, parts.starts[0], parts.starts[1])
    print(f"\n[answer_first] rerot reused chunk 1 + chunk 2 online: layer-0 K dist {kd[0]:.1e}, "
          f"max {max(kd):.2e}; recompute chunk 1 too vs full: max|dlogit| = {d:.2e}")
    assert d < LOGIT_TOL and kd[0] < 1e-6


def test_greedy_flags_nonfinite_steps(mw):
    parts = _two_chunk(mw)
    enc = Encodings(mw, parts)
    ctx = prepare_context(mw, parts, enc, "full")
    ctx.cache.length = parts.ctx_end
    bad = torch.full((mw.model.config.vocab_size,), float("nan"))
    _, nf = greedy(mw, ctx.cache, bad, max_new=2)
    assert nf
    good = torch.zeros(mw.model.config.vocab_size)
    good[mw.tokenizer.convert_tokens_to_ids("Hello")] = 1.0
    ctx.cache.length = parts.ctx_end
    _, nf2 = greedy(mw, ctx.cache, good, max_new=2)
    assert not nf2
