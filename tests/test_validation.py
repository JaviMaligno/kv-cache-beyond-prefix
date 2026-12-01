"""V0-V5 validation on Qwen2.5-0.5B-Instruct, CPU, fp32.

Run with ``uv run pytest -s tests/`` to see the printed numbers.
"""

import os

import pytest
import torch

from kvreuse.arms import Encodings, answer, prepare_context
from kvreuse.core import encode_chunk, kv_cos_distance, load_model, rerotate_kv
from kvreuse.prompts import QA_HEAD, QA_TAIL, Parts, build_parts

MODEL = os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LOGIT_TOL = 1e-4

P1 = ("Passage 1:\nGates v. Collier\nGates v. Collier was a case decided in federal court in 1972 "
      "that ended the trusty system at Mississippi State Penitentiary and the abuse of inmates.\n")
P2 = ("Passage 2:\nMiller v. California\nMiller v. California was a landmark decision of the US "
      "Supreme Court in 1973 that redefined its definition of obscenity.\n")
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
    a = answer(mw, ctx.cache, parts.ctx_end, parts.suffix, spans, max_new=1)
    return a["first_logits"], ctx


def test_v0_manual_forward_matches_hf(mw):
    parts = _two_chunk(mw)
    mine, _ = _arm_logits(mw, parts, "full")
    ref = _hf_last_logits(mw, parts.all_ids())
    d = (mine - ref).abs().max().item()
    print(f"\n[V0] manual full prefill vs HF model(): max|dlogit| = {d:.3e} over vocab {ref.numel()}")
    assert d < LOGIT_TOL


def test_v1_single_chunk_offset0_equals_full(mw):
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
