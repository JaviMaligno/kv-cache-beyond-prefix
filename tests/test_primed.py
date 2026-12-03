"""Exactness tests for Experiment H, "primed" chunk caches (written before
``kvreuse.primed`` existed). Qwen2.5-0.5B, CPU, fp32.
``uv run pytest -s tests/test_primed.py``.

primed_<filler>: the K/V of chunk i are taken from ONE encode of [prefix][filler][i],
re-rotated to the chunk's true position; the filler's own K/V are thrown away.

* H1: with an EMPTY filler the arm is the existing ``shared`` arm.
* H2: the stored K/V of every chunk, rotated back, are HF's OWN forward of
  [prefix][filler][chunk]; the context cache holds no filler slot.
* H3: filler = another chunk of the same prompt (the add_top1-like reference): with two
  chunks, the second primed by the first IS the true in-context K/V; the first primed
  by the second is not.
* H4: primed + blend at a 100 % budget is the true computation; at 15 % it costs what
  ``shared_blend15`` costs and recomputes the same number of tokens.
* H5: zero online cost; the fillers (lengths, determinism); the partner choice.
"""

import math
import os

import pytest
import torch

from kvreuse import methods as M
from kvreuse import primed as H
from kvreuse.arms import Encodings, answer, prepare_context
from kvreuse.core import KV, load_model, rerotate_kv
from kvreuse.prompts import QA_HEAD, QA_TAIL, build_parts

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


def _logits(mw, cache, parts):
    spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
    return answer(mw, cache, parts.ctx_end, parts.suffix, spans, max_new=1, return_logits=True)["first_logits"]


def _max_kv_diff(a: KV, b: KV, lo, hi, layers=None):
    layers = range(len(a.k)) if layers is None else layers
    return max(max((a.k[l][:, :, lo:hi] - b.k[l][:, :, lo:hi]).abs().max().item(),
                   (a.v[l][:, :, lo:hi] - b.v[l][:, :, lo:hi]).abs().max().item()) for l in layers)


def _hf_kv(mw, ids) -> KV:
    with torch.no_grad():
        pkv = mw.model(torch.tensor([ids]), use_cache=True).past_key_values
    return KV([pkv[l][0].clone() for l in range(mw.n_layers)], [pkv[l][1].clone() for l in range(mw.n_layers)],
              len(ids))


def test_h1_empty_filler_is_the_shared_arm(mw):
    parts = build_parts(mw.tokenizer, QA_HEAD, [P1, P2, P3], Q)
    enc = Encodings(mw, parts)
    sh = prepare_context(mw, parts, enc, "shared")
    pr = H.prepare_primed(mw, parts, enc, [])
    d = _max_kv_diff(pr.cache, sh.cache, 0, parts.ctx_end)
    dl = (_logits(mw, pr.cache, parts) - _logits(mw, sh.cache, parts)).abs().max().item()
    print(f"\n[H1] empty filler vs shared: max|dKV| = {d:.2e}, max|dlogit| = {dl:.2e}")
    assert d < 1e-6 and dl < LOGIT_TOL


def test_h2_primed_kv_is_the_filler_context_computation(mw):
    tok = mw.tokenizer
    parts = build_parts(tok, QA_HEAD, [P1, P2, P3], Q)
    enc = Encodings(mw, parts)
    filler = H.filler_tokens(tok, "a")
    pr = H.prepare_primed(mw, parts, enc, filler)
    P, F = len(parts.prefix), len(filler)
    assert pr.cache.length == parts.ctx_end, "the filler has no slot in the context cache"
    assert pr.n_recomputed == 0 and pr.flops_frac == 0.0 and pr.selected == []
    worst = 0.0
    for s, ch in zip(parts.starts, parts.chunks):
        hf = _hf_kv(mw, parts.prefix + filler + ch).slice(P + F, P + F + len(ch))
        back = rerotate_kv(mw, pr.cache.slice(s, s + len(ch)), (P + F) - s)
        worst = max(worst, _max_kv_diff(back, hf, 0, len(ch)))
    hf_pre = _hf_kv(mw, parts.prefix)
    d_pre = _max_kv_diff(pr.cache, hf_pre, 0, P)
    sh = prepare_context(mw, parts, enc, "shared")
    moved = _max_kv_diff(pr.cache, sh.cache, P, parts.ctx_end, layers=range(1, mw.n_layers))
    print(f"\n[H2] filler of {F} tokens: every chunk, rotated back, vs HF([prefix][filler][chunk]) max|dKV| = "
          f"{worst:.2e}; prefix vs HF {d_pre:.2e}; primed vs shared (layers >= 1) {moved:.3f}")
    assert worst < 1e-4 and d_pre < 1e-4 and moved > 1e-3


def test_h3_chunk_as_filler(mw):
    parts = build_parts(mw.tokenizer, QA_HEAD, [P1, P2], Q)
    enc = Encodings(mw, parts)
    full = prepare_context(mw, parts, enc, "full")
    pr = H.prepare_primed(mw, parts, enc, "chunk", partners=[1, 0])
    s0, s1, E = parts.starts[0], parts.starts[1], parts.ctx_end
    d1 = _max_kv_diff(pr.cache, full.cache, s1, E)
    d0 = _max_kv_diff(pr.cache, full.cache, s0, s1, layers=range(1, mw.n_layers))
    print(f"\n[H3] two chunks: the second primed by the first vs full max|dKV| = {d1:.2e} (exact); the first "
          f"primed by the second vs full {d0:.3f}")
    assert d1 < 1e-4 and d0 > 1e-3
    for m in (2, 3, 10):
        ps = H.partners((parts.chunks * 5)[:m])
        assert len(ps) == m and all(0 <= j < m and j != i for i, j in enumerate(ps))
    assert H.partners(parts.chunks) == H.partners(parts.chunks) == [1, 0]
    one = build_parts(mw.tokenizer, QA_HEAD, [P1], Q)
    e1 = Encodings(mw, one)
    alone = H.prepare_primed(mw, one, e1, "chunk")
    assert _max_kv_diff(alone.cache, prepare_context(mw, one, e1, "shared").cache, 0, one.ctx_end) < 1e-6, \
        "a single chunk has no partner: the shared encoding"


def test_h4_primed_blend(mw):
    tok = mw.tokenizer
    parts = build_parts(tok, QA_HEAD, [P1, P2, P3], Q)
    enc = Encodings(mw, parts)
    filler = H.filler_tokens(tok, "a")
    full = prepare_context(mw, parts, enc, "full")
    allr = H.prepare_primed(mw, parts, enc, filler, blend_ratio=1.0)
    d = (_logits(mw, full.cache, parts) - _logits(mw, allr.cache, parts)).abs().max().item()
    b15 = H.prepare_primed(mw, parts, enc, filler, blend_ratio=0.15)
    sb = M.prepare_shared_blend(mw, parts, enc, 0.15)
    n_ctx = parts.ctx_end - len(parts.prefix)
    print(f"\n[H4] primed + blend 100 % vs full: max|dlogit| = {d:.2e}; 15 %: {len(b15.selected)} of {n_ctx} tokens, "
          f"flops {b15.flops_frac:.3f} (shared_blend15 {sb.flops_frac:.3f}), same tokens as shared_blend15: "
          f"{len(set(b15.selected) & set(sb.selected))}/{len(sb.selected)}")
    assert d < LOGIT_TOL
    assert len(b15.selected) == len(sb.selected) == math.ceil(round(0.15 * n_ctx, 6)) == b15.n_recomputed
    assert b15.flops_frac == pytest.approx(sb.flops_frac)


def test_h5_fillers_and_arm_names(mw):
    tok = mw.tokenizer
    n = {name: len(H.filler_tokens(tok, name)) for name in ("a30", "a", "a300", "b_qa", "b_b2")}
    print(f"\n[H5] filler token counts: {n}")
    assert 22 <= n["a30"] <= 40 and 80 <= n["a"] <= 125 and 240 <= n["a300"] <= 360 and 80 <= n["b_qa"] <= 125
    assert 8 <= n["b_b2"] <= 30
    assert H.filler_tokens(tok, "a") == H.filler_tokens(tok, "a")
    assert tok.decode(H.filler_tokens(tok, "b_qa")).startswith("Passage 0:\n")
    assert tok.decode(H.filler_tokens(tok, "b_b2")).startswith("Question: ") and "\nType: " in tok.decode(H.filler_tokens(tok, "b_b2"))
    assert H.parse_primed("primed_a") == ("a", None) and H.parse_primed("primed_a300") == ("a300", None)
    assert H.parse_primed("primed_a_blend15") == ("a", 0.15) and H.parse_primed("primed_c") == ("c", None)
    assert H.parse_primed("primed_b") == ("b", None) and H.parse_primed("shared") is None
    assert set(H.H_ARMS_CORE) <= set(H.H_ARMS) and {"full", "rerot", "shared", "primed_a"} == set(H.H_ARMS_CORE)
    assert {"blend15", "shared_blend15", "primed_a30", "primed_a300", "primed_b", "primed_c",
            "primed_a_blend15"} == set(H.H_ARMS) - set(H.H_ARMS_CORE)
