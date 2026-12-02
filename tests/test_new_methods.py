"""Exactness tests for the three new experiments (C stale-context reuse, D layer-split
reuse, E pairwise-additive deltas) on Qwen2.5-0.5B-Instruct, CPU, fp32.

Run with ``uv run pytest -s tests/test_new_methods.py`` to see the printed numbers.

What each check can catch:
* C1-C3: the stale assembly. C1 (same header) and C3 (recompute all) are plumbing
  checks; C2 compares the reused passage K/V against HF's OWN forward of the call-1
  prompt, through a non-zero re-rotation (the two headers differ in length).
* D1-D4: re-entering the stack at layer k. D1 (k=0) and D2 (k=L) are the two ends;
  D3 re-enters mid-stack where the stored hidden states are exact (one chunk right
  after the prefix); D4 checks which layers of a two-chunk cache change.
* E1-E6: the delta algebra. E1: with two passages base + delta IS the in-context K/V;
  E2: the raw delta splits into a positional (gap-only) and a content part;
  E3: rotation is linear, so rotate/subtract commute and R(-d) undoes R(d);
  E6: four passages against HF's own forward with explicit position_ids (true-gap
  pairs with predecessors that do not start at the prefix, the gap-only control), the
  top-k ORDER, and the linear identities between variants.
* D6: the token dial on the shared base (``shared_blend``).
"""

import os

import pytest
import torch

from kvreuse import methods as M
from kvreuse.arms import BLEND_LAYER, Encodings, answer, prepare_context
from kvreuse.core import KV, encode_chunk, kv_cos_distance, load_model, rerotate, rerotate_kv
from kvreuse.prompts import QA_HEAD, QA_TAIL, Parts, build_parts, enc as tok_enc, template_halves

MODEL = os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LOGIT_TOL = 1e-4

P1 = ("Passage 1:\nGates v. Collier\nGates v. Collier was a case decided in federal court in 1972 "
      "that ended the trusty system at Mississippi State Penitentiary and the abuse of inmates.\n")
P2 = ("Passage 2:\nMiller v. California\nMiller v. California was a landmark decision of the US "
      "Supreme Court in 1973 that redefined its definition of obscenity.\n")
P4 = ("Passage 4:\nBrown v. Board of Education\nBrown v. Board of Education was a 1954 decision of the US "
      "Supreme Court that ruled racial segregation in public schools unconstitutional.\n")
P3 = ("Passage 3:\nRoe v. Wade\nRoe v. Wade was a decision of the US Supreme Court in 1973 on "
      "the constitutional right to abortion.\n")
Q = QA_TAIL.format(q="Which case was decided first, Miller v. California or Gates v. Collier?")
H_OLD = "Request id: 48213. Date: Tuesday 3 March 2026, 09:14.\n\n"
H_NEW = "Request id: 7. Date: Wednesday 23 September 2026, 17:02.\n\n"


@pytest.fixture(scope="module")
def mw():
    torch.manual_seed(0)
    return load_model(MODEL, device="cpu", dtype="float32")


def _parts(mw, chunks, head=QA_HEAD):
    return build_parts(mw.tokenizer, head, chunks, Q)


def _logits(mw, cache, parts):
    spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
    return answer(mw, cache, parts.ctx_end, parts.suffix, spans, max_new=1, return_logits=True)["first_logits"]


def _max_kv_diff(a: KV, b: KV, lo, hi, layers=None):
    layers = range(len(a.k)) if layers is None else layers
    return max(max((a.k[l][:, :, lo:hi] - b.k[l][:, :, lo:hi]).abs().max().item(),
                   (a.v[l][:, :, lo:hi] - b.v[l][:, :, lo:hi]).abs().max().item()) for l in layers)


def _hf_kv(mw, ids) -> KV:
    """K/V from the model's OWN forward (independent of the manual forward)."""
    with torch.no_grad():
        pkv = mw.model(torch.tensor([ids]), use_cache=True).past_key_values
    return KV([pkv[l][0].clone() for l in range(mw.n_layers)], [pkv[l][1].clone() for l in range(mw.n_layers)],
              len(ids))


# ----------------------------------------------------------------------------
# C: stale-context reuse
# ----------------------------------------------------------------------------

def _stale_setup(mw, h_old, h_new):
    tok = mw.tokenizer
    head, _ = template_halves(tok)
    prefix = tok_enc(tok, head + M.C_HEAD)
    ho, hn = tok_enc(tok, h_old), tok_enc(tok, h_new)
    chunks = [tok_enc(tok, p) for p in (P1, P2, P3)]
    suffix = build_parts(tok, "", [], Q).suffix
    old = M.stale_call1(mw, prefix, ho, chunks)
    parts_new = Parts(prefix=prefix + hn, chunks=chunks, suffix=suffix)
    return prefix, ho, hn, chunks, old, parts_new


def test_c1_same_header_equals_full(mw):
    prefix, ho, hn, chunks, old, parts = _stale_setup(mw, H_OLD, H_OLD)
    full = prepare_context(mw, parts, Encodings(mw, parts), "full")
    st = M.prepare_stale(mw, prefix, len(ho), hn, chunks, old)
    d = (_logits(mw, full.cache, parts) - _logits(mw, st.cache, parts)).abs().max().item()
    dkv = _max_kv_diff(st.cache, full.cache, 0, parts.ctx_end)
    print(f"\n[C1] H_new == H_old: stale vs full max|dlogit| = {d:.2e}, max|dKV| = {dkv:.2e}; "
          f"recomputed {st.n_recomputed} header tokens of {parts.ctx_end - len(prefix)}")
    assert d < LOGIT_TOL and dkv < 1e-4
    assert st.n_recomputed == len(hn)


def test_c2_stale_passage_kv_is_the_call1_computation(mw):
    """Headers of different token length: the reused passage K/V, rotated back by the
    shift, must equal HF's own forward of [prefix][H_old][passages]; the header part
    must equal HF's own forward with H_new; and it must NOT equal full with H_new."""
    prefix, ho, hn, chunks, old, parts = _stale_setup(mw, H_OLD, H_NEW)
    shift = len(hn) - len(ho)
    assert shift != 0, "pick headers with different token counts"
    st = M.prepare_stale(mw, prefix, len(ho), hn, chunks, old)
    flat = [t for c in chunks for t in c]
    hf_old = _hf_kv(mw, prefix + ho + flat)
    hf_new = _hf_kv(mw, prefix + hn + flat)
    P0, Pn, E = len(prefix), len(prefix) + len(hn), parts.ctx_end
    back = rerotate_kv(mw, st.cache.slice(Pn, E), -shift)
    ref = hf_old.slice(P0 + len(ho), hf_old.length)
    d_pass = _max_kv_diff(back, ref, 0, ref.length)
    d_head = _max_kv_diff(st.cache, hf_new, 0, Pn)
    kd, vd = kv_cos_distance(st.cache, hf_new, Pn, E)
    print(f"\n[C2] header {len(ho)} -> {len(hn)} tokens (shift {shift:+d}): reused passages rotated back vs "
          f"HF forward with H_old: max|dKV| = {d_pass:.2e}; prefix+new header vs HF forward with H_new: "
          f"{d_head:.2e}; passages vs the TRUE (H_new) K/V, cos dist: layer0 K {kd[0]:.1e} V {vd[0]:.1e}, "
          f"max over layers K {max(kd):.2e} V {max(vd):.2e}")
    assert d_pass < 2e-4 and d_head < 1e-4
    assert kd[0] < 1e-6 and vd[0] < 1e-6      # layer 0 does not depend on what was read
    assert max(vd[1:]) > 1e-7                 # deeper layers did read the old header


def test_c3_recompute_all_equals_full(mw):
    prefix, ho, hn, chunks, old, parts = _stale_setup(mw, H_OLD, H_NEW)
    full = prepare_context(mw, parts, Encodings(mw, parts), "full")
    st = M.prepare_stale(mw, prefix, len(ho), hn, chunks, old, blend_ratio=1.0)
    d = (_logits(mw, full.cache, parts) - _logits(mw, st.cache, parts)).abs().max().item()
    n_ctx = parts.ctx_end - len(prefix)
    print(f"\n[C3] stale + recompute ALL passage tokens vs full: max|dlogit| = {d:.2e}; "
          f"recomputed {st.n_recomputed} of {n_ctx}")
    assert d < LOGIT_TOL and st.n_recomputed == n_ctx
    st5 = M.prepare_stale(mw, prefix, len(ho), hn, chunks, old, blend_ratio=0.05)
    n_pass = sum(len(c) for c in chunks)
    assert len(st5.selected) == -(-5 * n_pass // 100) and st5.n_recomputed == len(hn) + len(st5.selected)


def test_c_leak_and_format_labels():
    assert M.leak_label("48213", "48213", "90417") == "new"
    assert M.leak_label("The code is 90417.", "48213", "90417") == "old"
    assert M.leak_label("48213 (was 90417)", "48213", "90417") == "both"
    assert M.leak_label("148213", "48213", "90417") == "neither"       # whole words only
    assert M.leak_label("Marta  Kowalczyk.", "Marta Kowalczyk", "Ian Okafor") == "new"
    assert M.leak_label("Kowalczyk", "Marta Kowalczyk", "Ian Okafor") == "neither"  # strict: whole value
    assert M.leak_label("It is Tuesday", "Tuesday", "Friday") == "new"
    assert M.format_class("Paris", "length") == "short"
    assert M.format_class("The capital of France is Paris.", "length") == "sentence"
    assert M.format_class("It is in Paris", "length") == "neither"      # 4 words: between the two
    assert M.format_class("PARIS", "case") == "upper"
    assert M.format_class("paris, france", "case") == "lower"
    assert M.format_class("Paris", "case") == "neither"
    assert M.format_class("1972", "case") == "neither"                  # no letters
    assert M.follows("PARIS", "case", new="upper", old="lower") == "new"
    assert M.follows("paris", "case", new="upper", old="lower") == "old"
    assert M.follows("Paris", "case", new="upper", old="lower") == "neither"


# ----------------------------------------------------------------------------
# D: layer-split reuse
# ----------------------------------------------------------------------------

def test_d1_split_at_layer0_equals_full(mw):
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    store = M.SplitStore(mw, parts, enc, [0])
    full = prepare_context(mw, parts, enc, "full")
    sp = M.prepare_split(mw, parts, enc, store, 0)
    d = (_logits(mw, full.cache, parts) - _logits(mw, sp.cache, parts)).abs().max().item()
    dkv = _max_kv_diff(sp.cache, full.cache, 0, parts.ctx_end)
    print(f"\n[D1] split k=0 (all layers recomputed from stored embeddings) vs full: max|dlogit| = {d:.2e}, "
          f"max|dKV| = {dkv:.2e}; flops_frac = {sp.flops_frac:.2f}")
    assert d < LOGIT_TOL and dkv < 1e-4 and sp.flops_frac == 1.0


def test_d2_split_at_last_layer_equals_shared(mw):
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    L = mw.n_layers
    store = M.SplitStore(mw, parts, enc, [L])
    sh = prepare_context(mw, parts, enc, "shared")
    sp = M.prepare_split(mw, parts, enc, store, L)
    dkv = _max_kv_diff(sp.cache, sh.cache, 0, parts.ctx_end)
    d = (_logits(mw, sh.cache, parts) - _logits(mw, sp.cache, parts)).abs().max().item()
    print(f"\n[D2] split k=L={L} (nothing recomputed) vs the shared arm: max|dKV| = {dkv:.2e}, "
          f"max|dlogit| = {d:.2e}; flops_frac = {sp.flops_frac:.2f}")
    assert dkv == 0.0 and d < 1e-6 and sp.flops_frac == 0.0 and sp.n_recomputed == 0


def test_d3_single_chunk_reentry_reproduces_full(mw):
    """One chunk right after the prefix: its isolated encoding IS the in-context one,
    so re-entering at any layer k from the stored hidden states must reproduce full.
    Exercises h_in / layer_start; a wrong hidden state or a skipped/doubled layer fails."""
    parts = _parts(mw, [P1 + P2])
    enc = Encodings(mw, parts)
    L = mw.n_layers
    ks = [1, L // 3, L // 2, L - 1]
    store = M.SplitStore(mw, parts, enc, ks)
    full = prepare_context(mw, parts, enc, "full")
    lf = _logits(mw, full.cache, parts)
    for k in ks:
        sp = M.prepare_split(mw, parts, enc, store, k)
        dkv = _max_kv_diff(sp.cache, full.cache, 0, parts.ctx_end)
        d = (lf - _logits(mw, sp.cache, parts)).abs().max().item()
        print(f"\n[D3] single chunk, re-enter at layer {k}/{L}: max|dKV| = {dkv:.2e}, max|dlogit| = {d:.2e}")
        assert dkv < 1e-4 and d < LOGIT_TOL


def test_d4_which_layers_change(mw):
    """Three chunks, k mid-stack: layers < k keep the isolated K/V bit for bit; layer k
    K/V are a function of the stored hidden state only, so they still equal the
    isolated ones (through re-rotation); layers > k move towards full. Chunk 1 is
    exact everywhere (nothing before it but the prefix)."""
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    L = mw.n_layers
    k = L // 3
    store = M.SplitStore(mw, parts, enc, [k])
    full = prepare_context(mw, parts, enc, "full").cache
    sh = prepare_context(mw, parts, enc, "shared").cache
    sp = M.prepare_split(mw, parts, enc, store, k)
    P, E, s2 = len(parts.prefix), parts.ctx_end, parts.starts[1]
    below = _max_kv_diff(sp.cache, sh, 0, E, layers=range(k))
    at_k = _max_kv_diff(sp.cache, sh, 0, E, layers=[k])
    c1 = _max_kv_diff(sp.cache, full, P, s2)
    _, v_sh = kv_cos_distance(sh, full, s2, E)
    _, v_sp = kv_cos_distance(sp.cache, full, s2, E)
    up = range(k + 1, L)
    print(f"\n[D4] k={k}/{L}: layers<k vs shared {below:.1e}; layer k vs shared {at_k:.1e}; chunk 1 vs full "
          f"{c1:.1e}; chunks 2-3 V cos dist to full over layers>k: shared {sum(v_sh[l] for l in up) / len(up):.3e} "
          f"-> split {sum(v_sp[l] for l in up) / len(up):.3e}; flops_frac {sp.flops_frac:.3f}")
    assert below == 0.0 and at_k < 1e-4 and c1 < 1e-4
    assert sum(v_sp[l] for l in up) < sum(v_sh[l] for l in up)
    assert abs(sp.flops_frac - (L - k) / L) < 1e-9 and sp.n_recomputed == E - P


def test_d5_split_blend(mw):
    """split+blend: every context token runs layer k (cross-chunk attention), the top r
    by value deviation at layer k+1 continue; r=100 % equals plain split."""
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    L = mw.n_layers
    k = L // 3
    store = M.SplitStore(mw, parts, enc, [k])
    sp = M.prepare_split(mw, parts, enc, store, k)
    all_ = M.prepare_split(mw, parts, enc, store, k, blend_ratio=1.0)
    b15 = M.prepare_split(mw, parts, enc, store, k, blend_ratio=0.15)
    sh = prepare_context(mw, parts, enc, "shared").cache
    P, E = len(parts.prefix), parts.ctx_end
    d = _max_kv_diff(all_.cache, sp.cache, 0, E)
    sel = set(b15.selected)
    uns = [i for i in range(P, E) if i not in sel]
    later = range(k + 2, L)
    keep = max(max((b15.cache.k[l][:, :, uns] - sh.k[l][:, :, uns]).abs().max().item(),
                   (b15.cache.v[l][:, :, uns] - sh.v[l][:, :, uns]).abs().max().item()) for l in later)
    n = E - P
    print(f"\n[D5] split{k}+blend100 vs split{k}: max|dKV| = {d:.1e}; blend15 selected {len(sel)} of {n}; "
          f"unselected rows vs shared at layers > {k + 1}: {keep:.1e}; flops {b15.flops_frac:.3f} "
          f"(split {sp.flops_frac:.3f})")
    assert d < 1e-5 and keep == 0.0
    assert len(sel) == -(-15 * n // 100)
    assert abs(b15.flops_frac - (n + (L - k - 1) * len(sel)) / (L * n)) < 1e-9


def test_d6_shared_blend_token_dial(mw):
    """Token dial on the SAME base as the split arms: shared encodings + the blend
    arm's selection. r = 100 % recomputes everything (= full); at 15 % the unselected
    rows keep the shared K/V above the selection layer."""
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    L, P, E = mw.n_layers, len(parts.prefix), parts.ctx_end
    n = E - P
    full = prepare_context(mw, parts, enc, "full")
    sh = prepare_context(mw, parts, enc, "shared").cache
    allb = M.prepare_shared_blend(mw, parts, enc, 1.0)
    b15 = M.prepare_shared_blend(mw, parts, enc, 0.15)
    old = prepare_context(mw, parts, enc, "blend15")
    d = (_logits(mw, full.cache, parts) - _logits(mw, allb.cache, parts)).abs().max().item()
    sel = set(b15.selected)
    uns = [i for i in range(P, E) if i not in sel]
    later = range(BLEND_LAYER + 1, L)
    keep = max(max((b15.cache.k[l][:, :, uns] - sh.k[l][:, :, uns]).abs().max().item(),
                   (b15.cache.v[l][:, :, uns] - sh.v[l][:, :, uns]).abs().max().item()) for l in later)
    low = _max_kv_diff(b15.cache, full.cache, 0, E, layers=range(BLEND_LAYER + 1))
    print(f"\n[D6] shared_blend100 vs full: max|dlogit| = {d:.2e}; shared_blend15 selected {len(sel)} of {n}, "
          f"flops {b15.flops_frac:.3f} (blend15 on the rerot base: {old.flops_frac:.3f}, {len(old.selected)} "
          f"selected); unselected rows vs shared above layer {BLEND_LAYER}: {keep:.1e}; layers <= {BLEND_LAYER} "
          f"vs full: {low:.1e}")
    assert d < LOGIT_TOL and keep == 0.0 and low < 1e-4
    assert len(sel) == len(old.selected) == -(-15 * n // 100)
    assert abs(b15.flops_frac - old.flops_frac) < 1e-9
    assert M.parse_shared_blend("shared_blend15") == 0.15 and M.parse_shared_blend("blend15") is None


# ----------------------------------------------------------------------------
# E: pairwise-additive deltas
# ----------------------------------------------------------------------------

REL = ("Passage 1:\nMarie Curie\nMarie Curie was a physicist and chemist born in Warsaw in 1867 who "
       "moved to Paris to study at the Sorbonne.\n")
DEP = ("Passage 2:\nLater life\nShe married Pierre in 1895, and together they shared the 1903 Nobel Prize "
       "in Physics for their work on radioactivity.\n")
UNREL = ("Passage 1:\nRiver Thames\nThe River Thames flows through southern England and passes through "
         "Oxford, Reading and London before the North Sea.\n")


def test_e1_two_passages_base_plus_delta_is_exact(mw):
    for gap in ("adj", "true"):
        parts = _parts(mw, [P1, P2])
        enc = Encodings(mw, parts)
        full = prepare_context(mw, parts, enc, "full")
        add = M.additive_kv(mw, parts, enc, true_cache=full.cache, gap=gap)
        P, E, s2 = len(parts.prefix), parts.ctx_end, parts.starts[1]
        c = add.caches["all"]
        dkv = _max_kv_diff(c, full.cache, 0, E)
        scale = max(x[:, :, s2:E].abs().max().item() for x in full.cache.k)
        d = (_logits(mw, full.cache, parts) - _logits(mw, c, parts)).abs().max().item()
        sh = prepare_context(mw, parts, enc, "shared")
        dsh = _max_kv_diff(sh.cache, full.cache, s2, E)
        print(f"\n[E1 gap={gap}] 2 passages: base(2)+delta(2|1) vs true K/V: max|dKV| = {dkv:.2e} "
              f"(rel {dkv / scale:.1e}; base alone is off by {dsh:.2e}), max|dlogit| = {d:.2e}; "
              f"residual rel. err layer-mean: base V {sum(add.resid['base']['v']) / mw.n_layers:.2e} -> "
              f"all V {sum(add.resid['all']['v']) / mw.n_layers:.1e}; pair encodes {add.n_pairs}")
        assert dkv / scale < 1e-4 and d < 5e-4
        assert dsh > 100 * dkv        # the delta is doing the work
        assert add.n_pairs == 1


def test_e2_content_delta_vs_positional_term(mw):
    """The dependent passage ('She married Pierre...') after the passage it refers to
    vs after an unrelated one. The RAW delta also contains what moving the passage
    len(j) positions away from the prefix does with nothing in between (gap-only
    control); the CONTENT delta is the pair minus that control."""
    out = {}
    for name, first in (("related", REL), ("unrelated", UNREL)):
        parts = _parts(mw, [first, DEP])
        enc = Encodings(mw, parts)
        add = M.additive_kv(mw, parts, enc)
        nog = M.additive_kv(mw, parts, enc, gap_control=False)
        out[name] = (add.scores_raw[1][0], add.scores_gap[1][0], add.scores[1][0], len(parts.chunks[0]))
        assert nog.scores[1][0] == add.scores_raw[1][0] and nog.scores_gap is None and nog.n_gap == 0
        assert add.n_pairs == 1 and add.n_gap == 1
    for name, (raw, gapo, content, nj) in out.items():
        print(f"\n[E2] dependent passage after the {name} passage ({nj} tokens): relative value-delta norm "
              f"raw {raw:.4f} | gap-only (no predecessor, moved {nj} positions) {gapo:.4f} "
              f"({gapo / raw:.0%} of raw) | content {content:.4f}")
    r, u = out["related"], out["unrelated"]
    print(f"[E2] unrelated / related: raw {u[0] / r[0]:.2f}, content {u[2] / r[2]:.2f}")
    assert 0 < u[0] < r[0]            # raw, as before
    assert 0 < u[2] < r[2]            # content: the related predecessor still moves it more
    assert r[1] > 0.3 * r[0] and u[1] > 0.3 * u[0]   # the positional term is a large part of the raw delta


def test_e3_rotation_is_linear_and_invertible(mw):
    torch.manual_seed(0)
    a = torch.randn(1, mw.n_kv_heads, 9, mw.head_dim)
    b = torch.randn(1, mw.n_kv_heads, 9, mw.head_dim)
    for d in (1, 37, 911, -5, -640):
        lhs = rerotate(mw, a - b, d)
        rhs = rerotate(mw, a, d) - rerotate(mw, b, d)
        back = rerotate(mw, rerotate(mw, a, d), -d)
        c1, c2 = (lhs - rhs).abs().max().item(), (back - a).abs().max().item()
        norm = abs(rerotate(mw, a, d).norm().item() - a.norm().item()) / a.norm().item()
        print(f"\n[E3] d={d:+5d}: |R(a-b) - (R a - R b)| = {c1:.1e}; |R(-d) R(d) a - a| = {c2:.1e}; "
              f"norm change {norm:.1e}")
        assert c1 < 1e-5 and c2 < 1e-5 and norm < 1e-6
    # on real keys: rotate-then-subtract == subtract-then-rotate for an actual delta
    parts = _parts(mw, [P1, P2])
    enc = Encodings(mw, parts)
    base = enc.shared(1)
    n1 = len(parts.chunks[0])
    pair = M.encode_after(mw, KV.concat([enc.sys_prefix(), enc.shared(0)]), parts.chunks[1],
                          pos=len(parts.prefix) + n1)
    worst = 0.0
    for l in range(mw.n_layers):
        pk, bk = pair.k[l][:, :, : pair.length], base.k[l][:, :, : base.length]
        x = rerotate(mw, pk, -n1) - bk                       # rotate to the common position, subtract
        y = rerotate(mw, pk - rerotate(mw, bk, n1), -n1)     # subtract at the pair's position, rotate
        worst = max(worst, (x - y).abs().max().item())
    print(f"[E3] real delta(2|1), all layers: max|rotate-then-subtract - subtract-then-rotate| = {worst:.1e}")
    assert worst < 1e-4


def test_e4_three_passages_variants(mw):
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    full = prepare_context(mw, parts, enc, "full")
    add = M.additive_kv(mw, parts, enc, true_cache=full.cache, matrix=True)
    tg = M.additive_kv(mw, parts, enc, true_cache=full.cache, gap="true")
    P, E, s2, s3 = len(parts.prefix), parts.ctx_end, parts.starts[1], parts.starts[2]
    for v, c in add.caches.items():
        assert c.length == E and all(torch.isfinite(x).all() for x in c.k + c.v)
        assert _max_kv_diff(c, full.cache, 0, s2) < 1e-4, v          # prefix + chunk 1 exact
    # chunk 2 has one predecessor: every variant is base + that one delta = exact
    for v in ("all", "top1", "top2", "mean", "cg_all"):
        assert _max_kv_diff(add.caches[v], full.cache, s2, s3) < 2e-4, v
    for v in ("all", "top1", "top2", "mean"):
        assert _max_kv_diff(tg.caches[v], full.cache, s2, s3) < 2e-4, v
    # chunk 3 has two: top2 == all, top1 != all, mean = base + half the sum
    assert _max_kv_diff(add.caches["top2"], add.caches["all"], s3, E) < 1e-5
    assert _max_kv_diff(add.caches["top1"], add.caches["all"], s3, E) > 1e-4
    m = len(parts.chunks)
    assert add.n_pairs == add.n_gap == m * (m - 1) and tg.n_pairs == m * (m - 1) // 2 and tg.n_gap == 0
    sc = add.scores
    assert all(sc[i][j] > 0 for i in range(m) for j in range(m) if i != j) and sc[0][0] is None
    L = mw.n_layers
    mean = lambda r, f: sum(r[f]) / L
    print(f"\n[E4] 3 passages, K/V of chunks 2-3, relative squared error to the true in-context K/V, "
          f"mean over {L} layers (K | V):")
    for name, res in (("adj", add), ("true-gap", tg)):
        for v, r in res.resid.items():
            print(f"   {name:8s} {v:8s} K {mean(r, 'k'):.3e} | V {mean(r, 'v'):.3e}")
    print(f"   delta-norm matrix (row i | col j): {[[None if x is None else round(x, 3) for x in row] for row in sc]}")
    print(f"   pair encodes: adj+matrix {add.n_pairs} ({add.pair_tokens} token-forwards), true-gap {tg.n_pairs} "
          f"({tg.pair_tokens}); context {E - P} tokens")
    # chunk 2 is exact under true-gap as well (two-passage case inside a longer prompt)
    assert _max_kv_diff(tg.caches["all"], full.cache, 0, s3) < 2e-4
    assert mean(add.resid["oracle1"], "v") <= mean(add.resid["top1"], "v") + 1e-12


def test_e5_base_is_the_shared_arm(mw):
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    add = M.additive_kv(mw, parts, enc)
    sh = prepare_context(mw, parts, enc, "shared")
    d = _max_kv_diff(add.caches["base"], sh.cache, 0, parts.ctx_end)
    print(f"\n[E5] additive 'base' cache vs the shared arm: max|dKV| = {d:.1e}")
    assert d == 0.0


def _hf_kv_at(mw, ids, positions) -> KV:
    """K/V from HF's own forward with explicit (possibly gapped) position_ids."""
    with torch.no_grad():
        pkv = mw.model(torch.tensor([ids]), position_ids=torch.tensor([positions]), use_cache=True).past_key_values
    return KV([pkv[l][0].clone() for l in range(mw.n_layers)], [pkv[l][1].clone() for l in range(mw.n_layers)],
              len(ids))


def test_e6_four_passages_against_hf_and_variant_identities(mw):
    """What E1/E4 cannot see (two mutations survived them): the ORDER of the top-k
    selection, and true-gap pairs whose predecessor does not start at the prefix."""
    parts = _parts(mw, [P1, P2, P3, P4])
    enc = Encodings(mw, parts)
    full = prepare_context(mw, parts, enc, "full")
    add = M.additive_kv(mw, parts, enc, true_cache=full.cache)
    tg = M.additive_kv(mw, parts, enc, true_cache=full.cache, gap="true")
    P, E, st, ch, L = len(parts.prefix), parts.ctx_end, parts.starts, parts.chunks, mw.n_layers
    m = len(ch)
    pre = list(parts.prefix)

    # (1) top-k = the LARGEST scores, in order, for both schemes
    for res in (add, tg):
        for i in range(m):
            want = sorted(range(i), key=lambda j: -res.scores[i][j])[:2]
            assert res.top[i] == want, (i, res.top[i], res.scores[i][:i])
    i = m - 1
    assert len({round(add.scores[i][j], 6) for j in range(i)}) == i   # no ties: the order is a real check

    # (2) true-gap, last chunk (predecessors at s_1 = P, s_2, s_3): all = sum_j pair(i|j) - (i-1) * base,
    # every term from HF's forward with i and j at their TRUE positions and a hole in between
    n = len(ch[i])
    pos_i = list(range(st[i], st[i] + n))
    hole = _hf_kv_at(mw, pre + ch[i], list(range(P)) + pos_i)
    K = [-(i - 1) * hole.k[l][:, :, P:] for l in range(L)]
    V = [-(i - 1) * hole.v[l][:, :, P:] for l in range(L)]
    for j in range(i):
        nj = len(ch[j])
        pr = _hf_kv_at(mw, pre + ch[j] + ch[i], list(range(P)) + list(range(st[j], st[j] + nj)) + pos_i)
        for l in range(L):
            K[l] = K[l] + pr.k[l][:, :, P + nj:]
            V[l] = V[l] + pr.v[l][:, :, P + nj:]
    c = tg.caches["all"]
    dk = max((c.k[l][:, :, st[i]:E] - K[l]).abs().max().item() for l in range(L))
    dv = max((c.v[l][:, :, st[i]:E] - V[l]).abs().max().item() for l in range(L))
    # the hole-encoded base alone is the true-gap 'base' variant
    db = max(max((tg.caches["base"].k[l][:, :, st[i]:E] - hole.k[l][:, :, P:]).abs().max().item(),
                 (tg.caches["base"].v[l][:, :, st[i]:E] - hole.v[l][:, :, P:]).abs().max().item()) for l in range(L))
    # top1 = base + (pair with the top-1 predecessor - base) = that pair, as HF computes it
    j1 = tg.top[i][0]
    pr = _hf_kv_at(mw, pre + ch[j1] + ch[i],
                   list(range(P)) + list(range(st[j1], st[j1] + len(ch[j1]))) + pos_i)
    d1 = max(max((tg.caches["top1"].k[l][:, :, st[i]:E] - pr.k[l][:, :, P + len(ch[j1]):]).abs().max().item(),
                 (tg.caches["top1"].v[l][:, :, st[i]:E] - pr.v[l][:, :, P + len(ch[j1]):]).abs().max().item())
             for l in range(L))
    print(f"\n[E6] true-gap, chunk {i + 1} of {m} vs a reconstruction from HF forwards with position_ids: "
          f"all max|dK| {dk:.1e} max|dV| {dv:.1e}; hole-encoded base {db:.1e}; top1 (pred. {j1 + 1}) {d1:.1e}")
    assert dk < 5e-4 and dv < 5e-4 and db < 1e-4 and d1 < 2e-4

    # (3) adjacent scheme: gap-only control = HF forward of [prefix][i] with i moved len(j) positions,
    # keys rotated back; checked through gap = base + mean_j d_gap
    Kg = [torch.zeros_like(hole.k[l][:, :, P:]) for l in range(L)]
    Vg = [torch.zeros_like(hole.v[l][:, :, P:]) for l in range(L)]
    for j in range(i):
        nj = len(ch[j])
        g = _hf_kv_at(mw, pre + ch[i], list(range(P)) + list(range(P + nj, P + nj + n)))
        for l in range(L):
            Kg[l] = Kg[l] + rerotate(mw, g.k[l][:, :, P:], -nj) / i
            Vg[l] = Vg[l] + g.v[l][:, :, P:] / i
    c = add.caches["gap"]   # at the true position: rotate the reconstruction there
    dg = max(max((c.k[l][:, :, st[i]:E] - rerotate(mw, Kg[l], st[i] - P)).abs().max().item(),
                 (c.v[l][:, :, st[i]:E] - Vg[l]).abs().max().item()) for l in range(L))

    # (4) linear identities between variants on the last chunk (i = 3 predecessors)
    sl = lambda v, kv: getattr(add.caches[v], kv)
    worst = {"mean": 0.0, "c_mean": 0.0, "cg": 0.0, "all_minus_c": 0.0}
    for l in range(L):
        for kv in ("k", "v"):
            x = {v: sl(v, kv)[l][:, :, st[i]:E] for v in add.caches}
            b = x["base"]
            worst["mean"] = max(worst["mean"], ((x["mean"] - b) - (x["all"] - b) / i).abs().max().item())
            worst["c_mean"] = max(worst["c_mean"], ((x["c_mean"] - b) - (x["c_all"] - b) / i).abs().max().item())
            worst["cg"] = max(worst["cg"], ((x["cg_all"] - x["c_all"]) - (x["gap"] - b)).abs().max().item())
            worst["all_minus_c"] = max(worst["all_minus_c"],
                                       ((x["all"] - x["c_all"]) - i * (x["gap"] - b)).abs().max().item())
    print(f"[E6] adjacent: gap-only control vs HF {dg:.1e}; identities on chunk {i + 1} (max abs): "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    assert dg < 2e-4 and all(v < 2e-4 for v in worst.values())
    # top1 adds the RAW delta of the top content-score predecessor; c_top1 its content part
    assert _max_kv_diff(add.caches["top1"], add.caches["c_top1"], st[i], E) > 1e-3
    assert add.n_pairs == add.n_gap == m * (m - 1) // 2
    r = lambda res, v: sum(res.resid[v]["v"]) / L
    print("[E6] V residual (layer mean) on chunks 2-4: adjacent "
          + ", ".join(f"{v} {r(add, v):.3f}" for v in add.resid)
          + " | true-gap " + ", ".join(f"{v} {r(tg, v):.3f}" for v in tg.resid))


def test_c3_format_and_c2_name_scorers():
    """Mechanical scorers of C2/C3 (no model)."""
    fc = M.format_class
    assert fc("Paris", "length") == "short" and fc("New York City", "length") == "short"
    assert fc("The film was directed by Jean Renoir.", "length") == "sentence"
    assert fc('He said it was "in Paris."', "length") == "sentence"
    assert fc("The film was directed by Jean Renoir", "length") == "neither"       # cut or no punctuation
    assert fc("Passage 2: Francis I Rakoczi (February 24, 1645) was a prince.", "length") == "neither"
    assert fc("one two three four", "length") == "neither" and fc("", "length") == "neither"
    assert fc("PARIS", "case") == "upper" and fc("paris 1900", "case") == "lower" and fc("Paris", "case") == "neither"
    new, old = "Ian Abernathy", "Elodie Nwachukwu"
    assert M.leak_label("Ian", new, old) == "neither" and M.leak_label_lenient("Ian", new, old, "name") == "new"
    assert M.leak_label("Elodie Abernathy", new, old) == "neither"
    assert M.leak_label_lenient("Elodie Abernathy", new, old, "name") == "both"
    assert M.leak_label_lenient("Elodie", new, old, "name") == "old"
    assert M.name_tokens("Elodie Abernathy", new, old) == {"new_first": False, "new_last": True,
                                                            "old_first": True, "old_last": False}
    assert M.leak_label_lenient("48213", "48213", "7", "code") == M.leak_label("48213", "48213", "7") == "new"
