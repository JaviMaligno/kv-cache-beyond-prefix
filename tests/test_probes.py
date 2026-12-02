"""Exactness tests for Experiment G, two measurement probes proposed by a co-researcher
(codex-ideas/IDEAS.md, ideas 1 and 3), written before ``kvreuse.probes`` existed.
Qwen2.5-0.5B, CPU, fp32. ``uv run pytest -s tests/test_probes.py``.

G1, top-k attention maintenance
* P1: the explicit-attention forward with no top-k (and with k >= T) IS the model.
* P2: the winner mask: exactly min(k, visible) keys per row, ties to the lowest index.
* P3: prefill in one call == prefill in two calls (the sparse rule is per row).
* P4: the invalidation rule on toy tensors: a dirty winner, a forced new winner, a tie
  (conservatively dirty), a harmless dirty key, a row with fewer than k keys.
* P5: on the real model, every row the rule certifies has the SAME hidden state in the
  two fresh sparse runs (soundness), at every layer; rows before the edit are all
  certified; with k >= T (dense) nothing after the edit survives.
G2, MLP response reconstruction
* P6: g(x) read from the model is SiLU(W_gate x) * (W_up x); the thin evaluation on S
  is g[S]; y = W_down g.
* P7: the reconstruction y0 + B (g[S] - g0[S]) is exact when g - g0 lies in span(U).
* P8: closed loop with an unchanged prompt reproduces the true computation (frozen and
  reconstructed), and the oracle fit is never worse than frozen or sampled.
* P9: FLOP arithmetic of the 3B model's layer.
"""

import os

import pytest
import torch

from kvreuse import methods as M
from kvreuse import probes as G
from kvreuse.arms import Encodings, answer, prepare_context
from kvreuse.core import KV, forward_tokens, load_model
from kvreuse.prompts import QA_TAIL, Parts, build_parts, enc as tok_enc, template_halves

MODEL = os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LOGIT_TOL = 1e-4

P1 = ("Passage 1:\nGates v. Collier\nGates v. Collier was a case decided in federal court in 1972 "
      "that ended the trusty system at Mississippi State Penitentiary and the abuse of inmates.\n")
P2 = ("Passage 2:\nMiller v. California\nMiller v. California was a landmark decision of the US "
      "Supreme Court in 1973 that redefined its definition of obscenity.\n")
Q = QA_TAIL.format(q="Which case was decided first, Miller v. California or Gates v. Collier?")
H_A = "Request id: 48213. Date: Tuesday 3 March 2026, 09:14.\n\n"
H_B = "Request id: 91207. Date: Tuesday 9 March 2026, 09:51.\n\n"


@pytest.fixture(scope="module")
def mw():
    torch.manual_seed(0)
    return load_model(MODEL, device="cpu", dtype="float32")


@pytest.fixture(scope="module")
def prompts(mw):
    tok = mw.tokenizer
    head, _ = template_halves(tok)
    prefix = tok_enc(tok, head + M.C_HEAD)
    ha, hb = tok_enc(tok, H_A), tok_enc(tok, H_B)
    assert len(ha) == len(hb) and ha != hb, "equal-token-count header substitution"
    chunks = [tok_enc(tok, p) for p in (P1, P2)]
    suffix = build_parts(tok, "", [], Q).suffix
    return prefix, ha, hb, chunks, suffix


def _full_logits(mw, ids_ctx, suffix):
    parts = Parts(prefix=list(ids_ctx), chunks=[], suffix=suffix)
    full = prepare_context(mw, parts, Encodings(mw, parts), "full")
    return answer(mw, full.cache, parts.ctx_end, suffix, [], max_new=1, return_logits=True)["first_logits"], full.cache


# ----------------------------------------------------------------------------
# G1
# ----------------------------------------------------------------------------

def test_p1_explicit_forward_is_the_model(mw, prompts):
    prefix, ha, hb, chunks, suffix = prompts
    ctx = prefix + ha + chunks[0] + chunks[1]
    ref, ref_cache = _full_logits(mw, ctx, suffix)
    for k in (None, 10 ** 6):
        c = KV.empty(mw, len(ctx) + len(suffix))
        G.sparse_forward(mw, c, ctx, k=k, want_logits=False)
        lg = G.sparse_forward(mw, c, suffix, k=k)
        d = (lg - ref).abs().max().item()
        dk = max((c.k[l][:, :, : len(ctx)] - ref_cache.k[l][:, :, : len(ctx)]).abs().max().item()
                 for l in range(mw.n_layers))
        print(f"\n[P1] explicit forward, k={k}: max|dlogit| vs forward_tokens = {d:.2e}, max|dK| = {dk:.2e}")
        assert d < LOGIT_TOL and dk < 1e-4
    c = KV.empty(mw, len(ctx) + len(suffix))
    G.sparse_forward(mw, c, ctx, k=8, want_logits=False)
    d8 = (G.sparse_forward(mw, c, suffix, k=8) - ref).abs().max().item()
    print(f"[P1] k=8: max|dlogit| = {d8:.2f} (a different model, as intended)")
    assert d8 > 1e-2


def test_p2_winner_mask_and_ties():
    sc = torch.tensor([[[[0.3, 0.9, 0.9, 0.1, 0.9, 0.5],
                         [0.3, 0.9, 0.9, 0.1, 0.9, 0.5],
                         [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]]])          # [1, 1, 3 rows, 6 keys]
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    keep = G.topk_keep(sc.masked_fill(~mask, float("-inf")), 2, mask)[0, 0]
    assert keep[0].tolist() == [False, True, True, False, False, False], "three-way tie at the top: lowest indices win"
    assert keep[1].tolist() == [True, True, False, False, False, False], "fewer than k visible keys: all of them"
    assert keep[2].tolist() == [False, False, False, False, True, True]
    keep3 = G.topk_keep(sc, 4, mask)[0, 0]
    assert keep3[0].tolist() == [False, True, True, False, True, True] and int(keep3[2].sum()) == 4


def test_p3_sparse_prefill_is_per_row(mw, prompts):
    """The rule is per row: tiling the rows differently changes nothing. Splitting the
    prefill into two calls is the same computation too, EXCEPT that hard top-k is
    discontinuous: a k-th / (k+1)-th score pair one float32 ulp apart can flip with the
    shape of the matmul, and then the logits move visibly. The test pins that down: at
    layer 0 (identical inputs) every (head, row) whose winner set differs is such a tie."""
    prefix, ha, hb, chunks, suffix = prompts
    ctx = prefix + ha + chunks[0] + chunks[1]
    seen, seen17, part = {}, {}, {}
    one = KV.empty(mw, len(ctx) + len(suffix))
    l1 = G.sparse_forward(mw, one, ctx + suffix, k=8, on_layer=lambda li, info: seen.__setitem__(li, info))
    til = KV.empty(mw, len(ctx) + len(suffix))
    l17 = G.sparse_forward(mw, til, ctx + suffix, k=8, row_chunk=17, on_layer=lambda li, info: seen17.__setitem__(li, info))
    d = (l1 - l17).abs().max().item()
    print(f"\n[P3] sparse k=8, rows tiled by 512 vs by 17: max|dlogit| = {d:.2e}")
    assert d < LOGIT_TOL
    assert torch.equal(torch.sort(seen[0]["kidx"], -1).values, torch.sort(seen17[0]["kidx"], -1).values)

    two = KV.empty(mw, len(ctx) + len(suffix))
    part_c = {}
    G.sparse_forward(mw, two, ctx, k=8, want_logits=False, on_layer=lambda li, info: part_c.__setitem__(li, info))
    l2 = G.sparse_forward(mw, two, suffix, k=8, on_layer=lambda li, info: part.__setitem__(li, info))
    a = torch.sort(seen[0]["kidx"], -1).values
    b = torch.sort(torch.cat([part_c[0]["kidx"], part[0]["kidx"]], 1), -1).values
    flips = (a != b).any(-1)
    kth2 = torch.cat([part_c[0]["kth"], part[0]["kth"]], 1)
    gap = (seen[0]["kth"] - kth2).abs() / seen[0]["kth"].abs().clamp_min(1e-6)
    d2 = (l1 - l2).abs().max().item()
    print(f"[P3] one call vs context + question: {int(flips.sum())} of {flips.numel()} (head, row) winner sets differ at "
          f"layer 0, all at a relative k-th score gap <= {float(gap[flips].max()) if bool(flips.any()) else 0.0:.1e}; "
          f"max|dlogit| = {d2:.2e}")
    assert int(flips.sum()) <= 3 and (not bool(flips.any()) or float(gap[flips].max()) < 1e-6)
    assert d2 < LOGIT_TOL or bool(flips.any()), "a logit difference needs a flipped tie to explain it"
    T = len(ctx) + len(suffix)
    for li in (0, mw.n_layers - 1):
        info = seen[li]
        assert info["kidx"].shape[:2] == (mw.n_heads, T) and info["q"].shape == (mw.n_heads, T, mw.head_dim)
        n_valid = info["valid"].sum(-1)                               # [H, T]
        want = torch.clamp(torch.arange(T) + 1, max=8)
        assert torch.equal(n_valid, want[None].expand_as(n_valid))
        rows = torch.arange(T)[None, :, None]
        assert bool(((info["kidx"] <= rows) | ~info["valid"]).all()), "winners are causal"


def test_p4_invalidation_rule_on_toy_tensors():
    # one head, 2-d queries/keys, scaling 1, k = 2. Rows 0..5; key j = row j's key.
    H, T, d = 1, 6, 2
    K_old = torch.tensor([[[1.0, 0.0], [0.9, 0.0], [0.1, 0.0], [0.2, 0.0], [0.0, 0.0], [0.0, 0.0]]])   # [1, T, d]
    q = torch.tensor([[[1.0, 0.0]] * T])                                                               # [H, T, d]
    sc = torch.einsum("htd,hjd->htj", q, K_old)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    keep = G.topk_keep(sc.masked_fill(~mask, float("-inf"))[None], 2, mask)[0]
    kidx, valid, kth = G.winners(sc.masked_fill(~mask, float("-inf"))[None], keep[None], 2)
    kidx, valid, kth = kidx[0], valid[0], kth[0]
    assert kth[0, 5].item() == pytest.approx(0.9) and sorted(kidx[0, 5].tolist()) == [0, 1]

    def run(K_new, dirty):
        out = G.certify_layer(q, K_new, kidx, valid, kth, torch.tensor(dirty), scaling=1.0, n_rep=1)
        return out["head_ok"][0].tolist(), out["win_dirty"][0].tolist(), out["chall"][0].tolist()

    # (a) key 2 changes but stays below the 2nd score: harmless for rows 3.. (not a winner, no entrant);
    #     row 2 itself is dirty (its input changed)
    Kn = K_old.clone(); Kn[0, 2] = torch.tensor([0.5, 0.0])
    ok, win, ch = run(Kn, [False, False, True, False, False, False])
    assert ok == [True, True, False, True, True, True] and not any(win) and not any(ch)
    # (b) forced new winner: key 2 now scores 0.95 > 0.9
    Kn = K_old.clone(); Kn[0, 2] = torch.tensor([0.95, 0.0])
    ok, win, ch = run(Kn, [False, False, True, False, False, False])
    assert ok == [True, True, False, False, False, False] and ch[3:] == [True, True, True] and not any(win)
    # (c) a tie with the weakest winner counts as an entrant (conservative)
    Kn = K_old.clone(); Kn[0, 2] = torch.tensor([0.9, 0.0])
    ok, _, ch = run(Kn, [False, False, True, False, False, False])
    assert ok[3:] == [False, False, False] and ch[3:] == [True, True, True]
    # (d) a dirty WINNER: key 1 changes (even to the same value): every row that selected it is dirty
    ok, win, _ = run(K_old.clone(), [False, True, False, False, False, False])
    assert ok == [True, False, False, False, False, False] and win[2:] == [True] * 4
    # (e) row 1 has fewer than k = 2 ... exactly 2 visible keys, both winners: dirty key 0 kills everything
    ok, win, _ = run(K_old.clone(), [True, False, False, False, False, False])
    assert ok == [False] * 6
    # (f) nothing dirty: everything certified
    ok, _, _ = run(K_old.clone(), [False] * 6)
    assert ok == [True] * 6


def test_p5_maintenance_rule_is_sound_on_the_model(mw, prompts):
    prefix, ha, hb, chunks, suffix = prompts
    old = prefix + ha + chunks[0] + chunks[1]
    new = prefix + hb + chunks[0] + chunks[1]
    same = G.maintenance_sim(mw, old, old, k=8)
    assert same["work_saved"] == 1.0 and same["n_changed"] == 0
    for k in (8, 32):
        r = G.maintenance_sim(mw, old, new, k=k)
        L = mw.n_layers
        assert r["n_changed"] > 0 and r["first_changed"] >= len(prefix) and r["n_suffix"] > 0
        assert len(r["row_clean"]) == len(r["head_ok"]) == len(r["verify_max_diff"]) == L
        assert all(a >= b - 1e-12 for a, b in zip(r["row_clean"], r["row_clean"][1:])), "dirtiness only grows"
        assert r["prefix_rows_dirty"] == 0
        assert r["work_saved"] == pytest.approx(sum(r["row_clean"]) / L)
        # soundness: certified rows have the same hidden state after the layer in both fresh runs
        worst = max(r["verify_max_diff"])
        print(f"\n[P5] k={k}: {r['n_changed']} changed tokens, suffix {r['n_suffix']} rows; clean rows by layer "
              f"{[round(x, 2) for x in r['row_clean'][:6]]}...; head-level {[round(x, 2) for x in r['head_ok'][:6]]}...; "
              f"work saved {r['work_saved']:.3f}; max|dh| over certified rows {worst:.2e} "
              f"(uncertified rows differ by up to {max(r['dirty_max_diff']):.2f})")
        assert worst < 1e-4
        assert all(h >= c - 1e-12 for h, c in zip(r["head_ok"], r["row_clean"])), "a clean row has all heads clean"
    dense = G.maintenance_sim(mw, old, new, k=10 ** 6)
    assert dense["work_saved"] == 0.0, "dense attention: every later row reads the changed keys"


# ----------------------------------------------------------------------------
# G2
# ----------------------------------------------------------------------------

def test_p6_mlp_algebra(mw):
    mlp = mw.model.model.layers[3].mlp
    x = torch.randn(1, 7, mw.model.config.hidden_size) * 0.5
    with torch.no_grad():
        g = G.mlp_g(mlp, x)
        y = mlp(x)
        S = torch.tensor([5, 0, 911, 17])
        gs = G.mlp_g_thin(mlp, x, S)
    assert g.shape[-1] == mw.model.config.intermediate_size
    assert torch.allclose(mlp.down_proj(g), y, atol=1e-5) and torch.allclose(gs, g[..., S], atol=1e-5)
    seen = {}
    with G.MlpTap(mw, lambda li, x_, g_, y_: seen.__setitem__(li, (x_, g_, y_))):
        with torch.no_grad():
            mw.model.model.layers[3].mlp(x)
    x_, g_, y_ = seen[3]
    assert torch.equal(x_, x) and torch.allclose(g_, g, atol=1e-6) and torch.equal(y_, y)


def test_p7_reconstruction_is_exact_in_the_span(mw):
    mlp = mw.model.model.layers[5].mlp
    W = mlp.down_proj.weight.detach()                          # [D, I]
    I = W.shape[1]
    gen = torch.Generator().manual_seed(0)
    U0 = torch.linalg.qr(torch.randn(I, 16, generator=gen, dtype=torch.float64)).Q     # true 16-dim span
    dG = (torch.randn(200, 16, generator=gen, dtype=torch.float64) @ U0.T).float()      # calibration differences
    bases = G.fit_basis(dG, W, ranks=(8, 16, 32))
    assert bases[16].r_eff == 16 and bases[32].r_eff == 16 and bases[8].r_eff == 8, "rank is clipped to the data"
    assert len(set(bases[16].S.tolist())) == 16
    g0 = torch.randn(5, I, generator=gen)
    dg = (torch.randn(5, 16, generator=gen, dtype=torch.float64) @ U0.T).float()
    g1 = g0 + dg
    y0, y1 = g0 @ W.T, g1 @ W.T
    b = bases[16]
    yhat = G.recon(y0, g1[:, b.S], g0[:, b.S], b.B)
    rel = ((yhat - y1).norm() / (y1 - y0).norm()).item()
    b8 = bases[8]
    rel8 = ((G.recon(y0, g1[:, b8.S], g0[:, b8.S], b8.B) - y1).norm() / (y1 - y0).norm()).item()
    orc = (G.oracle_residual(y1 - y0, b.Q).norm() / (y1 - y0).norm()).item()
    print(f"\n[P7] change in a 16-dim span: relative error of the sampled reconstruction rank 16 = {rel:.2e}, "
          f"rank 8 = {rel8:.2f}; oracle rank 16 = {orc:.2e}; cond(U[S]) = {b.cond:.1f}")
    assert rel < 1e-3 and orc < 1e-3 and rel8 > 0.05
    out = g0 + torch.randn(5, I, generator=gen)                 # a change OUTSIDE the span is not recovered
    relo = ((G.recon(y0, out[:, b.S], g0[:, b.S], b.B) - out @ W.T).norm() / (out @ W.T - y0).norm()).item()
    assert relo > 0.5


def test_p8_closed_loop_and_error_ordering(mw, prompts):
    prefix, ha, hb, chunks, suffix = prompts
    flat = chunks[0] + chunks[1]
    old, new = prefix + ha + flat, prefix + hb + flat
    first = len(prefix)
    rows = torch.arange(first, len(new))
    # calibration differences from this very pair (plumbing test, not a held-out measurement)
    dG = G.collect_dg(mw, old, new, rows)
    assert len(dG) == mw.n_layers and dG[0].shape == (len(rows), mw.model.config.intermediate_size)
    bases = G.fit_all(mw, dG, ranks=(16,))
    ref = G.mlp_reference(mw, old, rows, bases)
    assert ref.y0.shape == (mw.n_layers, len(rows), mw.model.config.hidden_size)

    # (a) unchanged prompt: frozen and reconstructed closed loops ARE the true computation
    full_same, _ = _full_logits(mw, old, suffix)
    for mode in ("frozen", 16):
        ctx = G.prepare_mlp_arm(mw, old, first, ref, bases, mode)
        lg = answer(mw, ctx.cache, len(old), suffix, [], max_new=1, return_logits=True)["first_logits"]
        d = (lg - full_same).abs().max().item()
        print(f"\n[P8] unchanged prompt, closed loop {mode}: max|dlogit| vs full = {d:.2e}")
        assert d < 5e-4
    # (b) open loop on the edited prompt: oracle <= frozen, oracle <= sampled; changed rows keep the true MLP
    ol = G.mlp_open_loop(mw, new, rows, ref, bases)
    for li in range(mw.n_layers):
        e = ol[li]
        assert e["oracle"][16] <= e["frozen"] * (1 + 1e-6) + 1e-12
        assert e["oracle"][16] <= e["recon"][16] * (1 + 1e-6) + 1e-12
    up = range(2 * mw.n_layers // 3, mw.n_layers)
    agg = lambda f: sum(f(ol[li]) for li in up)
    print(f"[P8] edited header, upper layers: recon16/frozen = {agg(lambda e: e['recon'][16]) / agg(lambda e: e['frozen']):.3f}, "
          f"oracle16/frozen = {agg(lambda e: e['oracle'][16]) / agg(lambda e: e['frozen']):.3f}, "
          f"frozen/||y||^2 = {agg(lambda e: e['frozen']) / agg(lambda e: e['norm']):.2e}")
    use = torch.ones(len(rows), dtype=torch.bool)
    use[: len(hb)] = False                                      # header rows are computed, not reconstructed
    ctx = G.prepare_mlp_arm(mw, new, first, ref, bases, 16, use=use)
    full_new, full_cache = _full_logits(mw, new, suffix)
    hd = max((ctx.cache.k[l][:, :, first:first + len(hb)] - full_cache.k[l][:, :, first:first + len(hb)]).abs().max().item()
             for l in range(mw.n_layers))
    assert hd < 1e-4, "rows with use=False go through the real MLP (the header only reads the exact prefix)"
    assert ctx.n_recomputed == len(rows)


def test_p9_flop_share():
    # Qwen2.5-3B: D 2048, I 11008, 16 heads x 128, 2 KV heads; context of 1500 tokens
    f = G.flop_share(D=2048, I=11008, d_kv=256, T=1500, r=128)
    mlp = 3 * 2048 * 11008
    proj = 2 * 2048 * 2048 + 2 * 2048 * 256
    attn = 2 * 1500 * 2048
    assert f["mlp_share"] == pytest.approx(mlp / (mlp + proj + attn))
    assert f["thin_over_dense"] == pytest.approx((2 * 128 * 2048 + 128 * 2048) / mlp)
    assert f["saved_per_replaced_row"] == pytest.approx(f["mlp_share"] * (1 - f["thin_over_dense"]))
    assert 0.75 < f["mlp_share"] < 0.9 and f["thin_over_dense"] == pytest.approx(128 / 11008)
