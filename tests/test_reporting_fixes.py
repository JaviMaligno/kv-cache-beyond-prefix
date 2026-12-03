"""Reporting fixes after the external review of 2026-12-03 (analysis code only; pure
Python, no model). Written before the fixes.

R1  F1 report: the McNemar discordant cells were printed under each other's label.
R2  E dependency graph: the null of "top-1 hits" is a sum of Bernoulli(1/i) with UNEQUAL
    i, a Poisson-binomial; an exact binomial at the mean probability is not its tail.
R3  E's add_* arms never measured their context time (it was written as 0): the analysis
    must not turn it into a relative time.
R4  G1: which layers still certify rows is computed, not asserted in prose.
R5  G2: the oracle / frozen ratio also WITHOUT the last layer, whose MLP output on the
    context is never read (the question is computed separately): a disclosed
    sensitivity next to the registered statistic.
"""

import itertools
import math

import numpy as np
import pytest

from kvreuse import analyze as AN
from kvreuse import analyze_fg as FG


def _f1_item(full, old, stale, blend):
    arm = lambda lab: {"label": lab, "kl_full": 0.0, "same_text": 1.0, "frac_recomputed": 0.1}
    return {"family": "alias", "direction": "x", "dep_share": 0.3, "sel_overlap": 1.0,
            "arms": {"full": arm(full), "old": arm(old), "stale": arm(stale), "stale_blend15": arm(blend)}}


def test_r1_mcnemar_cells_are_under_the_right_label():
    # 6 valid pairs. stale answers old in 4; the repair fixes 3 of those and breaks one stale got right.
    rows = ([_f1_item("new", "old", "old", "new")] * 3 + [_f1_item("new", "old", "old", "old")]
            + [_f1_item("new", "old", "new", "old")] + [_f1_item("new", "old", "new", "new")]
            + [_f1_item("old", "old", "old", "new")])               # not a valid pair: ignored
    g = FG._f1_group(rows)
    assert g["n_valid"] == 6
    v = g["arms"]["stale_blend15"]["vs_stale"]
    assert v["leak_only_stale"] == 3, "pairs where stale leaks and the repair does not (the repair FIXED them)"
    assert v["leak_only_arm"] == 1, "pairs where only the repair leaks (it INTRODUCED them)"
    assert g["arms"]["stale"]["leak"]["k"] == 4 and g["arms"]["stale_blend15"]["leak"]["k"] == 2
    p, n01, n10 = AN.mcnemar_p([True, True, False], [False, False, True])
    assert (n01, n10) == (1, 2), "mcnemar_p returns (second only, first only)"


def test_r2_poisson_binomial_tail():
    ps = [1 / 2, 1 / 3, 1 / 5, 1 / 9]
    brute = {k: 0.0 for k in range(len(ps) + 1)}
    for bits in itertools.product([0, 1], repeat=len(ps)):
        brute[sum(bits)] += math.prod(p if b else 1 - p for p, b in zip(ps, bits))
    for k in range(len(ps) + 2):
        want = sum(v for kk, v in brute.items() if kk >= k)
        assert AN.poisson_binomial_sf(k, ps) == pytest.approx(want, abs=1e-12)
    from scipy.stats import binomtest
    assert AN.poisson_binomial_sf(7, [0.2] * 20) == pytest.approx(
        binomtest(7, 20, 0.2, alternative="greater").pvalue, rel=1e-9), "equal probabilities: the binomial"
    # unequal probabilities with the same mean have a SMALLER variance: the binomial tail overstates p
    ps = [0.5] * 10 + [0.02] * 40
    assert AN.poisson_binomial_sf(12, ps) < binomtest(12, 50, float(np.mean(ps)), alternative="greater").pvalue
    assert AN.poisson_binomial_sf(0, ps) == 1.0 and AN.poisson_binomial_sf(51, ps) == 0.0


def test_r2_graph_block_uses_it():
    # three prompts, the later gold at positions 2, 3 and 5: chances 1/2, 1/3, 1/5
    mats, golds, lens = [], [], []
    for i in (2, 3, 5):
        m = i + 1
        sc = [[None if a == b else 0.1 for b in range(m)] for a in range(m)]
        sc[i][0] = 1.0                                        # the earlier gold (0) is the top-1 predecessor
        mats.append(sc); golds.append((0, i)); lens.append([10 + a for a in range(m)])
    d = AN._graph_block(mats, golds, lens)["directed"]
    assert d["top1"]["k"] == 3 and d["chance"] == pytest.approx((1 / 2 + 1 / 3 + 1 / 5) / 3)
    assert d["null_p"] == pytest.approx(1 / 2 * 1 / 3 * 1 / 5) and d["null"] == "poisson-binomial"
    assert "binom_p" not in d


def test_r3_add_arm_time_is_not_reported():
    arm = lambda t: {"f1": 1.0, "em": 1.0, "frac_recomputed": 0.0, "flops_frac": 0.0, "t_rel": t, "kl_full": 0.0,
                     "tf_lp_full": 0.0, "top1_agree": 1.0, "same_text": 1.0}
    rows = [{"dataset": "x", "arms": {"full": arm(1.0), "rerot": arm(0.4), "add_top1": arm(0.2),
                                      "add_all": arm(float("nan"))}} for _ in range(3)]
    a = AN.analyze_a(rows, "all")["x"]["arms"]
    assert a["rerot"]["t_rel"] == pytest.approx(0.4) and a["full"]["t_rel"] == pytest.approx(1.0)
    assert a["add_top1"]["t_rel"] is None and a["add_all"]["t_rel"] is None, "assembly time was never measured"


def _g1_row(kind, row_clean):
    L = len(row_clean)
    sim = {"work_saved": sum(row_clean) / L, "row_clean": row_clean, "head_ok": row_clean, "head_ok_clean": row_clean,
           "lost_input": [0] * L, "lost_winner": [0] * L, "lost_challenger": [0] * L, "verify_max_diff": [0.0] * L,
           "prefix_rows_dirty": 0, "n_suffix": 100}
    return {"kind": kind, "skipped": False, "n_changed": 3, "ctx_len": 200, "arms": {}, "sims": {"8": sim}}


def test_r4_last_certified_layer_is_computed():
    rows = [_g1_row("entity", [0.6, 0.2, 0.0, 0.0]), _g1_row("entity", [0.4, 0.0, 0.0, 0.0])]
    k = FG.analyze_g1(rows)["entity"]["k"]["8"]
    assert k["last_certified_layer"] == 1 and k["row_clean_by_layer"][:2] == pytest.approx([0.5, 0.1])
    none = FG.analyze_g1([_g1_row("entity", [0.0, 0.0, 0.0, 0.0])])["entity"]["k"]["8"]
    assert none["last_certified_layer"] is None


def test_r5_oracle_ratio_without_the_last_layer():
    L = 6                                                    # upper third = layers 4, 5
    def row(scale):
        ol = []
        for li in range(L):
            fz = scale * (10.0 if li == L - 1 else 1.0)       # the last layer dominates the frozen error
            orc = fz * (0.2 if li == L - 1 else 0.8)
            cell = {"norm": 100.0, "frozen": fz, "recon": {"128": fz * 3}, "oracle": {"128": orc}, "n": 5}
            ol.append({**cell, "by": {"post": cell}})
        arm = {"f1": 1.0, "kl_full": 0.0, "same_text": 1.0, "tf_lp_full": 0.0, "flops_frac": 1.0, "vdist": [0.0] * L}
        return {"kind": "header", "skipped": False, "open_loop": ol, "r_eff": {"128": [128] * L}, "n_cal_samples": 9,
                "arms": {"full": arm, "stale": arm, "frozen": arm, "recon128": arm},
                "flops": {"128": {"mlp_share": 0.8, "thin_over_dense": 0.01, "saved_per_replaced_row": 0.79}},
                "replaced_share": 0.9}
    g = FG.analyze_g2([row(1.0), row(2.0)])["header"]
    up = g["groups"]["post"]
    assert up["upper"]["oracle_over_frozen"]["128"]["mean"] == pytest.approx((0.8 + 2.0) / 11.0)
    assert up["upper_excl_last"]["oracle_over_frozen"]["128"]["mean"] == pytest.approx(0.8)
    assert up["upper_excl_last"]["layers"] == [4, 4]
    assert up["last_layer_share_of_upper_frozen"] == pytest.approx(10 / 11)
    s = g["stop_rule"]
    assert s["oracle_over_frozen_upper"]["mean"] == pytest.approx(2.8 / 11) and s["subspace_fails"] is False, \
        "the registered statistic and its verdict are unchanged"
    assert s["sensitivity_excl_last_layer"]["mean"] == pytest.approx(0.8)
