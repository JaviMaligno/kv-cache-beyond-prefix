"""Fixes to Experiment J after the independent review of its 3B run (no model). Written
before the fixes.

* X1: the order generator must not assume that a setting has no reuse: ``run_arms`` runs
  every policy over the trace it is given, so on a trace whose requests share blocks,
  popularity and best path are their own orders (not copies of the hash order) and the
  hit rates are what the replay gives, not a hard-coded zero.
* X2: the analyzer reads the hit rates shipped with the orders, which are aggregates over
  ALL evaluated requests: on a run that covers only part of them it must say so.
* X3: counts of individual answers corrected / broken by an arm, next to the mean.
"""

import hashlib

import numpy as np

from kvreuse import analyze_j as AJ
from kvreuse import order_sim as S


def test_x1_run_arms_computes_every_policy_on_the_given_trace():
    tok = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]
    hk = [hashlib.sha1(f"p{i}".encode()).hexdigest() for i in range(len(tok))]
    rng = np.random.default_rng(3)
    # mostly disjoint sets with a few shared blocks, as retrieval over a pool with popular items
    reqs = [[0, 1] + rng.choice(np.arange(2, 12), size=3, replace=False).tolist() for _ in range(80)]
    for r in reqs:
        rng.shuffle(r)
    orders, hits = S.run_arms(reqs, tok, hk, top="first", ttl=200)
    assert list(orders) == list(S.ARMS) == ["app", "hash", "pop", "best", "pin", "rand1", "rand2"]
    assert orders["app"] == reqs and all(sorted(o) == sorted(r) for a in orders for o, r in zip(orders[a], reqs))
    assert orders["pop"] != orders["hash"] and orders["best"] != orders["hash"], "not aliases of the hash order"
    for arm in S.ARMS:
        assert np.array_equal(S.replay(orders[arm], tok, ttl=200), hits[arm]), arm
    rate = {a: S.hit_rate(hits[a], reqs, tok) for a in S.ARMS}
    assert rate["hash"] > 0 and rate["best"] >= rate["pop"] > rate["app"], rate
    assert all(o[-1] == r[0] for o, r in zip(orders["pin"], reqs))


def test_x2_partial_runs_are_flagged():
    full = AJ.hit_scope("fewshot8", 1500)
    assert full == {"n_shipped": 1500, "n_run": 1500, "partial": False}
    part = AJ.hit_scope("mhr", 300)
    assert part["partial"] and part["n_shipped"] == 850 and part["n_run"] == 300
    assert AJ.hit_scope("longbench", 10) is None, "no simulated hit rate there"


def _item(app_ok, arm_ok, label_app="a", label_arm="a"):
    arm = lambda ok, lab: {"correct": ok, "label": lab, "kl_app": 0.1, "same_order_as": None, "pos_top": 7, "pred": lab}
    order = list(range(8))
    return {"part": "fewshot8", "n_blocks": 8, "block_tokens": 120,
            "orders": {a: order for a in ("app", "hash", "pop", "best", "pin", "rand1", "rand2")},
            "arms": {"app": arm(app_ok, label_app), **{a: arm(arm_ok, label_arm)
                                                       for a in ("hash", "pop", "best", "pin", "rand1", "rand2")}}}


def test_x3_corrected_and_broken_counts():
    items = ([_item(False, True, "a", "b")] * 3 + [_item(True, False, "a", "b")] * 2 + [_item(True, True)] * 4
             + [_item(False, False, "a", "c")])
    hit = {a: {"eval": 0.2, "trace": 0.2} for a in ("app", "hash", "pop", "best", "pin", "rand1", "rand2")}
    out = AJ._setting(items, "fewshot8", hit)
    e = out["arms"]["best"]
    assert e["corrected"] == 3 and e["broken"] == 2 and e["changed"] == 6, "changed = the answer differs, whatever its score"
    assert out["hit_scope"]["partial"] and out["hit_scope"]["n_run"] == 10
    assert abs(e["vs_app"]["mean"] - 0.1) < 1e-9
