"""Tests for Experiment J's CPU side (no model): the prefix-trie simulation that produces
the cache-chosen orders (``kvreuse.order_sim``), written before the module existed.

* S1: the trie: longest cached prefix in tokens; entries expire ``ttl`` requests after
  their last use.
* S2: every policy returns a permutation of the request; ``relevance`` is the
  application's order; ``hash`` depends only on the SET; ``pop_pin`` is the popularity
  order with the most relevant block moved next to the question (last).
* S3: ``trie_best`` follows the longest cached path made of the request's blocks, where
  the greedy walk (most-hit child first) can take a dead end.
* S4: hit tokens never exceed the pairwise upper bound; deterministic; the two random
  arms differ.
* S5: a set that repeats in a different arrival order: a set-only order hits fully the
  second time, the arrival order does not.
"""

import hashlib

import numpy as np
import pytest

from kvreuse import order_sim as S

TOK = [10, 20, 30, 40, 50, 60, 70, 80]
HK = [hashlib.sha1(f"block-{i}".encode()).hexdigest() for i in range(len(TOK))]


def test_s1_trie_prefix_and_ttl():
    t = S.Trie(TOK, ttl=3)
    assert t.match([0, 1, 2], 1) == 0
    t.insert([0, 1, 2], 1)
    assert t.match([0, 1, 3], 2) == TOK[0] + TOK[1] and t.match([1, 0, 2], 2) == 0
    assert t.match([0, 1, 2], 4) == 60, "still alive 3 requests after its last use"
    assert t.match([0, 1, 2], 5) == 0, "expired"
    u = S.Trie(TOK)                       # unbounded
    u.insert([0, 1, 2], 1)
    assert u.match([0, 1, 2, 3], 10 ** 6) == 60


def test_s2_policies_are_permutations_with_their_properties():
    rng = np.random.default_rng(0)
    reqs = [rng.choice(8, size=4, replace=False).tolist() for _ in range(60)]
    got = {}
    for p in S.POLICIES:
        orders = []
        hits = S.run_policy(p, reqs, TOK, HK, ttl=20, orders_out=orders, top="last")
        assert len(orders) == len(reqs) == len(hits)
        assert all(sorted(o) == sorted(r) for o, r in zip(orders, reqs)), p
        got[p] = orders
    assert got["relevance"] == reqs
    assert all(o == sorted(r, key=lambda b: HK[b]) for o, r in zip(got["hash"], reqs))
    for o, r, pf in zip(got["pop_pin"], reqs, got["pop_frozen"]):
        assert o[-1] == r[-1], "the most relevant block (last in the application's order) stays next to the question"
        assert o[:-1] == [b for b in pf if b != r[-1]], "the rest in frozen-popularity order"
    first = []
    S.run_policy("pop_pin", reqs, TOK, HK, ttl=20, orders_out=first, top="first")
    assert all(o[-1] == r[0] for o, r in zip(first, reqs)), "RAG: the top-ranked block is first in the application's order"
    assert set(S.POLICIES) >= {"relevance", "hash", "pop_frozen", "pop_pin", "trie_best", "trie_greedy", "random"}


def test_s3_best_path_against_greedy():
    # cache: [3] used three times (many hits, no continuation), then [0, 1, 2] once
    warm = [[3], [3], [3], [0, 1, 2]]
    req = [3, 0, 1, 2]
    for policy, n_first, want_hit in (("trie_best", 3, 60), ("trie_greedy", 1, 40)):
        orders = []
        hits = S.run_policy(policy, warm + [req], TOK, HK, orders_out=orders, top="last")
        # the policy also chose how the warm-up requests were served: the path it follows is that one
        assert orders[-1][:n_first] == (orders[3] if n_first == 3 else [3]), policy
        assert hits[-1] == want_hit, policy
    assert sorted(orders[-1]) == [0, 1, 2, 3]


def test_s4_bound_determinism_and_random_arms():
    rng = np.random.default_rng(1)
    reqs = [rng.choice(8, size=5, replace=False).tolist() for _ in range(200)]
    ub = S.pairwise_bound(reqs, TOK, ttl=50)
    for p in S.POLICIES:
        h = S.run_policy(p, reqs, TOK, HK, ttl=50, top="last")
        assert np.all(h <= ub + 1e-9), p
        assert np.array_equal(h, S.run_policy(p, reqs, TOK, HK, ttl=50, top="last"))
    a, b = [], []
    S.run_policy("random", reqs, TOK, HK, seed=1, orders_out=a)
    S.run_policy("random", reqs, TOK, HK, seed=2, orders_out=b)
    assert a != b and all(sorted(x) == sorted(y) for x, y in zip(a, b))
    tot = sum(sum(TOK[b] for b in r) for r in reqs)
    best, rel = (S.run_policy(p, reqs, TOK, HK, ttl=50, top="last").sum() / tot for p in ("trie_best", "relevance"))
    assert best > rel, "on overlapping random sets a cache-chosen order hits more than the arrival order"


def test_s5_a_repeated_set_in_another_arrival_order():
    reqs = [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]]
    full = sum(TOK[:4])
    assert S.run_policy("hash", reqs, TOK, HK).tolist() == [0, full, full]
    assert S.run_policy("relevance", reqs, TOK, HK).tolist() == [0, 0, 0]
    assert S.run_policy("trie_best", reqs, TOK, HK).tolist() == [0, full, full]
    assert S.hit_rate(S.run_policy("hash", reqs, TOK, HK), reqs, TOK) == pytest.approx(2 / 3)
    assert S.hit_rate(S.run_policy("hash", reqs, TOK, HK), reqs, TOK, only=[2]) == pytest.approx(1.0)
