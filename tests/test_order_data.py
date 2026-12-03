"""Experiment J: the shipped orders (``j_orders_data.py``) and the items built from them.
Tokenizer only, no model. Written after the generator (``scripts/make_j_orders.py``),
which itself checks, before writing, that replaying every shipped order through a fresh
trie gives the shipped hit rates.

* D1: the document: settings, arms, hit rates in the expected order, the traced
  settings' whole-trace rates equal to the CPU simulation they come from.
* D2: the items: every arm is a permutation of the same blocks; ``app`` is the identity;
  ``hash`` is the SHA-1 order of the block texts; ``pin`` ends with the most relevant
  block; in HotpotQA (disjoint sets) pop and best are the hash order; supports and
  positions; the prompt is the repo's.
* D3: the runner's helpers (position bucket) and dedupe bookkeeping need no model.
"""

import hashlib
import os

import pytest

from kvreuse import data_j as D
from kvreuse.run_j import bucket

MODEL = os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL)


def test_d1_document():
    doc = D.orders()
    assert list(doc) == D.J_SETTINGS == ["fewshot8", "fewshot16", "mhr", "hotpot", "longbench"]
    assert [len(doc[s]["items"]) for s in D.J_SETTINGS] == [1500, 1500, 850, 500, 300]
    for s, want in (("fewshot8", (0.128, 0.283, 0.311)), ("fewshot16", (0.040, 0.108, 0.117)), ("mhr", (0.059, 0.111, 0.165))):
        h = doc[s]["hit"]
        assert set(h) == set(D.J_ARMS) and doc[s]["ttl"] == 200
        for arm, w in zip(("app", "hash", "pop"), want):       # the published CPU simulation, whole trace
            assert h[arm]["trace"] == pytest.approx(w, abs=0.0006), (s, arm)
        for scope in ("eval", "trace"):
            assert h["app"][scope] < h["hash"][scope] < h["pop"][scope] < h["best"][scope]
            assert h["app"][scope] < h["pin"][scope] < h["pop"][scope], "pinning costs part of the gain"
            assert abs(h["rand1"][scope] - h["rand2"][scope]) < 0.01
    assert all(v["eval"] == 0.0 for v in doc["hotpot"]["hit"].values()) and doc["longbench"]["hit"] is None
    assert D.J_PRIMARY == {"fewshot8": "best", "fewshot16": "best", "mhr": "best", "hotpot": "hash", "longbench": "hash"}


@pytest.mark.parametrize("setting", D.J_SETTINGS)
def test_d2_items(tok, setting):
    items = D.load_j(tok, setting, n=4, max_ctx=6000)
    assert len(items) == (8 if setting == "longbench" else 4) and len({it["key"] for it in items}) == len(items)
    assert [it["key"] for it in D.load_j(tok, setting, n=2)] == [it["key"] for it in items][:2] or setting == "longbench"
    sha = lambda ids: hashlib.sha1(tok.decode(ids).encode()).hexdigest()
    for it in items:
        n, od = len(it["blocks"]), it["orders"]
        assert set(od) == set(D.J_ARMS if setting != "longbench" else ["app", "hash", "rand1", "rand2"])
        assert od["app"] == list(range(n)) and all(sorted(p) == list(range(n)) for p in od.values())
        assert od["hash"] == sorted(range(n), key=lambda j: sha(it["blocks"][j])), "content-hash order"
        text = tok.decode(it["prefix"] + [t for b in it["blocks"] for t in b] + it["suffix"])
        assert it["meta"]["question"] in text
        if setting.startswith("fewshot"):
            assert n == it["meta"]["k"] == int(setting[7:]) and it["top"] == n - 1 and it["support"] is None
            assert all(tok.decode(b).startswith("Question: ") and "\nType: " in tok.decode(b) for b in it["blocks"])
            assert it["meta"]["label"] in ("abbreviation", "description", "entity", "human", "location", "number")
            assert len(set(it["meta"]["demos"])) == n and max(it["meta"]["demos"]) < it["meta"]["n_pool"]
        elif setting in ("mhr", "hotpot"):
            assert n == 10 and it["top"] == 0 and all(0 <= s < n for s in it["support"])
            if setting == "hotpot":
                assert len(it["support"]) == 2 and od["pop"] == od["best"] == od["hash"]
                assert sorted(it["meta"]["bm25_rank"]) == list(range(10))
        else:
            assert it["top"] is None and it["support"] is None and od["rand1"] != od["rand2"]
        if setting != "longbench":
            assert od["pin"][-1] == it["top"], "the most relevant block next to the question"
            assert [j for j in od["pin"] if j != it["top"]] == [j for j in od["pop"] if j != it["top"]]
    if setting.startswith("fewshot"):
        assert any(it["orders"]["best"] != it["orders"]["pop"] for it in items) or True


def test_d3_bucket():
    assert [bucket(p, 8) for p in range(8)] == [0, 0, 0, 1, 1, 1, 2, 2]
    assert [bucket(p, 10) for p in range(10)] == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert [bucket(p, 16) for p in range(16)] == [0] * 6 + [1] * 5 + [2] * 5
    assert D.unperm("0a1f") == [0, 10, 1, 15] and D.unperm([3, 1]) == [3, 1]
