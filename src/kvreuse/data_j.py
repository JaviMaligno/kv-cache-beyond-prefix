"""Items for Experiment J (see ``analyze_j``): the same blocks in the order each policy
would send them. The orders and their simulated hit rates are precomputed on CPU
(``scripts/make_j_orders.py``) and shipped in ``j_orders_data.py``, because the few-shot
selector needs an embedding model; the texts are rebuilt here, deterministically, from
the datasets (TREC, MultiHopRAG, HotpotQA distractor, LongBench), and checked against
the fingerprints stored with the orders.

The shipped file is the one the 3B run of 2026-12-03 used and is not regenerated. Its
HotpotQA part stores a hit rate of 0 for every arm and ``pop`` / ``best`` as copies of
``hash`` (the generator then assumed no reuse there; a replay gives 0.07-0.12 %); the
generator has since been corrected, see ``scripts/make_j_orders.py``.

An item: {setting, key, prefix, blocks (token lists in the APPLICATION's order), suffix,
orders {arm: permutation of range(len(blocks))}, top (index, in the application's order,
of the most relevant block, or None), support (indices of supporting blocks, or None),
meta}. Arms with the same permutation are computed once by the runner.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import zlib

from .data import _hub, _trec, load_longbench
from .data_new import load_graph
from .prompts import QA_HEAD, QA_TAIL, TREC_DEMO, TREC_HEAD, TREC_LABELS, TREC_TAIL, enc, template_halves

J_ARMS = ["app", "hash", "pop", "best", "pin", "rand1", "rand2"]
J_SETTINGS = ["fewshot8", "fewshot16", "mhr", "hotpot", "longbench"]
J_PRIMARY = {"fewshot8": "best", "fewshot16": "best", "mhr": "best", "hotpot": "hash", "longbench": "hash"}
MHR_REPO = "yixuantt/MultiHopRAG"
N_REQ = 3000
sha = lambda text: hashlib.sha1(text.encode()).hexdigest()
_cache = {}


def orders() -> dict:
    """The shipped document: {setting: {...}} (decoded once)."""
    if "doc" not in _cache:
        from .j_orders_data import BLOB

        _cache["doc"] = json.loads(zlib.decompress(base64.b64decode(BLOB)))
    return _cache["doc"]


def unperm(p) -> list:
    return [int(c, 16) for c in p] if isinstance(p, str) else list(p)


def prefetch_j():
    """Download what J needs beyond the other experiments' data (main process, before the
    workers go offline)."""
    _hub(MHR_REPO, "corpus.json")
    _hub(MHR_REPO, "MultiHopRAG.json")


def trec_pool(train, n_pool, demo_seed=1234):
    """Class-balanced round-robin pool: exactly ``data_new.load_dyn``'s sampling."""
    labels = list(TREC_LABELS)
    rng = random.Random(demo_seed)
    by = {c: [r for r in train if r["label_coarse_original"] == c] for c in labels}
    for c in labels:
        rng.shuffle(by[c])
    demos, ptr = [], {c: 0 for c in labels}
    while len(demos) < n_pool:
        for c in labels:
            if len(demos) < n_pool:
                demos.append(by[c][ptr[c]])
                ptr[c] += 1
    return demos


def fewshot_stream(n_pool):
    """(demo texts of the pool, trace of query records): B2's 300 test questions, the other
    test questions, then train questions outside the pool (shuffled)."""
    train, test = _trec("train"), _trec("test")
    demos = trec_pool(train, n_pool)
    first = random.Random(4321).sample(test, 300)
    ids = {id(x) for x in first}
    pool_set = {d["text"].strip() for d in demos}
    extra = [x for x in train if x["text"].strip() not in pool_set]
    random.Random(99).shuffle(extra)
    blocks = [TREC_DEMO.format(q=d["text"].strip(), a=TREC_LABELS[d["label_coarse_original"]]) for d in demos]
    return blocks, (first + [x for x in test if id(x) not in ids] + extra)[:N_REQ]


def mhr_corpus():
    """(passage texts, article title per passage, shuffled questions): 609 news articles
    cut into passages of 150 words; the questions in the trace's order."""
    corpus = json.load(open(_hub(MHR_REPO, "corpus.json")))
    mq = json.load(open(_hub(MHR_REPO, "MultiHopRAG.json")))
    docs, titles = [], []
    for a in corpus:
        w = a["body"].split()
        for s in range(0, len(w), 150):
            docs.append(f"{a['title']}\n{' '.join(w[s:s + 150])}\n\n")
            titles.append(a["title"])
    random.Random(7).shuffle(mq)
    return docs, titles, mq[:N_REQ]


def _item(setting, key, prefix, blocks, suffix, rec, top, support, meta):
    n = len(blocks)
    od = {"app": list(range(n))}
    for arm, p in rec["perm"].items():
        od[arm] = unperm(p)
        assert sorted(od[arm]) == list(range(n)), (setting, key, arm)
    return {"setting": setting, "key": f"{setting}/{key}", "prefix": prefix, "blocks": blocks, "suffix": suffix,
            "orders": od, "top": top, "support": support, "meta": meta}


def load_j(tok, setting: str, n=None, max_ctx: int = 6000) -> list:
    """The first ``n`` evaluated items of one setting (all of them if None; LongBench: per
    dataset). ``max_ctx`` only matters for LongBench (the orders were made at 6000)."""
    d = orders()[setting]
    head, tail = template_halves(tok)
    out = []
    if d["kind"] == "fewshot":
        blocks, stream = fewshot_stream(d["n_pool"])
        assert sha("".join(blocks)) == d["pool_sha"], "the TREC demo pool differs from the one the orders were made for"
        btok = [enc(tok, b) for b in blocks]
        prefix = enc(tok, head + TREC_HEAD)
        qs = stream[d["eval"][0]: d["eval"][1]]
        assert sha("".join(x["text"] for x in qs)) == d["q_sha"]
        for i, rec in enumerate(d["items"][:n]):
            q = qs[i]["text"].strip()
            out.append(_item(setting, str(d["eval"][0] + i), prefix, [btok[b] for b in rec["blocks"]],
                             enc(tok, TREC_TAIL.format(q=q) + tail), rec, len(rec["blocks"]) - 1, None,
                             {"question": q, "label": TREC_LABELS[qs[i]["label_coarse_original"]], "demos": rec["blocks"],
                              "k": d["k"], "n_pool": d["n_pool"]}))
    elif d["kind"] == "mhr":
        docs, titles, mq = mhr_corpus()
        assert len(docs) == d["n_passages"]
        prefix = enc(tok, head + QA_HEAD)
        qs = mq[d["eval"][0]: d["eval"][1]]
        assert sha("".join(x["query"] for x in qs)) == d["q_sha"]
        memo = {}
        for i, rec in enumerate(d["items"][:n]):
            for g in rec["blocks"]:
                if g not in memo:
                    assert sha(docs[g])[:6] == d["sha"][str(g)], "MultiHopRAG passages differ from the ones the orders were made for"
                    memo[g] = enc(tok, docs[g])
            sup = [j for j, g in enumerate(rec["blocks"]) if g in set(d["support"][i])]
            out.append(_item(setting, str(d["eval"][0] + i), prefix, [memo[g] for g in rec["blocks"]],
                             enc(tok, QA_TAIL.format(q=qs[i]["query"]) + tail), rec, 0, sup,
                             {"question": qs[i]["query"], "answers": [str(qs[i]["answer"])],
                              "type": qs[i].get("question_type"), "passages": rec["blocks"]}))
    elif d["kind"] == "hotpot":
        recs = d["items"][:n]
        for p, rec in zip(load_graph(tok, n=len(recs)), recs):
            assert p.meta["id"] == rec["id"]
            app = rec["blocks"]                                   # dataset index of each block, in BM25 rank order
            sup = [j for j, c in enumerate(app) if c in p.meta["gold"]]
            out.append(_item(setting, rec["id"], p.prefix, [p.chunks[c] for c in app], p.suffix, rec, 0, sup,
                             {**p.meta, "bm25_rank": app}))
    else:
        by = {(r["dataset"], r["id"]): r for r in d["items"]}
        n_per = len(by) // 2 if n is None else n
        for ds in ("hotpotqa", "2wikimqa"):
            for p in load_longbench(tok, datasets=(ds,), n_per=n_per, max_ctx_tokens=max_ctx):
                rec = by[(ds, p.meta["id"])]
                assert len(rec["blocks"]) == len(p.chunks)
                out.append(_item(setting, f"{ds}/{p.meta['id']}", p.prefix, list(p.chunks), p.suffix, rec, None, None,
                                 dict(p.meta)))
    return out
