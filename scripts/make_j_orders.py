"""Experiment J: compute, on CPU, the block orders every policy would send and the hit
rate each buys, and write them into the package as ``src/kvreuse/j_orders_data.py``.

    uv run --with scikit-learn python scripts/make_j_orders.py --dense-dir <dir with dense-sim-N64.npy, dense-sim-N256.npy>

One-off, not needed at run time. It needs (a) scikit-learn for the BM25 term counts and
(b) the cosine similarities of Qwen3-Embedding-0.6B question embeddings between the TREC
trace questions and the demo pool (queries x pool, float32; last-token pooling, no
instruction), which take about 12 CPU-minutes to compute and are NOT in the repo: the
dense selector is why the few-shot orders are shipped instead of recomputed on Kaggle.
The trace construction (pool, query stream, BM25, passage splitting) follows the CPU
simulation the orders come from; the trie and the policies are ``kvreuse.order_sim``.

What is shipped per setting: for the traced settings (few-shot, MultiHopRAG) only the
EVALUATED requests (the last ones of the trace: a warm cache): their blocks in the
application's order, one permutation of them per arm, the question, and the hit rate of
every arm on those requests and on the whole trace (checked here by replaying the orders
through a fresh trie before writing); for HotpotQA distractor and LongBench one
permutation per arm and item. Permutations of at most 16 blocks are hex strings.
"""

import argparse
import base64
import hashlib
import json
import random
import zlib
from pathlib import Path

import numpy as np

from kvreuse import order_sim as S
from kvreuse.data import load_longbench
from kvreuse.data_j import fewshot_stream, mhr_corpus
from kvreuse.data_new import load_graph

ROOT = Path(__file__).resolve().parents[1]
TTL = 200
ARMS = {"app": ("relevance", 0), "hash": ("hash", 0), "pop": ("pop_frozen", 0), "best": ("trie_best", 0),
        "pin": ("pop_pin", 0), "rand1": ("random", 1), "rand2": ("random", 2)}
FEWSHOT = {"fewshot8": (8, 64), "fewshot16": (16, 256)}
N_REQ = 3000
N_EVAL = {"fewshot8": 1500, "fewshot16": 1500, "mhr": 850, "hotpot": 500, "longbench": 150}
sha = lambda text: hashlib.sha1(text.encode()).hexdigest()


def policies(reqs, tok_len, hkey, top):
    orders, hits = {}, {}
    for arm, (pol, seed) in ARMS.items():
        o = []
        hits[arm] = S.run_policy(pol, reqs, tok_len, hkey, ttl=TTL, seed=seed, orders_out=o, top=top)
        orders[arm] = o
    return orders, hits


def perm(app, order):
    """``order`` as positions in ``app``: a hex string (at most 16 blocks) or a list."""
    pos = {b: i for i, b in enumerate(app)}
    idx = [pos[b] for b in order]
    return "".join(f"{i:x}" for i in idx) if len(app) <= 16 else idx


def items_of(reqs, orders, ev):
    return [{"blocks": reqs[i], "perm": {arm: perm(reqs[i], o[i]) for arm, o in orders.items() if arm != "app"}}
            for i in range(*ev)]


def rates(hits, reqs, tok_len, ev, orders):
    for arm, o in orders.items():       # the shipped orders really hit what is reported
        assert np.array_equal(S.replay(o, tok_len, ttl=TTL), hits[arm]), arm
    return _rates(hits, reqs, tok_len, ev)


def _rates(hits, reqs, tok_len, ev):
    return {arm: {"eval": S.hit_rate(h, reqs, tok_len, only=range(*ev)), "trace": S.hit_rate(h, reqs, tok_len)}
            for arm, h in hits.items()}


def bm25_scores(docs, queries, k1=1.2, b=0.75):
    """BM25 (binary query terms, English stop words) of every query against every doc."""
    from scipy import sparse
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(stop_words="english", lowercase=True, dtype=np.float32)
    tf = vec.fit_transform(docs).tocsr()
    dl = np.asarray(tf.sum(1)).ravel()
    df = np.asarray((tf > 0).sum(0)).ravel()
    idf = np.log(1 + (tf.shape[0] - df + 0.5) / (df + 0.5))
    tf = tf.tocoo()
    w = tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[tf.row] / max(dl.mean(), 1e-9))) * idf[tf.col]
    W = sparse.csr_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape).T.tocsr()
    Q = (vec.transform(queries) > 0).astype(np.float32).tocsr()
    return Q, W


def bm25_topk(docs, queries, k, bs=200):
    Q, W = bm25_scores(docs, queries)
    top = np.zeros((len(queries), k), dtype=np.int64)
    for s in range(0, len(queries), bs):
        sc = (Q[s:s + bs] @ W).toarray()
        part = np.argpartition(-sc, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sc, part, 1), axis=1, kind="stable")
        top[s:s + bs] = np.take_along_axis(part, order, 1)
    return top


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--dense-dir", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ntok = lambda texts: [len(x) for x in tok(list(texts), add_special_tokens=False)["input_ids"]]
    out, summary = {}, {}

    for name, (k, n_pool) in FEWSHOT.items():
        blocks, stream = fewshot_stream(n_pool)
        tl = ntok(blocks)
        D = np.load(Path(args.dense_dir) / f"dense-sim-N{n_pool}.npy")
        assert D.shape == (N_REQ, n_pool), D.shape
        # k most similar, most similar LAST; ties to the lower pool index
        reqs = [sorted(range(n_pool), key=lambda j: (-D[i, j], j))[:k][::-1] for i in range(N_REQ)]
        orders, hits = policies(reqs, tl, [sha(b) for b in blocks], top="last")
        ev = [N_REQ - N_EVAL[name], N_REQ]
        out[name] = {"kind": "fewshot", "k": k, "n_pool": n_pool, "ttl": TTL, "items": items_of(reqs, orders, ev),
                     "hit": rates(hits, reqs, tl, ev, orders), "eval": ev, "pool_sha": sha("".join(blocks)),
                     "q_sha": sha("".join(x["text"] for x in stream[ev[0]: ev[1]]))}
        summary[name] = out[name]["hit"]

    docs, titles, mq = mhr_corpus()
    top = bm25_topk(docs, [x["query"] for x in mq], 10)
    used = sorted(set(top.ravel().tolist()))
    remap = {g: i for i, g in enumerate(used)}
    tl = ntok([docs[g] for g in used])
    reqs = [[remap[g] for g in row] for row in top.tolist()]
    orders, hits = policies(reqs, tl, [sha(docs[g]) for g in used], top="first")
    ev = [len(mq) - N_EVAL["mhr"], len(mq)]
    ev_used = sorted({b for i in range(*ev) for b in reqs[i]})
    greqs = [[used[b] for b in r] for r in reqs]
    gorders = {arm: [[used[b] for b in r] for r in o] for arm, o in orders.items()}
    out["mhr"] = {"kind": "mhr", "k": 10, "ttl": TTL, "items": items_of(greqs, gorders, ev),
                  "hit": rates(hits, reqs, tl, ev, orders), "eval": ev, "n_passages": len(docs),
                  "sha": {str(used[b]): sha(docs[used[b]])[:6] for b in ev_used},
                  "q_sha": sha("".join(x["query"] for x in mq[ev[0]: ev[1]])),
                  "support": [[used[b] for b in reqs[i]
                               if titles[used[b]] in {e["title"] for e in mq[i].get("evidence_list", [])}]
                              for i in range(*ev)]}
    summary["mhr"] = out["mhr"]["hit"]

    items = load_graph(tok, n=N_EVAL["hotpot"])
    recs = []
    for p in items:
        texts = [tok.decode(c) for c in p.chunks]
        Q, W = bm25_scores(texts, [p.meta["question"]])
        sc = (Q @ W).toarray()[0]
        app = sorted(range(len(texts)), key=lambda j: (-sc[j], j))
        hk = [sha(t) for t in texts]
        h = sorted(app, key=lambda j: hk[j])
        r1, r2 = app[:], app[:]
        random.Random(f"j-hotpot-1-{p.meta['id']}").shuffle(r1)
        random.Random(f"j-hotpot-2-{p.meta['id']}").shuffle(r2)
        # disjoint paragraph sets: popularity and the trie have nothing to follow and fall back to the hash order
        o = {"hash": h, "pop": h, "best": h, "pin": [j for j in h if j != app[0]] + [app[0]], "rand1": r1, "rand2": r2}
        recs.append({"id": p.meta["id"], "blocks": app, "perm": {a: perm(app, x) for a, x in o.items()}})
    out["hotpot"] = {"kind": "hotpot", "items": recs, "hit": {a: {"eval": 0.0, "trace": 0.0} for a in ARMS}}

    recs = []
    for p in [x for ds in ("hotpotqa", "2wikimqa") for x in load_longbench(tok, datasets=(ds,), n_per=N_EVAL["longbench"])]:
        m = len(p.chunks)
        app = list(range(m))
        hk = [sha(tok.decode(c)) for c in p.chunks]
        r1, r2 = app[:], app[:]
        random.Random(f"j-lb-1-{p.meta['id']}").shuffle(r1)
        random.Random(f"j-lb-2-{p.meta['id']}").shuffle(r2)
        o = {"hash": sorted(app, key=lambda j: hk[j]), "rand1": r1, "rand2": r2}
        recs.append({"id": p.meta["id"], "dataset": p.meta["dataset"], "blocks": app,
                     "perm": {a: perm(app, x) for a, x in o.items()}})
    out["longbench"] = {"kind": "longbench", "items": recs, "hit": None}

    raw = json.dumps(out, separators=(",", ":")).encode()
    blob = base64.b64encode(zlib.compress(raw, 9)).decode()
    lines = "\n".join(f'    "{blob[i:i + 100]}"' for i in range(0, len(blob), 100))
    meta = {"generated_by": "scripts/make_j_orders.py", "tokenizer": args.tokenizer, "ttl": TTL,
            "dense_selector": "cosine of Qwen/Qwen3-Embedding-0.6B question embeddings (last token, no instruction)",
            "sha1_json": hashlib.sha1(raw).hexdigest(), "hit": summary}
    (ROOT / "src" / "kvreuse" / "j_orders_data.py").write_text(
        '"""GENERATED by scripts/make_j_orders.py: the block orders of Experiment J and their simulated hit\n'
        'rates (zlib + base64 of a JSON document; see ``data_j.orders()``). Do not edit."""\n\n'
        f"META = {json.dumps(meta, indent=1)}\n\nBLOB = (\n{lines}\n)\n")
    print(f"wrote j_orders_data.py: {len(raw) / 1e6:.1f} MB of JSON -> {len(blob) / 1e3:.0f} kB")
    for name, h in summary.items():
        print(f"{name:10s} hit rate, evaluated requests (whole trace): "
              + "  ".join(f"{a} {v['eval'] * 100:.1f} ({v['trace'] * 100:.1f})" for a, v in h.items()))


if __name__ == "__main__":
    main()
