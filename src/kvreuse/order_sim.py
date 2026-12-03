"""Experiment J, CPU side: which order would a prefix cache choose, and how many tokens
would it serve? Token counts only, no model.

A request is a set of blocks (demos, passages) placed after a fixed head; a policy picks
their order; the cache is a prefix trie over block ids. Hit tokens = token length of the
longest cached path that is a prefix of the ordered request.

The mechanism is published, not ours: CacheWeaver (arXiv 2606.19667), ContextPilot (arXiv
2511.03475), KaleidoKV (arXiv 2611.19253). This module only produces the orders whose
QUALITY cost Experiment J measures. Pure Python + numpy. Tests: ``tests/test_order_sim.py``.
"""

from __future__ import annotations

import hashlib
import random

import numpy as np

POLICIES = ["relevance", "hash", "pop_frozen", "pop_pin", "trie_greedy", "trie_best", "random"]
DFS_CAP = 20000


def hash_key(text: str) -> str:
    return hashlib.sha1(str(text).encode()).hexdigest()


class Trie:
    """Prefix trie over block ids. ``ttl``: an entry dies ``ttl`` requests after its last
    use (None = never). Time is the request counter."""

    def __init__(self, tok_len, ttl=None):
        self.tok_len, self.ttl = tok_len, ttl
        self.children, self.hits, self.last = [{}], [0], [0]

    def child(self, n, b, t):
        c = self.children[n].get(b)
        if c is not None and (self.ttl is None or t - self.last[c] <= self.ttl):
            return c
        return None

    def match(self, order, t):
        """Token length of the longest cached prefix of ``order`` at time ``t``."""
        n, tok = 0, 0
        for b in order:
            c = self.child(n, b, t)
            if c is None:
                break
            tok += self.tok_len[b]
            n = c
        return tok

    def insert(self, order, t):
        n = 0
        for b in order:
            c = self.children[n].get(b)
            if c is None:
                c = len(self.children)
                self.children.append({})
                self.hits.append(0)
                self.last.append(t)
                self.children[n][b] = c
            elif self.ttl is not None and t - self.last[c] > self.ttl:
                self.hits[c] = 0                     # an expired entry is rewritten
            self.hits[c] += 1
            self.last[c] = t
            n = c


def run_policy(policy, reqs, tok_len, hkey, ttl=None, seed=0, orders_out=None, top="last"):
    """Serve ``reqs`` (lists of block ids in the APPLICATION's order) one after the other
    with one ordering policy and its own cache. Returns the hit tokens per request;
    ``orders_out`` receives the order sent for each request.

    relevance    the application's order
    hash         sorted by ``hkey`` (a fixed global order: depends only on the set)
    pop_frozen   most used first (ties by hash); counts of past requests, frozen after the
                 first 10 % of the trace
    pop_pin      pop_frozen with the most relevant block moved LAST, next to the question.
                 ``top`` says where that block is in the application's order: 'last'
                 (few-shot, most similar last) or 'first' (retrieval, best rank first)
    trie_greedy  walk the trie taking the cached child with most past hits; the rest by
                 online popularity
    trie_best    the longest (in tokens) cached path made only of the request's blocks
                 (depth-first search, capped); the rest by online popularity
    random       a seeded shuffle
    """
    trie = Trie(tok_len, ttl)
    rng = random.Random(seed)
    cnt = np.zeros(len(tok_len), dtype=np.int64)
    frozen = None
    freeze_at = max(1, len(reqs) // 10)
    hits = np.zeros(len(reqs))
    for t, base in enumerate(reqs, start=1):
        base = list(base)
        if policy == "relevance":
            order = base
        elif policy == "random":
            order = base[:]
            rng.shuffle(order)
        elif policy == "hash":
            order = sorted(base, key=lambda b: hkey[b])
        elif policy in ("pop_frozen", "pop_pin"):
            c = cnt if frozen is None else frozen
            order = sorted(base, key=lambda b: (-c[b], hkey[b]))
            if policy == "pop_pin":
                star = base[-1] if top == "last" else base[0]
                order = [b for b in order if b != star] + [star]
        elif policy == "trie_greedy":
            rest, order, n = set(base), [], 0
            while rest:
                best, bk = None, None
                for b in rest:
                    c = trie.child(n, b, t)
                    if c is not None:
                        k = (-trie.hits[c], -cnt[b], hkey[b])
                        if bk is None or k < bk:
                            best, bk = (b, c), k
                if best is None:
                    break
                order.append(best[0])
                rest.discard(best[0])
                n = best[1]
            order += sorted(rest, key=lambda b: (-cnt[b], hkey[b]))
        elif policy == "trie_best":
            S = set(base)
            best_tok, best_path, visited = 0, [], 0
            stack = [(0, 0, [])]
            while stack and visited < DFS_CAP:
                n, tok, path = stack.pop()
                visited += 1
                if tok > best_tok:
                    best_tok, best_path = tok, path
                for b in [b for b in trie.children[n] if b in S and b not in path]:
                    c = trie.child(n, b, t)
                    if c is not None:
                        stack.append((c, tok + tok_len[b], path + [b]))
            order = best_path + sorted(S - set(best_path), key=lambda b: (-cnt[b], hkey[b]))
        else:
            raise ValueError(policy)
        hits[t - 1] = trie.match(order, t)
        if orders_out is not None:
            orders_out.append([int(b) for b in order])
        trie.insert(order, t)
        cnt[base] += 1
        if policy in ("pop_frozen", "pop_pin") and t == freeze_at:
            frozen = cnt.copy()
    return hits


# Experiment J's arms: name -> (policy, seed)
ARMS = {"app": ("relevance", 0), "hash": ("hash", 0), "pop": ("pop_frozen", 0), "best": ("trie_best", 0),
        "pin": ("pop_pin", 0), "rand1": ("random", 1), "rand2": ("random", 2)}


def run_arms(reqs, tok_len, hkey, top, ttl=200):
    """Every arm of Experiment J over ONE trace, each with its own cache: ({arm: orders},
    {arm: hit tokens per request}). Nothing is assumed about the trace: where requests
    share no block the hits come out as 0, they are not set to 0."""
    orders, hits = {}, {}
    for arm, (pol, seed) in ARMS.items():
        o = []
        hits[arm] = run_policy(pol, reqs, tok_len, hkey, ttl=ttl, seed=seed, orders_out=o, top=top)
        orders[arm] = o
    return orders, hits


def replay(orders, tok_len, ttl=None):
    """Hit tokens of a FIXED list of orders served one after the other (what any policy's
    output would hit): used to check shipped orders against their shipped hit rates."""
    trie = Trie(tok_len, ttl)
    hits = np.zeros(len(orders))
    for t, order in enumerate(orders, start=1):
        hits[t - 1] = trie.match(order, t)
        trie.insert(order, t)
    return hits


def hit_rate(hits, reqs, tok_len, only=None) -> float:
    """sum(hit tokens) / sum(block tokens), over all requests or the indices ``only``."""
    idx = range(len(reqs)) if only is None else only
    tot = sum(sum(tok_len[b] for b in reqs[i]) for i in idx)
    return float(sum(hits[i] for i in idx) / max(tot, 1))


def pairwise_bound(reqs, tok_len, ttl=None):
    """Upper bound for EVERY policy: a matched path is a prefix of one earlier request, so
    hit_i <= max over earlier requests j (within the TTL window) of tokens(S_i & S_j)."""
    sets = [set(r) for r in reqs]
    out = np.zeros(len(reqs))
    for i in range(1, len(reqs)):
        lo = 0 if ttl is None else max(0, i - ttl)
        out[i] = max((sum(tok_len[b] for b in sets[i] & sets[j]) for j in range(lo, i)), default=0)
    return out
