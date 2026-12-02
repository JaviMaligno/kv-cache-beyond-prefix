"""Items for Experiments C (stale-context reuse) and E's dependency-graph, gate-test
and dynamic few-shot parts.

C items are dicts {prefix, h_old, h_new, chunks, suffix, meta}: the prompt of call 1 is
[prefix][h_old][chunks][suffix], call 2 swaps in h_new. Passages come from the same
LongBench loader, truncation and filters as Experiment A. Everything is deterministic
(seeded by the item id), so shards and reruns see the same headers.
"""

from __future__ import annotations

import datetime
import random
import re

from .data import HOTPOT_REPO, _hub, _para, _trec, contains_words, is_yes_no, load_longbench
from .methods import C2_TAIL, C3_FORMATS, C3_HEAD, C3_NEUTRAL, C3_TAIL, C_HEAD
from .metrics import normalize_answer
from .prompts import (QA_HEAD, QA_TAIL, TREC_DEMO, TREC_HEAD, TREC_LABELS, TREC_TAIL, Parts, enc,
                      template_halves)

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FIRST = ["Marta", "Ian", "Priya", "Tomasz", "Aiko", "Diego", "Freya", "Kwame", "Ingrid", "Rashid",
         "Elodie", "Mateus", "Sunita", "Bogdan", "Naoko", "Callum", "Zofia", "Emeka", "Liv", "Farid"]
LAST = ["Kowalczyk", "Okafor", "Venkataraman", "Lindqvist", "Yamashiro", "Echeverria", "Thorsdottir",
        "Mensah", "Halvorsen", "Aldossari", "Beauchene", "Figueiredo", "Chakraborty", "Dragomir",
        "Fujiwara", "Abernathy", "Wisniewska", "Nwachukwu", "Sorensen", "Qureshi"]

C2_FAMILIES = ["code", "name", "date"]
C2_QUESTIONS = {
    "code": "What is the reference code in the request header?",
    "name": "What is the full name of the user in the request header?",
    "date": "What day of the week is given in the request header?",
}


def _stamp(rng):
    d = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randrange(365))
    return d, f"{WEEKDAYS[d.weekday()]} {d.day} {MONTHS[d.month - 1]} {d.year}, {rng.randrange(24):02d}:{rng.randrange(60):02d}"


def c1_header(rng) -> str:
    return f"Request id: {rng.randrange(1, 100000)}. Date: {_stamp(rng)[1]}.\n\n"


def _passage_items(tok, datasets, n_per, max_ctx):
    return load_longbench(tok, datasets=datasets, n_per=n_per, max_ctx_tokens=max_ctx)


def load_c1(tok, n_per=200, max_ctx=6000, seed=0):
    """C1, unrelated edit: 'Request id: 48213. Date: Tuesday 3 March 2026, 09:14.' vs
    another id and date. HotpotQA + 2WikiMQA items, question and gold answers as in A."""
    head, _ = template_halves(tok)
    prefix = enc(tok, head + C_HEAD)
    items = []
    for p in _passage_items(tok, ("hotpotqa", "2wikimqa"), n_per, max_ctx):
        rng = random.Random(f"c1-{seed}-{p.meta['dataset']}-{p.meta['id']}")
        old = c1_header(rng)
        new = c1_header(rng)
        while new == old:
            new = c1_header(rng)
        items.append({"prefix": prefix, "h_old": enc(tok, old), "h_new": enc(tok, new), "chunks": p.chunks,
                      "suffix": p.suffix, "meta": {**p.meta, "header_old": old, "header_new": new}})
    return items


def _c2_fields(rng, absent):
    """One header's fields (code, first, last, date, weekday, stamp), every checked
    value absent from the passages; None if no such draw is found."""
    for _ in range(200):
        code = str(rng.randrange(10000, 100000))
        first, last = rng.choice(FIRST), rng.choice(LAST)
        d, stamp = _stamp(rng)
        wd = WEEKDAYS[d.weekday()]
        if absent(code) and absent(first) and absent(last) and absent(wd):
            return {"code": code, "first": first, "last": last, "name": f"{first} {last}", "date": wd,
                    "stamp": stamp}
    return None


def c2_header(f) -> str:
    return f"Reference code: {f['code']}. User: {f['name']}. Date: {f['stamp']}.\n\n"


def load_c2(tok, n=200, max_ctx=2000, seed=0):
    """C2, leak test: every header field changes between the calls; the question asks
    for ONE of them (family = code / user name / weekday, cycling by item). Old and
    new values always differ (for names: first and last name both differ) and neither
    occurs in the passages as whole words. Passages: LongBench hotpotqa, as in A but
    capped at ``max_ctx`` tokens; they stay in the prompt as (irrelevant) context."""
    head, tail = template_halves(tok)
    prefix = enc(tok, head + C_HEAD)
    items, skipped = [], 0
    for i, p in enumerate(_passage_items(tok, ("hotpotqa",), n, max_ctx)):
        text = normalize_answer(tok.decode([t for c in p.chunks for t in c]))
        absent = lambda v: not contains_words(text, normalize_answer(v))
        rng = random.Random(f"c2-{seed}-{p.meta['id']}")
        fam = C2_FAMILIES[i % len(C2_FAMILIES)]
        old = _c2_fields(rng, absent)
        new = None
        for _ in range(200):
            new = _c2_fields(rng, absent)
            if new is None or old is None:
                break
            if (new["code"] != old["code"] and new["first"] != old["first"] and new["last"] != old["last"]
                    and new["date"] != old["date"]):
                break
            new = None
        if old is None or new is None:
            skipped += 1
            continue
        q = C2_QUESTIONS[fam]
        items.append({"prefix": prefix, "h_old": enc(tok, c2_header(old)), "h_new": enc(tok, c2_header(new)),
                      "chunks": p.chunks, "suffix": enc(tok, C2_TAIL.format(q=q) + tail),
                      "meta": {"dataset": p.meta["dataset"], "id": p.meta["id"], "family": fam, "question": q,
                               "value_old": old[fam], "value_new": new[fam], "header_old": c2_header(old),
                               "header_new": c2_header(new), "ctx_tokens": p.meta["ctx_tokens"],
                               "n_skipped_before": skipped}})
    return items


C3_LENGTH_SHARE = 0.4      # the case family is the mechanically clean one: it gets 60 %
C3_MAX_GOLD_WORDS = 2      # length family: only questions whose gold answer CAN be short


def load_c3(tok, n=100, max_ctx=2000):
    """C3, instruction edit: the header is a format instruction and it flips between
    the calls. Families: case (UPPERCASE <-> lowercase, 60 % of the items) and length
    (one word <-> full sentence, 40 %); both directions, alternating within a family.
    The length family only takes questions whose every gold answer has at most
    ``C3_MAX_GOLD_WORDS`` words (a multi-word title cannot obey "one word"). Every item
    also carries ``h_default``, a neutral header with no format instruction (control).
    Passages and questions: LongBench 2wikimqa (other passages than C2), capped at
    ``max_ctx`` tokens; items are taken in dataset order."""
    head, tail = template_halves(tok)
    prefix = enc(tok, head + C3_HEAD)
    n_len = round(n * C3_LENGTH_SHARE)
    quota = {"length": n_len, "case": n - n_len}
    count = {"length": 0, "case": 0}
    h_default = enc(tok, C3_NEUTRAL)
    items = []
    for p in _passage_items(tok, ("2wikimqa",), 200, max_ctx):
        if len(items) >= n:
            break
        short_gold = all(len(normalize_answer(a).split()) <= C3_MAX_GOLD_WORDS for a in p.meta["answers"])
        behind = count["length"] * quota["case"] <= count["case"] * quota["length"]
        if short_gold and count["length"] < quota["length"] and (behind or count["case"] >= quota["case"]):
            fam = "length"
        elif count["case"] < quota["case"]:
            fam = "case"
        else:
            continue
        a, b = list(C3_FORMATS[fam])
        old_c, new_c = (a, b) if count[fam] % 2 == 0 else (b, a)
        count[fam] += 1
        items.append({"prefix": prefix, "h_old": enc(tok, C3_FORMATS[fam][old_c]),
                      "h_new": enc(tok, C3_FORMATS[fam][new_c]), "h_default": h_default, "chunks": p.chunks,
                      "suffix": enc(tok, C3_TAIL.format(q=p.meta["question"]) + tail),
                      "meta": {"dataset": p.meta["dataset"], "id": p.meta["id"], "family": fam,
                               "question": p.meta["question"], "answers": p.meta["answers"],
                               "class_old": old_c, "class_new": new_c, "header_old": C3_FORMATS[fam][old_c],
                               "header_new": C3_FORMATS[fam][new_c], "header_default": C3_NEUTRAL,
                               "ctx_tokens": p.meta["ctx_tokens"]}})
    return items


def load_graph(tok, n=200, seed=0, min_paragraphs=6):
    """E's dependency-graph items: HotpotQA distractor validation questions with exactly
    two supporting paragraphs, both present, in the dataset's own (shuffled) paragraph
    order, one chunk per paragraph. ``gold`` = the two supporting chunk indices."""
    import pandas as pd

    df = pd.read_parquet(_hub(HOTPOT_REPO, "distractor/validation-00000-of-00001.parquet"))
    rows = df.to_dict("records")
    order = list(range(len(rows)))
    random.Random(f"graph-{seed}").shuffle(order)
    head, tail = template_halves(tok)
    prefix = enc(tok, head + QA_HEAD)
    items = []
    for i in order:
        r = rows[i]
        titles = list(r["context"]["title"])
        sup = list(dict.fromkeys(r["supporting_facts"]["title"]))
        if len(sup) != 2 or not all(t in titles for t in sup) or len(titles) < min_paragraphs:
            continue
        if len(set(titles)) != len(titles):
            continue
        texts = [_para(t, s) for t, s in zip(titles, r["context"]["sentences"])]
        chunks = [enc(tok, t) for t in texts]
        ans = [r["answer"]]
        kept = normalize_answer("".join(texts))
        items.append(Parts(prefix=prefix, chunks=chunks, suffix=enc(tok, QA_TAIL.format(q=r["question"]) + tail),
                           meta={"dataset": "hotpot_distractor", "id": r["id"], "question": r["question"],
                                 "answers": ans, "type": r["type"], "level": r.get("level"),
                                 "gold": sorted(titles.index(t) for t in sup), "n_passages": len(chunks),
                                 "ctx_tokens": sum(len(c) for c in chunks), "yes_no": is_yes_no(ans),
                                 "answer_in_context": (not is_yes_no(ans))
                                 and contains_words(kept, normalize_answer(r["answer"]))}))
        if len(items) >= n:
            break
    return items


# ----------------------------------------------------------------------------
# E, gate test: short triples (A, B, D)
# ----------------------------------------------------------------------------

def load_gate(tok, n=24, max_tok=150, min_tok=8, seed=0):
    """``n`` triples, alternating dependent / control, n/2 of each, all after the same
    instruction prefix (QA_HEAD).

    Dependent: a HotpotQA distractor BRIDGE question whose answer occurs in exactly one
    of its two supporting paragraphs. D = that answer paragraph; the other supporting
    paragraph (the bridge) is A for even triples and B for odd ones; the remaining
    slot is the question's first non-supporting paragraph that fits.
    Control: the SAME D, with A and B = the distractor paragraphs of the next two
    accepted questions (never a paragraph of D's own question): unrelated.
    Every passage has ``min_tok`` to ``max_tok`` tokens. Deterministic; the first
    triples of a larger ``n`` are the triples of a smaller one."""
    import pandas as pd

    df = pd.read_parquet(_hub(HOTPOT_REPO, "distractor/validation-00000-of-00001.parquet"))
    rows = df.to_dict("records")
    order = list(range(len(rows)))
    random.Random(f"gate-{seed}").shuffle(order)
    head, _ = template_halves(tok)
    prefix = enc(tok, head + QA_HEAD)
    fits = lambda ids: min_tok <= len(ids) <= max_tok
    half = n // 2
    bases = []
    for i in order:
        if len(bases) >= half + 2:
            break
        r = rows[i]
        ans = normalize_answer(r["answer"])
        titles = list(r["context"]["title"])
        sup = list(dict.fromkeys(r["supporting_facts"]["title"]))
        if (r["type"] != "bridge" or not ans or ans in ("yes", "no") or len(sup) != 2
                or not all(t in titles for t in sup) or len(set(titles)) != len(titles)):
            continue
        paras = dict(zip(titles, r["context"]["sentences"]))
        text = {t: _para(t, paras[t]) for t in titles}
        has = [t for t in sup if contains_words(normalize_answer(text[t]), ans)]
        if len(has) != 1:
            continue
        d_t = has[0]
        br_t = [t for t in sup if t != d_t][0]
        ids = {t: enc(tok, text[t]) for t in titles}
        dis = [t for t in titles if t not in sup and fits(ids[t])]
        if not (fits(ids[d_t]) and fits(ids[br_t]) and dis):
            continue
        if any(set(titles) & set(b["titles_all"]) for b in bases):   # donors must be unrelated
            continue
        bases.append({"id": r["id"], "question": r["question"], "answer": r["answer"], "titles_all": titles,
                      "D": (d_t, ids[d_t]), "bridge": (br_t, ids[br_t]), "distractor": (dis[0], ids[dis[0]])})
    assert len(bases) == half + 2, "not enough short bridge questions"
    out = []
    for t in range(half):
        b = bases[t]
        slot = "A" if t % 2 == 0 else "B"
        first, second = (b["bridge"], b["distractor"]) if slot == "A" else (b["distractor"], b["bridge"])
        common = {"id": b["id"], "prefix": prefix, "D": b["D"][1], "question": b["question"],
                  "answer": b["answer"], "bridge_title": b["bridge"][0], "context_titles": b["titles_all"]}
        out.append({"key": f"GATE/dep/{b['id']}", "kind": "dep", **common, "A": first[1], "B": second[1],
                    "bridge_slot": slot, "titles": {"A": first[0], "B": second[0], "D": b["D"][0]}})
        ua, ub = bases[t + 1]["distractor"], bases[t + 2]["distractor"]
        out.append({"key": f"GATE/ctrl/{b['id']}", "kind": "ctrl", **common, "A": ua[1], "B": ub[1],
                    "bridge_slot": None, "titles": {"A": ua[0], "B": ub[0], "D": b["D"][0]}})
    return out


# ----------------------------------------------------------------------------
# E, dynamic few-shot: a demo pool and one assembly of k demos per test question
# ----------------------------------------------------------------------------

def jaccard(a: str, b: str) -> float:
    """Cheap lexical similarity: Jaccard of the lower-cased word sets."""
    wa, wb = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(wa & wb) / max(1, len(wa | wb))


def load_dyn(tok, n_pool=64, n_test=200, k=8, seed=0, demo_seed=1234, test_seed=4321):
    """Pool: ``n_pool`` TREC train demos, class-balanced round-robin in B2's sampling
    order (so the pool starts with B2's demo sets). Tests: the first ``n_test`` of B2's
    300 test questions (indices pair with B2). Each test carries two assemblies of
    ``k`` pool indices, in prompt order:
    ``random``   a fixed-seed random subset, in sampled order;
    ``nearest``  the k demos with the largest ``jaccard`` to the question, the most
                 similar LAST (next to the question); ties go to the lower pool index.
    Returns (pool, prefix, tests)."""
    train, test = _trec("train"), _trec("test")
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
    pool = [{"id": j, "text": x["text"].strip(), "label": TREC_LABELS[x["label_coarse_original"]],
             "tokens": enc(tok, TREC_DEMO.format(q=x["text"].strip(), a=TREC_LABELS[x["label_coarse_original"]]))}
            for j, x in enumerate(demos)]
    head, tail = template_halves(tok)
    prefix = enc(tok, head + TREC_HEAD)
    tests = []
    for i, t in enumerate(random.Random(test_seed).sample(test, 300)[:n_test]):
        text = t["text"].strip()
        sim = [jaccard(text, p["text"]) for p in pool]
        near = sorted(range(n_pool), key=lambda j: (-sim[j], j))[:k][::-1]
        tests.append({"i": i, "text": text, "label": TREC_LABELS[t["label_coarse_original"]],
                      "suffix": enc(tok, TREC_TAIL.format(q=text) + tail),
                      "random": random.Random(f"dyn-{seed}-{i}").sample(range(n_pool), k), "nearest": near})
    return pool, prefix, tests
