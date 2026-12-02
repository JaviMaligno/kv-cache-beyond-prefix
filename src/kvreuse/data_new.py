"""Items for Experiments C (stale-context reuse) and E's dependency-graph part.

C items are dicts {prefix, h_old, h_new, chunks, suffix, meta}: the prompt of call 1 is
[prefix][h_old][chunks][suffix], call 2 swaps in h_new. Passages come from the same
LongBench loader, truncation and filters as Experiment A. Everything is deterministic
(seeded by the item id), so shards and reruns see the same headers.
"""

from __future__ import annotations

import datetime
import random

from .data import HOTPOT_REPO, _hub, _para, contains_words, is_yes_no, load_longbench
from .methods import C2_TAIL, C3_FORMATS, C3_HEAD, C3_NEUTRAL, C3_TAIL, C_HEAD
from .metrics import normalize_answer
from .prompts import QA_HEAD, QA_TAIL, Parts, enc, template_halves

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
