"""Dataset loading. Reads files straight from the HF hub (no ``datasets`` scripts:
LongBench and TREC only ship loading scripts that current ``datasets`` refuses)."""

from __future__ import annotations

import json
import random
import re
import zipfile

from .metrics import normalize_answer
from .prompts import (QA_HEAD, QA_TAIL, TREC_DEMO, TREC_HEAD, TREC_LABELS, TREC_TAIL, Parts, enc,
                      template_halves)

LONGBENCH_REPO = "THUDM/LongBench"
HOTPOT_REPO = "hotpotqa/hotpot_qa"
TREC_REPO = "SetFit/TREC-QC"


def _hub(repo, filename):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset")


def prefetch_all():
    """Download every data file once (Kaggle: before spawning GPU workers)."""
    _hub(LONGBENCH_REPO, "data.zip")
    _hub(HOTPOT_REPO, "distractor/validation-00000-of-00001.parquet")
    _hub(TREC_REPO, "train.jsonl")
    _hub(TREC_REPO, "test.jsonl")


# ----------------------------------------------------------------------------
# Experiment A: LongBench hotpotqa / 2wikimqa
# ----------------------------------------------------------------------------

def contains_words(haystack_norm: str, needle_norm: str) -> bool:
    """Whole-word containment on normalized text ('no' is not in 'known')."""
    if not needle_norm:
        return False
    return re.search(r"(?<!\S)" + re.escape(needle_norm) + r"(?!\S)", haystack_norm) is not None


def is_yes_no(answers) -> bool:
    return all(normalize_answer(a) in ("yes", "no") for a in answers)


def split_passages(context: str):
    """Split a LongBench multi-doc context into its 'Passage i:' blocks (verbatim,
    so the concatenation equals the original context)."""
    pieces = [p for p in re.split(r"(?=Passage \d+:\n)", context) if p]
    if len(pieces) > 1 and not pieces[0].startswith("Passage "):
        pieces = [pieces[0] + pieces[1]] + pieces[2:]
    return pieces


def waterfill(lengths, budget):
    """Per-passage token caps so that sum(min(len, cap)) <= budget, keeping every
    passage: short passages keep everything, the rest share what is left equally."""
    caps = list(lengths)
    if sum(lengths) <= budget:
        return caps
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    left, n_left = budget, len(lengths)
    for i in order:
        share = left // n_left
        caps[i] = min(lengths[i], share)
        left -= caps[i]
        n_left -= 1
    return caps


def load_longbench(tok, datasets=("hotpotqa", "2wikimqa"), n_per=200, max_ctx_tokens=6000):
    """Items for Experiment A, one chunk per LongBench passage.

    Contexts over ``max_ctx_tokens`` are TRUNCATED, not filtered (both datasets have
    exactly 200 items and most contexts are longer): every passage is kept and cut
    to a water-filled token cap (its head is kept; truncated passages end with
    "\n"). Recorded in meta: ctx_tokens_orig, ctx_tokens, n_passages,
    n_passages_cut, truncated, yes_no (the gold answer is yes/no: never "in the
    context", report as its own stratum), answer_in_context (a normalized gold answer
    occurs in the kept text as whole words; always False for yes/no items).
    """
    z = zipfile.ZipFile(_hub(LONGBENCH_REPO, "data.zip"))
    nl = enc(tok, "\n")
    head, tail = template_halves(tok)
    prefix = enc(tok, head + QA_HEAD)
    items = []
    for ds in datasets:
        rows = [json.loads(l) for l in z.open(f"data/{ds}.jsonl")][:n_per]
        for r in rows:
            passages = split_passages(r["context"])
            ids = [enc(tok, p) for p in passages]
            lens = [len(x) for x in ids]
            caps = waterfill(lens, max_ctx_tokens - len(nl) * len(ids))
            chunks, n_cut = [], 0
            for x, c in zip(ids, caps):
                if c < len(x):
                    chunks.append(x[:c] + nl)
                    n_cut += 1
                else:
                    chunks.append(x)
            kept_text = normalize_answer(tok.decode([t for c in chunks for t in c]))
            items.append(Parts(
                prefix=prefix,
                chunks=chunks,
                suffix=enc(tok, QA_TAIL.format(q=r["input"]) + tail),
                meta={
                    "dataset": ds, "id": r["_id"], "question": r["input"], "answers": r["answers"],
                    "n_passages": len(passages), "n_passages_cut": n_cut, "truncated": n_cut > 0,
                    "ctx_tokens_orig": sum(lens), "ctx_tokens": sum(len(c) for c in chunks),
                    "yes_no": is_yes_no(r["answers"]),
                    "answer_in_context": (not is_yes_no(r["answers"]))
                    and any(contains_words(kept_text, normalize_answer(a)) for a in r["answers"]),
                },
            ))
    return items


# ----------------------------------------------------------------------------
# Experiment B1: HotpotQA distractor, answer doc with different neighbours
# ----------------------------------------------------------------------------

# Every condition contains BOTH supporting paragraphs (the information in the prompt
# is constant); only what sits right before the answer doc changes. The answer doc is
# the reused (independently cached) chunk; everything before it is an exact prefix,
# anything after it is computed online.
#   answer_first : [answer][bridge]          answer doc first: nothing before it to miss
#                                            (control; in full prefill it cannot see the
#                                            bridge either, causal attention)
#   bridge       : [bridge][answer]          right after the paragraph it depends on
#   bridge_d{K}  : [bridge][d1..dK][answer]  K unrelated paragraphs in between
#   bridge_rel   : [bridge][rel][answer]     one RELATED-but-not-needed paragraph in
#                                            between (HotpotQA's own retrieved distractor)
B1_CONDITIONS = ["answer_first", "bridge", "bridge_d1", "bridge_d3", "bridge_d9", "bridge_rel"]


def _para(title, sentences):
    return f"{title}\n{''.join(sentences).strip()}\n\n"


def load_b1(tok, n=200, seed=0):
    """Bridge questions whose (normalized) answer string occurs in exactly one of the
    two supporting paragraphs: that one is the answer doc, the other the bridge doc.

    Unrelated distractors are paragraphs drawn from OTHER questions, nested so d1 is a
    prefix of d3 of d9, and rejected if their normalized text contains the answer or
    their title equals the bridge/answer title (count kept in ``n_rejected``). The
    related distractor is the first of the question's own (retrieval-chosen)
    non-supporting paragraphs that does not contain the answer; items without one are
    skipped."""
    import pandas as pd

    df = pd.read_parquet(_hub(HOTPOT_REPO, "distractor/validation-00000-of-00001.parquet"))
    rows = df.to_dict("records")
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)

    pool = []  # (row_idx, title, paragraph text) from non-supporting paragraphs
    for i, r in enumerate(rows):
        sup = set(r["supporting_facts"]["title"])
        for t, s in zip(r["context"]["title"], r["context"]["sentences"]):
            if t not in sup:
                pool.append((i, t, _para(t, s)))

    head, tail = template_halves(tok)
    prefix = enc(tok, head + QA_HEAD)
    items = []
    for i in order:
        r = rows[i]
        if r["type"] != "bridge":
            continue
        ans = normalize_answer(r["answer"])
        if not ans or ans in ("yes", "no"):
            continue
        sup_titles = list(dict.fromkeys(r["supporting_facts"]["title"]))
        if len(sup_titles) != 2:
            continue
        paras = dict(zip(r["context"]["title"], r["context"]["sentences"]))
        if not all(t in paras for t in sup_titles):
            continue
        texts = {t: _para(t, paras[t]) for t in sup_titles}
        has = [t for t in sup_titles if contains_words(normalize_answer(texts[t]), ans)]
        if len(has) != 1:
            continue
        a_t = has[0]
        b_t = [t for t in sup_titles if t != a_t][0]
        rel = [(t, _para(t, paras[t])) for t in r["context"]["title"]
               if t not in sup_titles and not contains_words(normalize_answer(_para(t, paras[t])), ans)]
        if not rel:
            continue
        r2 = random.Random(f"{seed}-{r['id']}")
        distractors, n_rej = [], 0
        while len(distractors) < 9:
            j, t, p = pool[r2.randrange(len(pool))]
            if j == i:
                continue
            if t in (a_t, b_t) or contains_words(normalize_answer(p), ans):
                n_rej += 1
                continue
            distractors.append(p)
        items.append({
            "id": r["id"], "question": r["question"], "answers": [r["answer"]],
            "answer_doc": enc(tok, texts[a_t]), "bridge_doc": enc(tok, texts[b_t]),
            "distractors": [enc(tok, d) for d in distractors], "related": enc(tok, rel[0][1]),
            "suffix": enc(tok, QA_TAIL.format(q=r["question"]) + tail),
            "prefix": prefix, "answer_title": a_t, "bridge_title": b_t, "related_title": rel[0][0],
            "n_rejected": n_rej,
        })
        if len(items) >= n:
            break
    return items


def b1_parts(item, condition):
    """Returns (Parts, index of the reused answer-doc chunk)."""
    a, b, d = item["answer_doc"], item["bridge_doc"], item["distractors"]
    if condition == "answer_first":
        chunks = [a, b]
    elif condition == "bridge":
        chunks = [b, a]
    elif condition == "bridge_rel":
        chunks = [b, item["related"], a]
    else:
        k = int(condition.removeprefix("bridge_d"))
        chunks = [b] + list(d[:k]) + [a]
    ai = 0 if condition == "answer_first" else len(chunks) - 1
    return Parts(prefix=item["prefix"], chunks=chunks, suffix=item["suffix"], meta={"condition": condition}), ai


# ----------------------------------------------------------------------------
# Experiment B2: TREC few-shot, one demo per chunk
# ----------------------------------------------------------------------------

def _trec(split):
    with open(_hub(TREC_REPO, f"{split}.jsonl")) as f:
        return [json.loads(l) for l in f]


def load_b2(tok, n_test=300, ks=(16, 32), seeds=(0, 1, 2), demo_seed=1234, test_seed=4321):
    """Demo set per k: class-balanced round-robin sample from train (fixed); each
    ordering seed permutes that set. Test: ``n_test`` items from the TREC test split."""
    train, test = _trec("train"), _trec("test")
    labels = list(TREC_LABELS)
    rng = random.Random(demo_seed)
    by = {c: [r for r in train if r["label_coarse_original"] == c] for c in labels}
    for c in labels:
        rng.shuffle(by[c])
    head, tail = template_halves(tok)
    prefix = enc(tok, head + TREC_HEAD)
    configs = []
    for k in ks:
        demos, ptr = [], {c: 0 for c in labels}
        while len(demos) < k:
            for c in labels:
                if len(demos) < k:
                    demos.append(by[c][ptr[c]])
                    ptr[c] += 1
        for s in seeds:
            d = list(demos)
            random.Random(s).shuffle(d)
            chunks = [enc(tok, TREC_DEMO.format(q=x["text"].strip(), a=TREC_LABELS[x["label_coarse_original"]]))
                      for x in d]
            configs.append({"k": k, "seed": s, "parts": Parts(prefix=prefix, chunks=chunks, suffix=[])})
    trng = random.Random(test_seed)
    tests = trng.sample(test, n_test)
    test_items = [{"i": i, "text": t["text"].strip(), "label": TREC_LABELS[t["label_coarse_original"]],
                   "suffix": enc(tok, TREC_TAIL.format(q=t["text"].strip()) + tail)} for i, t in enumerate(tests)]
    return configs, test_items
