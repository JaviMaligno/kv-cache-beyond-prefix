"""Items for Experiment I (see ``analyze_i``). Deterministic; the first items of a larger
n are the items of a smaller one.

I1 items: {prefix, pre, b_old, b_new, post, suffix, meta}, as F1's, plus in ``meta`` the
target spans (token offsets inside ``post`` of the sentences that hold the candidate
facts) and ``other_pool`` (indices of the real paragraphs a control repair may touch).
Every passage is tokenised in segments, so a fact sentence is exactly a token span.
I2 items: as F2's.
"""

from __future__ import annotations

import random

from .data import contains_words, load_longbench
from .data_f import (ALIAS_FACT, ALIAS_MEMO, ALIAS_NOTE, ALIAS_Q, ALIASES, CITIES, COMPANIES, F2_POSITIONS, F2_SIZES,
                     F_DATASETS, F_HEAD, F_TAIL, UNIT_NOTE, UNIT_Q, _TITLE_OK, _c1_rng, _hotpot_rows)
from .data_new import FIRST, LAST, WEEKDAYS, c1_header
from .methods import C_HEAD
from .metrics import normalize_answer
from .prompts import enc, template_halves

I1_FAMILIES = ["alias", "unit", "removed"]
UNIT_SENT = {"euros": "The invoice from {company} was for {euros} euros, which is {dollars} dollars.",
             "dollars": "The invoice from {company} was for {dollars} dollars, which is {euros} euros."}
REMOVED_NOTE = "Note: the duty officer for these passages is {name}.\n\n"
REMOVED_LOG = "The duty officer signed the log on {weekday} and left for {city}."
REMOVED_Q = "Who is the duty officer who signed the log on {weekday}? Answer with the full name only."


def load_i1(tok, n_per_family=100, max_par=10, max_ctx=2000, seed=0):
    """Fresh items: the HotpotQA-distractor questions are taken from the END of the very
    order F1 walks from the start (``data_f.load_f1``, seed 0), so no question is shared
    with F1's items (300 in the 3B run) or its pilot."""
    rows, order = _hotpot_rows(f"f1-{seed}")
    head, tail = template_halves(tok)
    pre = enc(tok, head + F_HEAD)
    nn = enc(tok, "\n\n")
    items, count = [], {f: 0 for f in I1_FAMILIES}
    for ri in reversed(order):
        if len(items) >= n_per_family * len(I1_FAMILIES):
            break
        fam = I1_FAMILIES[len(items) % len(I1_FAMILIES)]
        r = rows[ri]
        titles = list(r["context"]["title"])[:max_par]
        bodies = ["".join(s).strip() for s in list(r["context"]["sentences"])[:max_par]]
        if len(titles) < 5 or len(set(titles)) != len(titles) or not all(bodies):
            continue
        real = normalize_answer(" ".join(titles + bodies))
        absent = lambda v: not contains_words(real, normalize_answer(v))
        rng = random.Random(f"i1-{seed}-{r['id']}")
        i = count[fam]
        chunks = [enc(tok, f"{t}\n{b}") + nn for t, b in zip(titles, bodies)]      # real paragraphs
        fact_at = {}                                                               # chunk index -> (start, end) inside it
        meta = {"dataset": "hotpot_distractor", "id": r["id"], "family": fam, "index": i}
        if fam == "alias":
            ok = [j for j, t in enumerate(titles) if _TITLE_OK.fullmatch(t) and len(t.split()) <= 5]
            ok = [j for j in ok if not any(j != k and titles[j].lower() in titles[k].lower() for k in range(len(titles)))]
            alias = next((a for a in rng.sample(ALIASES, len(ALIASES)) if absent(a) and absent(a.split()[1])), None)
            if len(ok) < 2 or alias is None:
                continue
            a, b = sorted(rng.sample(ok, 2))
            x, y = (a, b) if i % 2 == 0 else (b, a)          # x = the OLD entity; even items: its paragraph first
            codes = []
            while len(codes) < 2:
                c = str(rng.randrange(10000, 100000))
                if absent(c) and c not in codes:
                    codes.append(c)
            for j, c in ((x, codes[0]), (y, codes[1])):
                body = enc(tok, f"{titles[j]}\n{bodies[j]}")
                fact = enc(tok, ALIAS_FACT.format(entity=titles[j], code=c))
                chunks[j] = body + fact + nn
                fact_at[j] = (len(body), len(body) + len(fact))
            chunks.append(enc(tok, ALIAS_MEMO.format(alias=alias)))
            b_old = enc(tok, ALIAS_NOTE.format(alias=alias, entity=titles[x]))
            b_new = enc(tok, ALIAS_NOTE.format(alias=alias, entity=titles[y]))
            q = ALIAS_Q.format(alias=alias)
            excluded = {x, y, len(chunks) - 1}
            meta.update({"alias": alias, "entity_old": titles[x], "entity_new": titles[y], "value_old": codes[0],
                         "value_new": codes[1], "order": "old first" if x < y else "new first"})
        elif fam == "unit":
            company = next((c for c in rng.sample(COMPANIES, len(COMPANIES)) if absent(c)), None)
            amounts = []
            while len(amounts) < 2:
                a = str(rng.randrange(1000, 10000))
                if absent(a) and a not in amounts:
                    amounts.append(a)
            if company is None:
                continue
            first_cur = ("euros", "dollars")[i % 2]                  # which currency the sentence states first
            u_old = ("euros", "dollars")[(i // 2) % 2]               # which one the OLD note chose
            u_new = "dollars" if u_old == "euros" else "euros"
            val = {"euros": amounts[0], "dollars": amounts[1]}
            at = rng.randrange(1, len(chunks) + 1)
            lead = enc(tok, "Invoice record\n")
            sent = enc(tok, UNIT_SENT[first_cur].format(company=company, **val))
            chunks.insert(at, lead + sent + nn)
            fact_at[at] = (len(lead), len(lead) + len(sent))
            b_old, b_new = enc(tok, UNIT_NOTE.format(unit=u_old)), enc(tok, UNIT_NOTE.format(unit=u_new))
            q = UNIT_Q.format(company=company)
            excluded = {at}
            meta.update({"company": company, **val, "value_old": val[u_old], "value_new": val[u_new],
                         "order": f"{'old' if first_cur == u_old else 'new'} first, {first_cur} first",
                         "direction": f"{u_old}->{u_new}"})
        else:
            city = next((c for c in rng.sample(CITIES, len(CITIES)) if absent(c)), None)
            names = []
            for _ in range(200):
                f, l = rng.choice(FIRST), rng.choice(LAST)
                if absent(f) and absent(l) and all(f != a and l != b for a, b in names):
                    names.append((f, l))
                if len(names) == 2:
                    break
            if city is None or len(names) < 2:
                continue
            weekday = rng.choice(WEEKDAYS)
            at = 1 if i % 2 == 0 else len(chunks)                    # early / last
            lead = enc(tok, "Duty log\n")
            sent = enc(tok, REMOVED_LOG.format(weekday=weekday, city=city))
            chunks.insert(at, lead + sent + nn)
            fact_at[at] = (len(lead), len(lead) + len(sent))
            old_n, new_n = (" ".join(n) for n in names)
            b_old, b_new = enc(tok, REMOVED_NOTE.format(name=old_n)), enc(tok, REMOVED_NOTE.format(name=new_n))
            q = REMOVED_Q.format(weekday=weekday)
            excluded = {at}
            meta.update({"city": city, "weekday": weekday, "value_old": old_n, "value_new": new_n,
                         "order": "log early" if at == 1 else "log last"})
        n_ctx = len(b_new) + sum(len(c) for c in chunks)
        if n_ctx > max_ctx:
            continue
        starts, s = [], 0
        for c in chunks:
            starts.append(s)
            s += len(c)
        spans = sorted((starts[j] + a, starts[j] + b) for j, (a, b) in fact_at.items())
        meta.update({"question": q, "block_old": tok.decode(b_old), "block_new": tok.decode(b_new), "ctx_tokens": n_ctx,
                     "n_passages": len(chunks), "target_spans": spans, "target_tokens": sum(b - a for a, b in spans),
                     "fact_chunks": sorted(fact_at), "other_pool": [j for j in range(len(chunks)) if j not in excluded],
                     "fresh": "end of F1's shuffled order (seed 0): disjoint from F1 and its 3B pilot"})
        items.append({"prefix": pre, "pre": pre, "b_old": b_old, "b_new": b_new, "post": chunks,
                      "suffix": enc(tok, F_TAIL.format(q=q) + tail), "meta": meta})
        count[fam] += 1
    return items


def _prose_block(tok, donors, size: int):
    """EXACTLY ``size`` tokens of running text from other questions' passages, as one extra
    passage 'Additional passage:\\n<text>\\n' (``data_f._donor_block`` can fall a few
    tokens short once the passage labels are stripped; here twice the text is read)."""
    import re

    flat = [t for d in donors for c in d.chunks for t in c][: 2 * size + 200]
    ids = enc(tok, "Additional passage:\n" + re.sub(r"Passage \d+:\n", "", tok.decode(flat)))
    nl = enc(tok, "\n")
    out = ids[: size - len(nl)] + nl
    assert len(out) == size, "donor text too short for the block"
    return out


I2_FIRST = 150      # C1, D and F2/F3 used LongBench items below 100, H below 150 (A used all 200)
I2_CONDITIONS = [f"{p}{s}" for s in F2_SIZES for p in F2_POSITIONS]


def load_i2(tok, n_per=50, max_ctx=6000, seed=0, n_time=3):
    """Per LongBench dataset the questions ``I2_FIRST .. I2_FIRST + n_per - 1``, each in
    the six conditions. The block is ALWAYS prose cut from other questions' passages
    (``_prose_block``), exactly 30 / 200 / 800 tokens; C's header is fixed.
    ``timed``: the first ``n_time`` questions of each dataset get repeated timings."""
    head, _ = template_halves(tok)
    prefix = enc(tok, head + C_HEAD)
    items = []
    for ds in F_DATASETS:
        every = load_longbench(tok, datasets=(ds,), n_per=200, max_ctx_tokens=max_ctx)
        n_all = len(every)
        for qi, p in enumerate(every[I2_FIRST: I2_FIRST + n_per]):
            i = I2_FIRST + qi
            h_fix = enc(tok, c1_header(_c1_rng(seed, p.meta)))
            gold = [normalize_answer(a) for a in p.meta["answers"]]
            clean = lambda ids: p.meta["yes_no"] or not any(
                contains_words(normalize_answer(tok.decode(ids)), g) for g in gold)
            blocks, all_clean = {}, True
            offsets = [o for k in range(40) for o in (7 + k, 13 + k)]
            for size in F2_SIZES:
                got = []
                for strict in (True, False):
                    for o in offsets:
                        donors = [every[(i + o + x) % n_all] for x in range(4)]
                        if any(d is p for d in donors):
                            continue
                        b = _prose_block(tok, donors, size)
                        if (clean(b) or not strict) and b not in got:
                            got.append(b)
                        if len(got) == 2:
                            break
                    if len(got) == 2:
                        break
                    all_clean = False
                blocks[size] = got
            lens = [len(c) for c in p.chunks]
            total, acc, cuts = sum(lens), 0, []
            for n in lens[:-1]:
                acc += n
                cuts.append(acc)
            mid = min(range(len(cuts)), key=lambda k: abs(cuts[k] - total / 2)) + 1 if cuts else 0
            for size in F2_SIZES:
                for pos in F2_POSITIONS:
                    k = mid if pos == "mid" else 0
                    pre = prefix + h_fix + [t for c in p.chunks[:k] for t in c]
                    b_old, b_new = blocks[size]
                    post = p.chunks[k:]
                    items.append({"prefix": prefix, "pre": pre, "b_old": b_old, "b_new": b_new, "post": post,
                                  "suffix": p.suffix,
                                  "meta": {**p.meta, "condition": f"{pos}{size}", "size": size, "position": pos,
                                           "longbench_index": i, "timed": qi < n_time, "blocks_clean": all_clean,
                                           "exact_passage_tokens": sum(lens[:k]),
                                           "ctx_tokens_total": len(pre) - len(prefix) + len(b_new) + sum(lens[k:])}})
    return items
