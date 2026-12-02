"""Items for Experiment F (the boundary of stale reuse) and Experiment G (probes).

F items are dicts {pre, b_old, b_new, post, suffix, meta}: call 1 is
[pre][b_old][post][suffix], call 2 swaps in b_new (``boundary.run_edit_item``). F3 items
carry seven headers instead. G items are equal-token-count edits. Everything is
deterministic (seeded by the item id), so shards and reruns see the same items, and the
first items of a larger n are the items of a smaller one.
"""

from __future__ import annotations

import random
import re

from .data import HOTPOT_REPO, _hub, _para, contains_words, load_longbench
from .data_new import FIRST, LAST, WEEKDAYS, c1_header, load_graph
from .methods import C_HEAD
from .metrics import normalize_answer
from .prompts import QA_HEAD, QA_TAIL, enc, template_halves

# ----------------------------------------------------------------------------
# F1: edits the later text depends on
# ----------------------------------------------------------------------------

F1_FAMILIES = ["alias", "unit", "coref"]
F1_OPTIONAL = ["rule"]   # threshold rule: the 0.5B model ignores it (0/20 valid pairs); not in the default run
F_HEAD = (
    "Answer the question based on the given passages and on the note that comes before them. "
    "Only give me the answer and do not output any other words.\n\nThe note comes first, then the passages.\n\n"
)
F_TAIL = (
    "\nAnswer the question based on the given passages and on the note that comes before them. "
    "Only give me the answer and do not output any other words.\n\nQuestion: {q}\nAnswer:"
)
ALIASES = ["Project Falcon", "Project Lantern", "Project Osprey", "Project Juniper", "Project Marlin",
           "Project Cobalt", "Project Sorrel", "Project Tundra", "Project Heron", "Project Quartz"]
COMPANIES = ["Brightwater Supplies", "Northgate Tooling", "Halden Freight", "Corvane Logistics", "Pellworth Dairy",
             "Stanmoor Glass", "Ardley Paper", "Kestrel Marine", "Wexcombe Textiles", "Dunmore Electrical"]
CITIES = ["Lisbon", "Tallinn", "Nairobi", "Osaka", "Montevideo", "Reykjavik", "Hanoi", "Calgary", "Tbilisi",
          "Valparaiso", "Ljubljana", "Windhoek"]

ALIAS_NOTE = 'Note: in these passages, the code name "{alias}" refers to {entity}.\n\n'
ALIAS_FACT = " The archive shelf number of {entity} is {code}."
ALIAS_MEMO = ("Memo\n{alias} is due for review this week. The archive shelf number of {alias} has to be copied "
              "onto the cover sheet.\n\n")
ALIAS_Q = "What is the archive shelf number of {alias}?"
RULE_NOTE = ('Note: in these passages, an invoice above {n} dollars counts as "large" and any other invoice counts '
             'as "small".\n\n')
RULE_PASSAGE = "Invoice record\nThe invoice from {company} was for {amount} dollars.\n\n"
RULE_Q = "Is the invoice from {company} large or small? Answer with one word, large or small."
UNIT_NOTE = ("Note: in these passages, every invoice lists two amounts. The amount that counts is the one in "
             "{unit}.\n\n")
UNIT_PASSAGE = "Invoice record\nThe invoice from {company} was for {a} euros, which is {b} dollars.\n\n"
UNIT_Q = "How much was the invoice from {company}, in the currency that counts? Give the number only."
COREF_GAPS = (0, 1, 3)   # real paragraphs between the staff note and the travel log, cycling by item
COREF_NOTE = "Staff note\nThis quarter's team lead is {name}.\n\n"
COREF_LOG = "Travel log\nOn {weekday} the team lead named in the staff note above flew to {city}.\n\n"
COREF_Q = "Which person flew to {city} on {weekday}? Answer with the full name only."

_TITLE_OK = re.compile(r"[A-Za-z][A-Za-z0-9 .'\-]{2,40}")


def _hotpot_rows(seed: str):
    import pandas as pd

    df = pd.read_parquet(_hub(HOTPOT_REPO, "distractor/validation-00000-of-00001.parquet"))
    rows = df.to_dict("records")
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    return rows, order


def _spans(chunks, idxs):
    """Token (start, end) offsets of the chunks ``idxs`` inside the concatenation."""
    out, s = [], 0
    for i, c in enumerate(chunks):
        if i in idxs:
            out.append((s, s + len(c)))
        s += len(c)
    return out


def load_f1(tok, n_per_family=100, max_par=10, max_ctx=2000, seed=0, families=None):
    """F1 items, families cycling alias, unit, coref (see ``analyze_fg`` for the design).
    Real text: the paragraphs of one HotpotQA-distractor question (at most ``max_par``,
    in the dataset's order), one chunk per paragraph. Synthetic text: the note, the fact
    sentences, the memo / invoice / staff note / travel log. Every checked value (shelf
    numbers, names, city, company, code name) is absent from the real text."""
    rows, order = _hotpot_rows(f"f1-{seed}")
    head, tail = template_halves(tok)
    families = list(families or F1_FAMILIES)
    items, count = [], {f: 0 for f in families}
    for ri in order:
        if len(items) >= n_per_family * len(families):
            break
        fam = families[len(items) % len(families)]
        r = rows[ri]
        titles = list(r["context"]["title"])[:max_par]
        if len(titles) < 5 or len(set(titles)) != len(titles):
            continue
        bodies = ["".join(s).strip() for s in list(r["context"]["sentences"])[:max_par]]
        if not all(bodies):
            continue
        real = normalize_answer(" ".join(titles + bodies))
        absent = lambda v: not contains_words(real, normalize_answer(v))
        rng = random.Random(f"f1-{seed}-{r['id']}")
        i = count[fam]
        paras = [f"{t}\n{b}\n\n" for t, b in zip(titles, bodies)]
        meta = {"dataset": "hotpot_distractor", "id": r["id"], "family": fam, "index": i}
        if fam == "alias":
            ok = [j for j, t in enumerate(titles) if _TITLE_OK.fullmatch(t) and len(t.split()) <= 5]
            ok = [j for j in ok if not any(j != k and titles[j].lower() in titles[k].lower() for k in range(len(titles)))]
            alias = next((a for a in rng.sample(ALIASES, len(ALIASES)) if absent(a) and absent(a.split()[1])), None)
            if len(ok) < 2 or alias is None:
                continue
            x, y = rng.sample(ok, 2)
            codes = []
            while len(codes) < 2:
                c = str(rng.randrange(10000, 100000))
                if absent(c) and c not in codes:
                    codes.append(c)
            for j, c in ((x, codes[0]), (y, codes[1])):
                paras[j] = f"{titles[j]}\n{bodies[j]}{ALIAS_FACT.format(entity=titles[j], code=c)}\n\n"
            paras.append(ALIAS_MEMO.format(alias=alias))
            chunks = [enc(tok, p) for p in paras]
            pre = enc(tok, head + F_HEAD)
            b_old = enc(tok, ALIAS_NOTE.format(alias=alias, entity=titles[x]))
            b_new = enc(tok, ALIAS_NOTE.format(alias=alias, entity=titles[y]))
            q = ALIAS_Q.format(alias=alias)
            suffix = enc(tok, F_TAIL.format(q=q) + tail)
            post = chunks
            meta.update({"alias": alias, "entity_old": titles[x], "entity_new": titles[y], "value_old": codes[0],
                         "value_new": codes[1], "old_first": x < y, "direction": "old first" if x < y else "new first",
                         "dep_spans": _spans(chunks, {x, y, len(chunks) - 1}),
                         "memo_span": _spans(chunks, {len(chunks) - 1})[0]})
        elif fam == "rule":
            company = next((c for c in rng.sample(COMPANIES, len(COMPANIES)) if absent(c)), None)
            if company is None:
                continue
            amount = rng.randrange(200, 800) * 10                    # 2000 .. 7990
            lo = max(100, (amount // 10) // 100 * 100)               # about a tenth of it
            hi = lo * 100                                            # about ten times it
            at = rng.randrange(1, len(paras) + 1)
            paras.insert(at, RULE_PASSAGE.format(company=company, amount=amount))
            chunks = [enc(tok, p) for p in paras]
            to_small = i % 2 == 0                                    # even: large -> small
            n_old, n_new = (lo, hi) if to_small else (hi, lo)
            pre = enc(tok, head + F_HEAD)
            b_old, b_new = enc(tok, RULE_NOTE.format(n=n_old)), enc(tok, RULE_NOTE.format(n=n_new))
            q = RULE_Q.format(company=company)
            suffix = enc(tok, F_TAIL.format(q=q) + tail)
            post = chunks
            meta.update({"company": company, "amount": amount, "threshold_low": lo, "threshold_high": hi,
                         "value_old": "large" if to_small else "small", "value_new": "small" if to_small else "large",
                         "direction": "large->small" if to_small else "small->large",
                         "dep_spans": _spans(chunks, {at})})
        elif fam == "unit":
            company = next((c for c in rng.sample(COMPANIES, len(COMPANIES)) if absent(c)), None)
            amounts = []
            while len(amounts) < 2:
                a = str(rng.randrange(1000, 10000))
                if absent(a) and a not in amounts:
                    amounts.append(a)
            if company is None:
                continue
            at = rng.randrange(1, len(paras) + 1)
            paras.insert(at, UNIT_PASSAGE.format(company=company, a=amounts[0], b=amounts[1]))
            chunks = [enc(tok, p) for p in paras]
            to_dollars = i % 2 == 0                                  # even: euros -> dollars (first -> second amount)
            u_old, u_new = ("euros", "dollars") if to_dollars else ("dollars", "euros")
            pre = enc(tok, head + F_HEAD)
            b_old, b_new = enc(tok, UNIT_NOTE.format(unit=u_old)), enc(tok, UNIT_NOTE.format(unit=u_new))
            q = UNIT_Q.format(company=company)
            suffix = enc(tok, F_TAIL.format(q=q) + tail)
            post = chunks
            meta.update({"company": company, "euros": amounts[0], "dollars": amounts[1],
                         "value_old": amounts[0 if to_dollars else 1], "value_new": amounts[1 if to_dollars else 0],
                         "direction": f"{u_old}->{u_new}", "dep_spans": _spans(chunks, {at})})
        else:
            assert fam == "coref", fam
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
            gap = COREF_GAPS[i % len(COREF_GAPS)]
            e = rng.randrange(0, 2)                                  # 0 or 1 real paragraphs before the staff note
            lg = min(e + gap, len(paras))
            old_n, new_n = (" ".join(n) for n in names)
            before, between, after = paras[:e], paras[e:lg], paras[lg:]
            post_txt = between + [COREF_LOG.format(city=city, weekday=weekday)] + after
            prefix = enc(tok, head + QA_HEAD)
            pre = prefix + [t for p in before for t in enc(tok, p)]
            b_old, b_new = enc(tok, COREF_NOTE.format(name=old_n)), enc(tok, COREF_NOTE.format(name=new_n))
            post = [enc(tok, p) for p in post_txt]
            q = COREF_Q.format(city=city, weekday=weekday)
            suffix = enc(tok, QA_TAIL.format(q=q) + tail)
            meta.update({"city": city, "weekday": weekday, "value_old": old_n, "value_new": new_n,
                         "direction": f"gap {lg - e}", "passages_before": e, "passages_between": lg - e,
                         "dep_spans": _spans(post, {len(between)})})
        prefix_len = len(enc(tok, head + (QA_HEAD if fam == "coref" else F_HEAD)))
        n_ctx = len(pre) + len(b_new) + sum(len(c) for c in post)
        if n_ctx - prefix_len > max_ctx:
            continue
        meta.update({"question": q, "block_old": tok.decode(b_old), "block_new": tok.decode(b_new),
                     "ctx_tokens": n_ctx - prefix_len, "n_passages": len(post)})
        items.append({"prefix": pre[:prefix_len], "pre": pre, "b_old": b_old, "b_new": b_new, "post": post,
                      "suffix": suffix, "meta": meta})
        count[fam] += 1
    return items


# ----------------------------------------------------------------------------
# F2: edit size x position on C1's setting; F3: chains
# ----------------------------------------------------------------------------

F2_SIZES = (30, 200, 800)
F2_POSITIONS = ("front", "mid")
F2_CONDITIONS = [f"{p}{s}" for s in F2_SIZES for p in F2_POSITIONS]
F2_BLOCK_LABEL = "Additional passage:\n"
F3_DEPTHS = (1, 3, 6)
F_DATASETS = ("hotpotqa", "2wikimqa")


def _donor_block(tok, donors, size: int):
    """``size`` tokens of running text from other questions' passages (the donors, in
    order, as many as needed), as one extra passage: 'Additional passage:\\n<text>\\n'."""
    flat = []
    for d in donors:
        flat += [t for c in d.chunks for t in c]
        if len(flat) >= size + 64:
            break
    text = re.sub(r"Passage \d+:\n", "", tok.decode(flat[: size + 64]))
    ids = enc(tok, F2_BLOCK_LABEL + text)
    nl = enc(tok, "\n")
    return ids[: size - len(nl)] + nl


def _c1_rng(seed, meta):
    return random.Random(f"c1-{seed}-{meta['dataset']}-{meta['id']}")     # data_new.load_c1's seed


def load_f2(tok, n_per=25, max_ctx=6000, seed=0):
    """Six items per LongBench question (the first ``n_per`` of hotpotqa and 2wikimqa,
    as C1): F2_CONDITIONS. See ``analyze_fg``. Donor paragraphs come from the questions
    7 and 13 places further in the same dataset (the next ones if a donor block contains
    a gold answer); they do not depend on ``n_per``."""
    head, _ = template_halves(tok)
    prefix = enc(tok, head + C_HEAD)
    items = []
    for ds in F_DATASETS:
        every = load_longbench(tok, datasets=(ds,), n_per=200, max_ctx_tokens=max_ctx)
        for i, p in enumerate(every[:n_per]):
            rng = _c1_rng(seed, p.meta)
            h_old = c1_header(rng)
            h_new = c1_header(rng)
            while h_new == h_old:
                h_new = c1_header(rng)
            r2 = random.Random(f"f2-{seed}-{ds}-{p.meta['id']}")
            m_old, m_new = c1_header(r2), c1_header(r2)
            while m_new == m_old:
                m_new = c1_header(r2)
            gold = [normalize_answer(a) for a in p.meta["answers"]]
            clean = lambda ids: p.meta["yes_no"] or not any(
                contains_words(normalize_answer(tok.decode(ids)), g) for g in gold)
            blocks, all_clean = {}, True
            n_all = len(every)
            offsets = [o for k in range(40) for o in (7 + k, 13 + k)]      # +7 and +13 first
            for size in F2_SIZES[1:]:
                got = []
                for strict in (True, False):                               # give up on "clean" rather than loop
                    for o in offsets:
                        donors = [every[(i + o + x) % n_all] for x in range(4)]
                        if any(d is p for d in donors):
                            continue
                        b = _donor_block(tok, donors, size)
                        if (clean(b) or not strict) and b not in got:
                            got.append(b)
                        if len(got) == 2:
                            break
                    if len(got) == 2:
                        break
                    all_clean = False
                blocks[size] = got
            blocks[30] = [enc(tok, m_old), enc(tok, m_new)]
            lens = [len(c) for c in p.chunks]
            total, acc, cuts = sum(lens), 0, []
            for n in lens[:-1]:
                acc += n
                cuts.append(acc)
            mid = min(range(len(cuts)), key=lambda k: abs(cuts[k] - total / 2)) + 1 if cuts else 0
            h_fix = enc(tok, h_old)
            for size in F2_SIZES:
                for pos in F2_POSITIONS:
                    if size == 30 and pos == "front":
                        pre, (b_old, b_new) = prefix, (enc(tok, h_old), enc(tok, h_new))
                        post = p.chunks
                    else:
                        k = mid if pos == "mid" else 0
                        pre = prefix + h_fix + [t for c in p.chunks[:k] for t in c]
                        b_old, b_new = blocks[size]
                        post = p.chunks[k:]
                    exact = sum(lens[:mid]) if pos == "mid" else 0
                    items.append({"prefix": prefix, "pre": pre, "b_old": b_old, "b_new": b_new, "post": post,
                                  "suffix": p.suffix,
                                  "meta": {**p.meta, "condition": f"{pos}{size}", "size": size, "position": pos,
                                           "exact_passage_tokens": exact, "passages_before": mid if pos == "mid" else 0,
                                           "header_fixed": None if (size == 30 and pos == "front") else h_old,
                                           "blocks_clean": all_clean}})
    return items


def load_f3(tok, n_per=25, max_ctx=6000, seed=0, depth=max(F3_DEPTHS)):
    """C1's items with ``depth + 1`` headers H0..H6; H0 and H1 are C1's own pair (same
    seed), every header differs from the one before it."""
    head, _ = template_halves(tok)
    prefix = enc(tok, head + C_HEAD)
    items = []
    for p in load_longbench(tok, datasets=F_DATASETS, n_per=n_per, max_ctx_tokens=max_ctx):
        rng = _c1_rng(seed, p.meta)
        hs = [c1_header(rng)]
        while len(hs) < depth + 1:
            h = c1_header(rng)
            if h != hs[-1]:
                hs.append(h)
        items.append({"prefix": prefix, "headers": [enc(tok, h) for h in hs], "chunks": p.chunks, "suffix": p.suffix,
                      "meta": {**p.meta, "headers_text": hs}})
    return items


# ----------------------------------------------------------------------------
# G: equal-token-count edits on HotpotQA-distractor prompts
# ----------------------------------------------------------------------------

G_KINDS = ("header", "entity")


def _title_pool(tok, seed):
    rows, order = _hotpot_rows(f"g-titles-{seed}")
    out, seen = [], set()
    for ri in order[:400]:
        for t in rows[ri]["context"]["title"]:
            if t not in seen and _TITLE_OK.fullmatch(t):
                seen.add(t)
                out.append(t)
    return out


def load_g(tok, n=24, n_cal=24, seed=0):
    """``n`` test prompts (the first ``n`` graph items of E) followed by ``n_cal``
    calibration prompts (the next ones); each a dict with, per edit kind, an equal-length
    contiguous edit {pre, b_old, b_new, post (flat tokens), first, n_changed} or None:

    header  [C instruction][header][passages]: request id and date redrawn until the
            token count is the same.
    entity  the header stays; inside the EARLIER supporting paragraph its title is
            replaced everywhere by a title of another question such that the paragraph
            keeps its token count. block = first..last changed token.
    ``suffix`` is the question; ``role`` is 'test' or 'cal'."""
    head, tail = template_halves(tok)
    prefix = enc(tok, head + C_HEAD)
    pool = _title_pool(tok, seed)
    out = []
    for gi, p in enumerate(load_graph(tok, n=n + n_cal)):
        m = p.meta
        rng = random.Random(f"g-{seed}-{m['id']}")
        h_old = enc(tok, c1_header(rng))
        h_new = None
        for _ in range(500):
            h = enc(tok, c1_header(rng))
            if len(h) == len(h_old) and h != h_old:
                h_new = h
                break
        flat = [t for c in p.chunks for t in c]
        edits = {"header": None, "entity": None}
        if h_new is not None:
            edits["header"] = {"pre": prefix, "b_old": h_old, "b_new": h_new, "post": flat}
        g0 = m["gold"][0]
        text = tok.decode(p.chunks[g0])
        title = text.split("\n", 1)[0]
        later = sum(len(c) for c in p.chunks[: m["gold"][1]]), sum(len(c) for c in p.chunks[: m["gold"][1] + 1])
        if title and text.count(title) >= 1:
            whole = tok.decode(flat)
            cands = [t for t in pool if t != title and t not in whole]
            rng.shuffle(cands)
            for t in cands[:400]:
                new_ids = enc(tok, text.replace(title, t))
                if len(new_ids) != len(p.chunks[g0]):
                    continue
                diff = [i for i, (a, b) in enumerate(zip(p.chunks[g0], new_ids)) if a != b]
                if not diff:
                    continue
                s0 = sum(len(c) for c in p.chunks[:g0])
                a, b = s0 + diff[0], s0 + diff[-1] + 1
                new_flat = flat[:s0] + new_ids + flat[s0 + len(new_ids):]
                edits["entity"] = {"pre": prefix + h_old + flat[:a], "b_old": flat[a:b], "b_new": new_flat[a:b],
                                   "post": flat[b:], "title_old": title, "title_new": t,
                                   "dep_span": (later[0] - b, later[1] - b)}
                break
        for e in edits.values():
            if e is not None:
                e["first"] = len(e["pre"])
                e["n_changed"] = sum(x != y for x, y in zip(e["b_old"], e["b_new"]))
        out.append({"role": "test" if gi < n else "cal", "index": gi, "prefix": prefix, "header": h_old,
                    "chunks": p.chunks, "suffix": enc(tok, QA_TAIL.format(q=m["question"]) + tail), "edits": edits,
                    "meta": {k: m[k] for k in ("dataset", "id", "question", "answers", "type", "gold", "n_passages",
                                               "ctx_tokens", "yes_no", "answer_in_context")}})
    return out
