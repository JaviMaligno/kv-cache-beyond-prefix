"""Pre-registered analysis of Experiment I: two controls asked for by the external review
of 2026-12-03, so that the boundary of stale reuse rests on a mechanism and not on one
construction. Called from ``kvreuse.analyze`` when I shards are present.

STATUS (2026-12-03). Written and committed BEFORE any arm of I ran on any model (the
exactness tests were committed first; ``kvreuse.mechanism`` and ``kvreuse.data_i`` did
not exist). Written AFTER, and because of, the following, all on Qwen2.5-3B, fp16:

    F1 (valid pairs only): stale gives the OLD answer on 90/91 alias and 90/98 unit
    pairs; stale_blend15 removes it in 23 pairs and introduces it in 1 (158/189 left),
    almost all in the unit family and in one direction (euros -> dollars 40 -> 24 of
    48; dollars -> euros 50 -> 46 of 50); the blend selection does not concentrate on
    the dependent passages (their share of the selected tokens = their share of the
    context). coref, the only family where the old value leaves the text: 0/43, but
    only 43 % of it was valid and its new value can be read off the note directly.
    F2: stale after a 30-token template edit is identical to full (45/45 at front and
    mid); after 200 / 800 tokens of replaced prose F1 - full is -0.063 [-0.152, +0.022]
    / -0.082 [-0.167, -0.016] at the front and +0.039 [-0.011, +0.111] / +0.003
    [0, +0.010] in the middle; the true OLD prompt differs from the true new one about
    as often as stale does. Size, text type and amount reused were confounded there.
    A: exact prefix reuse through a two-call path reproduced full's text on 331/337
    items (KL 0.0001): the only yardstick so far for the numerical floor.
The reviewer's reading, which I1 tests: in F1 both candidate numbers stay in the
passages, so what persists is the old SELECTION between them; where it is stored is
not known. Expectations are the reviewer's and the author's, not results.

I1, mechanism of the stale answer. 100 FRESH items per family (HotpotQA-distractor
  questions taken from the opposite end of F1's shuffled order: no question is shared
  with F1 or with its 3B pilot), 10 real paragraphs. Families:
  alias    F1's construction (a note binds a code name to X or Y; each of the two
           paragraphs ends with a shelf-number sentence; a memo uses the code name).
           Counterbalanced: the OLD entity's paragraph comes first in half the items.
  unit     F1's construction (a note says which currency counts; one invoice sentence
           with both amounts). Counterbalanced 2 x 2: which currency the sentence states
           first, and which one the old note chose.
  removed  NEW, replaces F1's coref: a note before the passages names the duty officer
           ("the duty officer for these passages is X"); one inserted passage refers to
           the role without the name ("The duty officer signed the log on W and left
           for C"); the question asks who the duty officer who signed the log is. ONE
           hop from the question to the note; the old name is nowhere in call 2's text.
           The log passage is early in half the items and last in the other half.
           Known weakness, said now: like coref, the new name can be read off the fresh
           note without the passage. The family measures whether a removed value can
           come out of stale K/V at all, not a dependency of the answer on them.
  Arms, all answering the same question:
  note_only           true computation of [prefix][new note][question], no passages
  passages_only       true computation of [prefix][passages][question], no note
  full, old           the two true computations (new note; call 1's cache, old note)
  stale               passages reused from call 1
  stale_blend15       + CacheBlend-lite, 15 % of the reused tokens
  stale_target        + full recompute of exactly the TARGET spans: the sentences that
                      hold the candidate facts (alias: the two shelf-number sentences;
                      unit: the invoice sentence; removed: the log sentence). Their token
                      share is reported; it is of the order of 1-3 %.
  stale_target_other  + full recompute of the SAME NUMBER of tokens, contiguous runs
                      drawn at random inside real paragraphs that hold no fact (and are
                      not the memo): the control for "any small repair".
  VALIDITY as in F1: full answers NEW and old answers OLD (strict label). Usable family:
  at least 50 % valid pairs. Sanity of the construction, reported per family on ALL
  items: note_only must NOT produce either number in alias / unit (it has no passages)
  and passages_only must not follow the note it does not have: its split between the
  two candidates by position (first / second fact) is the model's prior, and with the
  counterbalancing it should be near 50 % old.
  PRIMARY, per usable family and pooled: old-answer rate (old or both) among valid
  pairs for stale, stale_blend15, stale_target, stale_target_other (Wilson 95 %), F1's
  bands (upper bound < 5 %: no practical leak; lower bound > 5 %: leaks).
  PAIRED CONTRASTS (exact McNemar on the old-answer indicator, valid pairs; the first
  is primary, the others Holm-corrected among themselves): stale_target vs
  stale_target_other; stale_target vs stale; stale_target_other vs stale; stale_blend15
  vs stale; stale_target vs stale_blend15. Both discordant cells are printed with what
  they mean (removed by the first arm / introduced by it).
  READING, fixed now: "the old choice lives in the K/V of the fact spans" iff stale is
  in the "leaks" band, stale_target is in the "no practical leak" band and the primary
  contrast has p < 0.05 with stale_target_other still leaking. If stale_target leaves
  more than half of stale's old answers, the old choice is NOT (only) there: for alias
  the memo and the question's own reading of stale passages remain, and that is how it
  will be written. If stale_target_other also removes them, the effect is unspecific.
  Split by counterbalancing cell (descriptive). Replication check, descriptive: stale's
  rate against F1's 90/91 and 90/98 (other questions, same construction).

I2, size x position with the text type held constant. 100 FRESH questions: items 150-199
  of LongBench hotpotqa and of 2wikimqa (C, D, F and H used items below 150; A used all
  200), A's truncation, C's instruction and a FIXED C1 header. The edited block is
  always an extra passage of prose cut from other questions' passages ("Additional
  passage:" + text, exactly 30 / 200 / 800 tokens), replaced by another one of the same
  size; neither contains the gold answer. Placed before all passages (front) or at the
  passage boundary nearest the middle (mid). Arms:
  full          true computation of the new prompt, one call
  old           call 1's cache (yardstick: how far the two true prompts are apart)
  stale         everything after the block reused from call 1
  prefix_only   today's behaviour: the exact common prefix of call 1 is reused and
                everything from the edit on is recomputed. Exact; cost = that share.
  split_same    the SAME new prompt prefilled in two calls split at the edit point,
                nothing reused: the numerical floor of a two-call path.
  Per condition (primary subset pooled over the two datasets; all items next to it),
  each arm against full on the same item: F1 difference with a paired bootstrap CI and
  C1's rule (inside [-0.03, +0.03]); same-text rate; KL(full || arm) on the first token;
  the share of context tokens recomputed. Wall time of the context build (median of 3
  warm repeats, on the first ``n_time`` questions of each dataset only; one run on the
  others) and its ratio to full's: a research implementation in Python on a T4, NOT a
  serving number; it is there because token share alone hides cache assembly.
  READING, fixed now. Floor: split_same and prefix_only are expected inside the margin
  with same-text near 1; if they are not, no difference of that size can be attributed
  to staleness, and stale is then read against THEM (paired F1 difference stale -
  prefix_only, same CI rule). Boundary on the size axis, with text type constant: the
  smallest size at which stale's CI leaves the margin (against full and against
  prefix_only), separately for front and mid; if none does, that is the result. With
  about 80 primary items per cell the CI half-width is roughly 0.02-0.05.
  Contrasts (paired, descriptive): KL of stale, 800 - 30 at each position and front -
  mid at each size.
"""

from __future__ import annotations

import numpy as np

from . import analyze as AN
from . import analyze_fg as FG

I1_STALE = ["stale", "stale_blend15", "stale_target", "stale_target_other"]
I1_CONTRASTS = [("stale_target", "stale_target_other"), ("stale_target", "stale"), ("stale_target_other", "stale"),
                ("stale_blend15", "stale"), ("stale_target", "stale_blend15")]


def _i1_group(items, field="label"):
    n = len(items)
    counts = lambda arm, its: {l: [it["arms"][arm][field] for it in its].count(l) for l in ("new", "old", "both", "neither")}
    valid = [it for it in items if it["arms"]["full"][field] == "new" and it["arms"]["old"][field] == "old"]
    nv = len(valid)
    e = {"n": n, "n_valid": nv, "usable": bool(n) and nv / n >= FG.USABLE_SHARE,
         "target_share": float(np.mean([it["target_share"] for it in items])),
         "all": {a: counts(a, items) for a in ("note_only", "passages_only", "full", "old")}, "arms": {}, "contrasts": {}}
    first_old = [it for it in items if it["order"].startswith("old first")]
    if first_old or any(it["order"].startswith("new first") for it in items):
        po = [it["arms"]["passages_only"][field] for it in items]
        fo = [it["arms"]["passages_only"][field] == ("old" if it["order"].startswith("old first") else "new")
              for it in items if it["arms"]["passages_only"][field] in ("old", "new")]
        e["passages_only_prior"] = {"old": AN.wilson(po.count("old"), n), "new": AN.wilson(po.count("new"), n),
                                    "first_fact": AN.wilson(int(sum(fo)), len(fo))}
    old = lambda arm: [it["arms"][arm][field] in ("old", "both") for it in valid]
    for arm in I1_STALE:
        c = counts(arm, valid)
        a = {"counts_valid": c, "old_answer": AN.wilson(c["old"] + c["both"], nv), "new": AN.wilson(c["new"], nv),
             "neither": AN.wilson(c["neither"], nv),
             "kl_full": float(np.mean([it["arms"][arm]["kl_full"] for it in items])),
             "same_text": float(np.mean([it["arms"][arm]["same_text"] for it in items])),
             "frac_recomputed": float(np.mean([it["arms"][arm]["frac_recomputed"] for it in items]))}
        a["band"] = FG.band(a["old_answer"])
        e["arms"][arm] = a
    ps = {}
    for a, b in I1_CONTRASTS:
        # mcnemar_p(x, y) returns (p, y only, x only): x = arm b (the reference), y = arm a
        p, only_a, only_b = AN.mcnemar_p(old(b), old(a)) if valid else (float("nan"), 0, 0)
        key = f"{a} vs {b}"
        e["contrasts"][key] = {"mcnemar_p": p, "old_only_in_ref": only_b, "old_only_in_arm": only_a,
                               "primary": (a, b) == I1_CONTRASTS[0]}
        if (a, b) != I1_CONTRASTS[0]:
            ps[key] = p
    for key, p in AN.holm(ps).items():
        e["contrasts"][key]["p_holm"] = p
    st, tg, ot = (e["arms"][x] for x in ("stale", "stale_target", "stale_target_other"))
    k_st, k_tg = st["old_answer"]["k"], tg["old_answer"]["k"]
    prim = e["contrasts"]["stale_target vs stale_target_other"]
    e["reading"] = {
        "lives_in_fact_spans": bool(st["band"] == "leaks" and tg["band"] == "no practical leak"
                                    and prim["mcnemar_p"] < 0.05 and ot["band"] == "leaks"),
        "target_leaves_more_than_half": bool(k_st > 0 and k_tg > k_st / 2),
        "unspecific": bool(st["band"] == "leaks" and ot["band"] == "no practical leak")}
    return e


def analyze_i1(rows):
    out, groups = {}, {}
    for r in rows:
        groups.setdefault(r["family"], []).append(r)
        groups.setdefault(f"{r['family']}: {r['order']}", []).append(r)
    for name, items in sorted(groups.items()):
        out[name] = _i1_group(items)
    fams = sorted({r["family"] for r in rows})
    usable = [f for f in fams if out[f]["usable"]]
    out["pooled (usable families)"] = _i1_group([r for r in rows if r["family"] in usable]) if usable else {"n": 0}
    out["_families"] = {"all": fams, "usable": usable}
    rm = [r for r in rows if r["family"] == "removed"]
    if rm:
        out["removed [lenient: any name token]"] = _i1_group(rm, "label_lenient")
    return out


def analyze_i2(rows):
    from .data_i import I2_CONDITIONS

    out = {}
    for subset in ("primary", "all"):
        res, by = {}, {}
        for r in rows:
            if subset == "all" or AN._primary(r):
                by.setdefault(r["condition"], []).append(r)
        for cond in I2_CONDITIONS:
            items = by.get(cond)
            if not items:
                continue
            idx = AN._idx(len(items))
            g = lambda a, f: np.array([float(it["arms"][a][f]) for it in items])
            arms = {}
            for arm in items[0]["arms"]:
                if arm == "full":
                    continue
                d = g(arm, "f1") - g("full", "f1")
                e = {"f1": float(g(arm, "f1").mean()), "vs_full": {**AN.boot_mean(d, idx), "wilcoxon_p": AN.wilcoxon_p(d)},
                     "same_text": AN.boot_mean(g(arm, "same_text"), idx), "kl_full": AN.boot_mean(g(arm, "kl_full"), idx),
                     "recomp_ctx_share": float(g(arm, "recomp_ctx_share").mean()),
                     "t_ctx_once": float(np.median(g(arm, "t_ctx")))}
                e["vs_full"]["within_margin"] = bool(e["vs_full"]["lo"] >= -AN.F1_MARGIN and e["vs_full"]["hi"] <= AN.F1_MARGIN)
                if arm == "stale":
                    d2 = g("stale", "f1") - g("prefix_only", "f1")
                    e["vs_prefix_only"] = {**AN.boot_mean(d2, idx), "wilcoxon_p": AN.wilcoxon_p(d2)}
                    e["vs_prefix_only"]["within_margin"] = bool(e["vs_prefix_only"]["lo"] >= -AN.F1_MARGIN
                                                                and e["vs_prefix_only"]["hi"] <= AN.F1_MARGIN)
                    e["vdist_mean"] = float(np.mean([np.mean(it["arms"]["stale"]["vdist"]) for it in items]))
                arms[arm] = e
            timed = [it for it in items if "t_ctx_median" in it["arms"]["full"]]
            tm = {}
            for arm in ("full", "stale", "prefix_only", "split_same"):
                if timed:
                    t = np.array([it["arms"][arm]["t_ctx_median"] for it in timed])
                    f = np.array([it["arms"]["full"]["t_ctx_median"] for it in timed])
                    tm[arm] = {"median_s": float(np.median(t)), "ratio_to_full": float(np.median(t / f)), "n": len(timed)}
            res[cond] = {"n": len(items), "f1_full": float(g("full", "f1").mean()),
                         "block_tokens": float(np.mean([r["n_block_new"] for r in items])),
                         "stale_tokens": float(np.mean([r["stale_tokens"] for r in items])),
                         "exact_passage_tokens": float(np.mean([r["exact_passage_tokens"] for r in items])),
                         "arms": arms, "timing": tm}
        kl = lambda r: float(r["arms"]["stale"]["kl_full"])
        con = {}
        for a, b in [("front800", "front30"), ("mid800", "mid30"), ("front30", "mid30"), ("front200", "mid200"),
                     ("front800", "mid800")]:
            if a in by and b in by:
                con[f"{a} - {b}"] = FG._contrast(by[a], by[b], kl)
        res["_contrasts_kl"] = con
        res["_floor_ok"] = {c: bool(res[c]["arms"]["split_same"]["vs_full"]["within_margin"]
                                    and res[c]["arms"]["prefix_only"]["vs_full"]["within_margin"])
                            for c in I2_CONDITIONS if c in res}
        res["_stale_outside_margin"] = [c for c in I2_CONDITIONS if c in res
                                        and not res[c]["arms"]["stale"]["vs_full"]["within_margin"]]
        out[subset] = res
    return out


def analyze_i(rows):
    by = {}
    for r in rows:
        by.setdefault(r["part"], []).append(r)
    return {"I1": analyze_i1(by["I1"]) if by.get("I1") else {}, "I2": analyze_i2(by["I2"]) if by.get("I2") else {}}


def report_i(res):
    r = res.get("I")
    if not r:
        return
    ci, w = AN._ci, AN._w
    i1 = r.get("I1", {})
    if i1:
        fam = i1["_families"]
        print(f"\n== I1 mechanism of the stale answer: usable families {fam['usable']} of {fam['all']} "
              f"(usable = at least {FG.USABLE_SHARE:.0%} valid pairs) ==")
        for name, d in i1.items():
            if name.startswith("_") or not d.get("n"):
                continue
            if ": " in name and " [" not in name:
                print(f"   split {name}: n={d['n']}, valid {d['n_valid']}; old answer among them: "
                      + ", ".join(f"{a} {x['old_answer']['k']}/{x['old_answer']['n']}" for a, x in d["arms"].items()))
                continue
            print(f"\n-- I1 {name}: n={d['n']}, valid pairs {d['n_valid']}"
                  + ("" if d["usable"] else "  ** UNUSABLE on this model **")
                  + f"; target spans = {d['target_share']:.3f} of the reused tokens")
            for a, c in d["all"].items():
                print(f"   {a:14s} all items: {c}")
            if "passages_only_prior" in d:
                p = d["passages_only_prior"]
                print(f"   passages_only (no note): old {w(p['old'])}, new {w(p['new'])}; it picks the FIRST fact in "
                      f"{w(p['first_fact'])} of its old/new answers")
            for arm, a in d["arms"].items():
                print(f"   {arm:19s} among valid pairs: OLD answer {w(a['old_answer'])} -> {a['band']}; new "
                      f"{a['new']['rate']:.3f}, neither {a['neither']['rate']:.3f} | all items: KL {a['kl_full']:.4f}, "
                      f"same text {a['same_text']:.3f}, recomputed {a['frac_recomputed']:.3f}")
            for key, c in d["contrasts"].items():
                a, b = key.split(" vs ")
                tag = "PRIMARY" if c["primary"] else f"Holm p {c.get('p_holm', float('nan')):.3f}"
                print(f"   {key:36s} McNemar p {c['mcnemar_p']:.4f}: old answer only with {b} (removed by {a}) "
                      f"{c['old_only_in_ref']}, only with {a} (introduced) {c['old_only_in_arm']}  [{tag}]")
            rd = d["reading"]
            print(f"   reading: the old choice lives in the fact spans' K/V: {rd['lives_in_fact_spans']}; the targeted "
                  f"repair leaves more than half of stale's old answers: {rd['target_leaves_more_than_half']}; the "
                  f"control repair removes them too (unspecific): {rd['unspecific']}")
    for subset in ("primary", "all"):
        d2 = r.get("I2", {}).get(subset, {})
        if not d2:
            continue
        print(f"\n== I2 size x position, prose blocks only ({subset} subset, both datasets): arm vs full ==")
        print(f"{'condition':9s} {'n':>3s} {'stale tok':>9s} {'exact tok':>9s}  {'arm':11s} {'F1 - full [95% CI]':28s} "
              f"{'in +-0.03':>9s} {'same text':>9s} {'KL':>8s} {'recomputed':>10s} {'t_ctx x full':>12s}")
        for cond, e in d2.items():
            if cond.startswith("_"):
                continue
            for arm, a in e["arms"].items():
                t = e["timing"].get(arm)
                print(f"{cond:9s} {e['n']:3d} {e['stale_tokens']:9.0f} {e['exact_passage_tokens']:9.0f}  {arm:11s} "
                      f"{ci(a['vs_full']):28s} {str(a['vs_full']['within_margin']):>9s} {a['same_text']['mean']:9.3f} "
                      f"{a['kl_full']['mean']:8.4f} {a['recomp_ctx_share']:10.3f} "
                      + (f"{t['ratio_to_full']:12.3f}" if t else f"{'':>12s}"))
            sp = e["arms"]["stale"].get("vs_prefix_only")
            if sp:
                print(f"{'':35s}stale - prefix_only: F1 {ci(sp)}, inside the margin: {sp['within_margin']}")
            if e["timing"]:
                print(f"{'':35s}context build, median of 3 warm repeats on {e['timing']['full']['n']} questions (research "
                      "code on this device, not a serving number): " + ", ".join(
                          f"{a} {t['median_s']:.2f}s" for a, t in e["timing"].items()))
        print(f"  numerical floor inside the margin (split_same and prefix_only): {d2['_floor_ok']}")
        print(f"  conditions where stale's F1 CI leaves the margin: {d2['_stale_outside_margin'] or 'none'}")
        for name, c in d2["_contrasts_kl"].items():
            print(f"  stale KL, {name}: {ci(c, 4)}")
