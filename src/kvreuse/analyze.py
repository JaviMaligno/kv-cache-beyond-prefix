"""Pre-registered analysis of the result shards (written before the Kaggle run).

    python -m kvreuse.analyze results/run [--json out.json] [--boot 10000]

Everything is PAIRED by item: every arm runs on the same items, so arm differences
are per-item differences.

A (per dataset; PRIMARY subset: answer_in_context == True; also reported: all items,
and the yes/no stratum separately):
  * F1(arm) - F1(full) and F1(arm) - F1(rerot): mean with a paired bootstrap 95% CI
    (10k resamples over items) and a Wilcoxon signed-rank p; McNemar (exact) on EM.
    Holm correction within each family (vs full; vs rerot) across arms x datasets.
  * Recovery fraction (F1_arm - F1_rerot) / (F1_full - F1_rerot) with a bootstrap CI,
    reported ONLY when the CI of F1_full - F1_rerot excludes 0.
  * Fine-grained paired measures of distance to full (primary for "how big is the
    gap"): KL(full || arm) on the first generated token, mean teacher-forced
    log-prob of full's answer (tf_lp_full, shown as arm - full), top-1 agreement and
    same-text rate, each with a bootstrap CI. Recovery fraction also on tf_lp_full.
B1 (HotpotQA, both supporting paragraphs in every condition):
  * gap(cond, arm) = F1(full) - F1(arm) per item (and the tf_lp_full gap);
    difference-in-differences gap(c1) - gap(c2) for the pre-registered contrasts with
    a paired bootstrap CI: bridge vs answer_first (dependency vs nothing before),
    bridge vs bridge_d1/d3/d9 (adjacent dependency vs distance), bridge_rel vs
    bridge_d1 (related vs unrelated neighbour). Raw per-condition accuracy is NOT
    interpreted across conditions.
B2 (TREC): accuracy (strict parse; lenient also shown), well-formed rate per arm;
  McNemar per (k, seed) for arm vs full; pooled over the 3 orderings with a cluster
  bootstrap over test items (each resample takes an item with all its seeds).

Experiments C, D, E (pre-registered 2026-12-02, before their GPU run):

C1 (stale-context reuse, unrelated header edit; per dataset and pooled; PRIMARY subset
  as in A): for stale, stale_blend5, rerot and old, each vs full on the same item:
  F1 difference (paired bootstrap CI, Wilcoxon), same-text rate, KL(full || arm) on the
  first token, tf_lp_full difference, top-1 agreement. Pre-registered reading: stale is
  "indistinguishable from full at task level" iff the 95% CI of F1(stale) - F1(full)
  lies inside [-0.03, +0.03]; otherwise the CI is reported as is. ``old`` (call 1's
  own answer) is the yardstick: how far two TRUE computations are when only the
  header differs. Per-layer K/V cosine distance of the reused passages to the true
  ones, stale next to rerot (isolated cache). KL of stale split by header shift = 0 /
  != 0 (does the re-rotation of stale keys matter).
C2 (leak test): label of each answer = new / old / both / neither (strict whole-word
  match of the whole value). Validity first: full must answer NEW and ``old`` must
  answer OLD. PRIMARY: among items where full answers NEW, the rate at which stale
  answers NEW, and its LEAK rate (old or both), Wilson 95% CIs; exact McNemar full vs
  stale on "answers NEW". Per family (code, name, date) and pooled.
C3 (instruction edit): which format instruction the answer follows (new / old /
  neither, mechanical check), same statistics as C2, per family (length, case).
D (layer-split): on A's items the A analysis itself (so split arms sit next to full,
  rerot, shared, blend15 with the same CIs), plus paired contrasts pooled over both
  datasets on the primary subset: every split arm vs shared (F1 and tf_lp_full); the
  split arm whose flops_frac is closest to blend15's vs blend15 (equal-cost
  comparison, layers vs tokens); split+blend vs its plain split and vs blend15. Holm
  over these F1 contrasts. The cost-quality curve (flops_frac, F1, KL, tf_lp) is
  tabulated per arm. On B2: the B2 analysis, plus each arm vs shared.
E (pairwise-additive deltas): (a) additivity residual = relative squared error of the
  assembled K/V to the true in-context K/V over the tokens of passages 2..m, per
  layer and layer-averaged, for base, all, mean, top1, top2, oracle1 and the true-gap
  variants; paired bootstrap CI of resid(variant) - resid(base) on the layer-averaged
  residual (negative = the deltas help).
  (b) dependency graph (HotpotQA distractor): symmetrised delta norm
  S(a,b) = (score(a|b) + score(b|a)) / 2 over all unordered pairs; rank of the gold
  supporting pair (1 = largest); top-1 rate against chance 1/C(m,2) (exact binomial),
  mean reciprocal rank, mean rank percentile (0 = top, chance 0.5) with a bootstrap
  CI; a length-only baseline (rank pairs by summed token length) on the same items;
  directed version: is the earlier gold passage the top-1 predecessor of the later
  one (chance 1/i). (c) F1 etc. on the graph items and on A's items via the A
  analysis, plus paired contrasts of every add_* arm vs shared. (d) B2 analysis plus
  each arm vs shared. Offline cost: pair encodes in units of one context encode.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

B = 10_000
RNG_SEED = 0


def load(dirs):
    rows = {"A": [], "B1": [], "B2": []}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for line in open(f):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                rows.setdefault(r["exp"], []).append(r)
    return rows


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def _idx(n, b=None, seed=RNG_SEED):
    return np.random.default_rng(seed).integers(0, n, size=(b or B, n))


def boot_mean(d, idx=None):
    d = np.asarray(d, float)
    if len(d) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    idx = _idx(len(d)) if idx is None else idx
    m = d[idx].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), n=len(d))


def wilcoxon_p(d):
    from scipy.stats import wilcoxon

    d = np.asarray(d, float)
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    return float(wilcoxon(d, zero_method="zsplit").pvalue)


def mcnemar_p(a, b):
    """Exact McNemar on paired binary outcomes."""
    from scipy.stats import binomtest

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return float(binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10


def holm(ps):
    """Holm-adjusted p-values for a dict {key: p}."""
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def recovery(arm, rerot, full, idx):
    arm, rerot, full = (np.asarray(x, float) for x in (arm, rerot, full))
    den = full - rerot
    gap = boot_mean(den, idx)
    if not (gap["lo"] > 0 or gap["hi"] < 0):
        return dict(reported=False, reason="CI of full - rerot includes 0", gap=gap)
    num_b, den_b = (arm - rerot)[idx].mean(1), den[idx].mean(1)
    frac_b = num_b / den_b
    return dict(reported=True, frac=float((arm - rerot).mean() / den.mean()),
                lo=float(np.percentile(frac_b, 2.5)), hi=float(np.percentile(frac_b, 97.5)), gap=gap)


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------

def analyze_a(rows, subset="primary"):
    out, p_full, p_rerot = {}, {}, {}
    by_ds = defaultdict(list)
    for r in rows:
        keep = {"primary": r.get("answer_in_context", True) and not r.get("yes_no", False),
                "all": True, "yes_no": r.get("yes_no", False)}[subset]
        if keep:
            by_ds[r["dataset"]].append(r)
    for ds, items in sorted(by_ds.items()):
        arms = list(items[0]["arms"])
        idx = _idx(len(items))
        g = lambda arm, f: np.array([float(it["arms"][arm][f]) for it in items])
        res = {}
        for arm in arms:
            e = dict(f1=float(g(arm, "f1").mean()), em=float(g(arm, "em").mean()),
                     frac_recomputed=float(g(arm, "frac_recomputed").mean()),
                     flops_frac=float(g(arm, "flops_frac").mean()), t_rel=float(g(arm, "t_rel").mean()))
            if "kl_full" in items[0]["arms"][arm]:
                e["kl_full"] = boot_mean(g(arm, "kl_full"), idx)
                e["tf_lp_minus_full"] = boot_mean(g(arm, "tf_lp_full") - g("full", "tf_lp_full"), idx)
                e["top1_agree"] = boot_mean(g(arm, "top1_agree"), idx)
                e["same_text"] = boot_mean(g(arm, "same_text"), idx)
            if arm != "full":
                d = g(arm, "f1") - g("full", "f1")
                e["vs_full"] = {**boot_mean(d, idx), "wilcoxon_p": wilcoxon_p(d)}
                pm, n01, n10 = mcnemar_p(g("full", "em") > 0, g(arm, "em") > 0)
                e["vs_full"]["mcnemar_em_p"], e["vs_full"]["em_only_arm"], e["vs_full"]["em_only_full"] = pm, n01, n10
                p_full[(ds, arm)] = e["vs_full"]["wilcoxon_p"]
            if arm not in ("full", "rerot") and "rerot" in arms:
                d = g(arm, "f1") - g("rerot", "f1")
                e["vs_rerot"] = {**boot_mean(d, idx), "wilcoxon_p": wilcoxon_p(d)}
                p_rerot[(ds, arm)] = e["vs_rerot"]["wilcoxon_p"]
                e["recovery_f1"] = recovery(g(arm, "f1"), g("rerot", "f1"), g("full", "f1"), idx)
                if "tf_lp_full" in items[0]["arms"][arm]:
                    e["recovery_tf_lp"] = recovery(g(arm, "tf_lp_full"), g("rerot", "tf_lp_full"),
                                                   g("full", "tf_lp_full"), idx)
            res[arm] = e
        out[ds] = {"n": len(items), "arms": res}
    for fam, ps in (("vs_full", p_full), ("vs_rerot", p_rerot)):
        for (ds, arm), p in holm(ps).items():
            out[ds]["arms"][arm][fam]["p_holm"] = p
    return out


B1_CONTRASTS = [("bridge", "answer_first"), ("bridge", "bridge_d1"), ("bridge", "bridge_d3"),
                ("bridge", "bridge_d9"), ("bridge_rel", "bridge_d1")]


def analyze_b1(rows):
    if not rows:
        return {}
    conds = list(rows[0]["conditions"])
    arms = [a for a in rows[0]["conditions"][conds[0]]["arms"] if a != "full"]
    idx = _idx(len(rows))

    def gap(c, arm, f):  # full - arm, per item (higher = arm worse)
        sign = 1.0
        return np.array([sign * (float(r["conditions"][c]["arms"]["full"][f]) - float(r["conditions"][c]["arms"][arm][f]))
                         for r in rows])

    out = {"n": len(rows), "per_condition": {}, "did": {}}
    for c in conds:
        out["per_condition"][c] = {
            "full_f1": float(np.mean([r["conditions"][c]["arms"]["full"]["f1"] for r in rows])),
            **{arm: {"gap_f1": boot_mean(gap(c, arm, "f1"), idx),
                     "gap_tf_lp": boot_mean(gap(c, arm, "tf_lp_full"), idx)
                     if "tf_lp_full" in rows[0]["conditions"][c]["arms"][arm] else None,
                     "answer_doc_vdist_mean": float(np.mean([np.mean(r["conditions"][c]["arms"][arm]["vdist"])
                                                             for r in rows]))}
               for arm in arms}}
    for c1, c2 in B1_CONTRASTS:
        if c1 in conds and c2 in conds:
            for arm in arms:
                d = gap(c1, arm, "f1") - gap(c2, arm, "f1")
                e = {"did_f1": {**boot_mean(d, idx), "wilcoxon_p": wilcoxon_p(d)}}
                if "tf_lp_full" in rows[0]["conditions"][c1]["arms"][arm]:
                    e["did_tf_lp"] = boot_mean(gap(c1, arm, "tf_lp_full") - gap(c2, arm, "tf_lp_full"), idx)
                out["did"][f"{c1} - {c2} | {arm}"] = e
    return out


def analyze_b2(rows):
    if not rows:
        return {}
    by = {(r["k"], r["seed"], r["arm"]): r for r in rows}
    out = {"per_config": {}, "pooled": {}}
    for (k, s, arm), r in sorted(by.items()):
        e = {"accuracy": r["accuracy"], "accuracy_lenient": r.get("accuracy_lenient"),
             "well_formed_rate": r.get("well_formed_rate"), "n": r["n"]}
        if arm != "full" and (k, s, "full") in by:
            f = {it["i"]: it["correct"] for it in by[(k, s, "full")]["items"]}
            a = {it["i"]: it["correct"] for it in r["items"]}
            ii = sorted(set(f) & set(a))
            p, n01, n10 = mcnemar_p([f[i] for i in ii], [a[i] for i in ii])
            e.update(mcnemar_p=p, only_arm_correct=n01, only_full_correct=n10)
        out["per_config"][f"k{k}_s{s}_{arm}"] = e
    for k in sorted({k for k, _, _ in by}):
        seeds = sorted({s for kk, s, _ in by if kk == k})
        arms = sorted({a for kk, _, a in by if kk == k})
        items = sorted({it["i"] for (kk, s, a), r in by.items() if kk == k for it in r["items"]})
        pos = {i: j for j, i in enumerate(items)}

        def mat(arm, field="correct"):  # [n_items, n_seeds]
            m = np.full((len(items), len(seeds)), np.nan)
            for si, s in enumerate(seeds):
                r = by.get((k, s, arm))
                if r:
                    for it in r["items"]:
                        m[pos[it["i"]], si] = float(it[field])
            return m

        idx = _idx(len(items))
        full = mat("full")
        for arm in arms:
            m = mat(arm)
            e = {"accuracy": float(np.nanmean(m)), "accuracy_lenient": float(np.nanmean(mat(arm, "correct_lenient")))
                 if "correct_lenient" in by[(k, seeds[0], arm)]["items"][0] else None,
                 "well_formed_rate": float(np.nanmean(mat(arm, "well_formed")))
                 if "well_formed" in by[(k, seeds[0], arm)]["items"][0] else None}
            if arm != "full":
                d = np.nanmean(m - full, axis=1)  # per item, averaged over seeds (cluster)
                e["vs_full"] = boot_mean(d, idx)
            out["pooled"][f"k{k}_{arm}"] = e
    return out


# ----------------------------------------------------------------------------
# Experiments C, D, E
# ----------------------------------------------------------------------------

F1_MARGIN = 0.03  # pre-registered equivalence margin for stale vs full (C1)


def wilson(k, n, z=1.96):
    if n == 0:
        return dict(rate=float("nan"), lo=float("nan"), hi=float("nan"), k=0, n=0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(rate=p, lo=max(0.0, c - h), hi=min(1.0, c + h), k=int(k), n=int(n))


def _primary(r):
    return r.get("answer_in_context", True) and not r.get("yes_no", False)


def _g(items, arm, f):
    return np.array([float(it["arms"][arm][f]) for it in items])


def paired(items, arm, ref, fields=("f1", "tf_lp_full"), idx=None):
    """Paired differences arm - ref over items, bootstrap CI (+ Wilcoxon)."""
    idx = _idx(len(items)) if idx is None else idx
    out = {"n": len(items)}
    for f in fields:
        if f not in items[0]["arms"][arm] or f not in items[0]["arms"][ref]:
            continue
        d = _g(items, arm, f) - _g(items, ref, f)
        out[f] = {**boot_mean(d, idx), "wilcoxon_p": wilcoxon_p(d)}
    return out


def analyze_c1(rows):
    out = {}
    groups = {"pooled": rows}
    for r in rows:
        groups.setdefault(r["dataset"], []).append(r)
    for subset in ("primary", "all"):
        res = {}
        for name, items in sorted(groups.items()):
            items = [r for r in items if subset == "all" or _primary(r)]
            if not items:
                continue
            idx = _idx(len(items))
            arms = {}
            for arm in items[0]["arms"]:
                e = dict(f1=float(_g(items, arm, "f1").mean()), em=float(_g(items, arm, "em").mean()),
                         frac_recomputed=float(_g(items, arm, "frac_recomputed").mean()),
                         flops_frac=float(_g(items, arm, "flops_frac").mean()))
                if arm != "full":
                    d = _g(items, arm, "f1") - _g(items, "full", "f1")
                    e["vs_full"] = {**boot_mean(d, idx), "wilcoxon_p": wilcoxon_p(d)}
                    e["vs_full"]["within_margin"] = bool(e["vs_full"]["lo"] >= -F1_MARGIN
                                                         and e["vs_full"]["hi"] <= F1_MARGIN)
                    e["kl_full"] = boot_mean(_g(items, arm, "kl_full"), idx)
                    e["tf_lp_minus_full"] = boot_mean(_g(items, arm, "tf_lp_full") - _g(items, "full", "tf_lp_full"), idx)
                    e["top1_agree"] = boot_mean(_g(items, arm, "top1_agree"), idx)
                    e["same_text"] = boot_mean(_g(items, arm, "same_text"), idx)
                    if items[0]["arms"][arm].get("vdist") is not None:
                        e["kdist_by_layer"] = np.mean([it["arms"][arm]["kdist"] for it in items], 0).tolist()
                        e["vdist_by_layer"] = np.mean([it["arms"][arm]["vdist"] for it in items], 0).tolist()
                        e["kdist_mean"] = float(np.mean(e["kdist_by_layer"]))
                        e["vdist_mean"] = float(np.mean(e["vdist_by_layer"]))
                arms[arm] = e
            entry = {"n": len(items), "arms": arms}
            if "stale" in arms and "rerot" in arms:
                entry["stale_vs_rerot"] = paired(items, "stale", "rerot", idx=idx)
            if "stale" in arms:
                for lab, sel in (("shift0", [r for r in items if r["shift"] == 0]),
                                 ("shifted", [r for r in items if r["shift"] != 0])):
                    entry[f"stale_kl_{lab}"] = boot_mean(_g(sel, "stale", "kl_full")) if sel else None
            res[name] = entry
        out[subset] = res
    return out


def analyze_labels(rows):
    """C2 / C3: label rates per arm, per family and pooled, and stale vs full."""
    out = {}
    groups = {"pooled": rows}
    for r in rows:
        groups.setdefault(r["family"], []).append(r)
    for name, items in sorted(groups.items()):
        arms = {}
        for arm in items[0]["arms"]:
            labs = [it["arms"][arm]["label"] for it in items]
            arms[arm] = {"counts": {l: labs.count(l) for l in ("new", "old", "both", "neither")},
                         "new": wilson(labs.count("new"), len(labs)),
                         "kl_full": float(np.mean([it["arms"][arm]["kl_full"] for it in items])),
                         "same_text": float(np.mean([it["arms"][arm]["same_text"] for it in items]))}
        e = {"n": len(items), "arms": arms}
        valid = [it for it in items if it["arms"]["full"]["label"] == "new"]
        e["n_full_new"] = len(valid)
        for arm in items[0]["arms"]:
            if arm in ("full", "old"):
                continue
            labs = [it["arms"][arm]["label"] for it in valid]
            p, n01, n10 = mcnemar_p([it["arms"]["full"]["label"] == "new" for it in items],
                                    [it["arms"][arm]["label"] == "new" for it in items])
            e[f"{arm}_given_full_new"] = {
                "new": wilson(labs.count("new"), len(labs)),
                "leak": wilson(labs.count("old") + labs.count("both"), len(labs)),
                "neither": wilson(labs.count("neither"), len(labs)),
                "mcnemar_new_p": p, "only_arm_new": n01, "only_full_new": n10}
        out[name] = e
    return out


def analyze_c(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["part"]].append(r)
    return {"C1": analyze_c1(by["C1"]) if by["C1"] else {},
            "C2": analyze_labels(by["C2"]) if by["C2"] else {},
            "C3": analyze_labels(by["C3"]) if by["C3"] else {}}


def b2_vs(rows, ref="shared"):
    """Pooled over orderings, cluster bootstrap over test items: accuracy(arm) - accuracy(ref)."""
    by = {(r["k"], r["seed"], r["arm"]): r for r in rows}
    out = {}
    for k in sorted({k for k, _, _ in by}):
        seeds = sorted({s for kk, s, _ in by if kk == k})
        arms = sorted({a for kk, _, a in by if kk == k})
        if ref not in arms:
            continue
        items = sorted({it["i"] for (kk, s, a), r in by.items() if kk == k for it in r["items"]})
        pos = {i: j for j, i in enumerate(items)}

        def mat(arm):
            m = np.full((len(items), len(seeds)), np.nan)
            for si, s in enumerate(seeds):
                r = by.get((k, s, arm))
                if r:
                    for it in r["items"]:
                        m[pos[it["i"]], si] = float(it["correct"])
            return m

        idx = _idx(len(items))
        base = mat(ref)
        for arm in arms:
            if arm != ref:
                out[f"k{k}_{arm}"] = boot_mean(np.nanmean(mat(arm) - base, axis=1), idx)
    return out


def _b2_extra(rows, field):
    """Mean over configs of a per-row numeric field, per (k, arm)."""
    acc = defaultdict(list)
    for r in rows:
        if r.get(field) is not None:
            acc[f"k{r['k']}_{r['arm']}"].append(float(r[field]))
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


def analyze_d(rows):
    qa = [r for r in rows if r["part"] == "A"]
    b2 = [r for r in rows if r["part"] == "B2"]
    out = {"A": {}, "contrasts": {}, "curve": {}, "B2": {}, "B2_vs_shared": {}, "B2_flops": {}}
    if qa:
        out["A"] = {s: analyze_a(qa, s) for s in ("primary", "all")}
        prim = [r for r in qa if _primary(r)]
        arms = list(qa[0]["arms"])
        splits = [a for a in arms if a.startswith("split") and "b" not in a]
        sblend = [a for a in arms if a.startswith("split") and "b" in a]
        if prim:
            idx = _idx(len(prim))
            fl = {a: float(_g(prim, a, "flops_frac").mean()) for a in arms}
            cons = [(a, "shared") for a in splits + sblend if "shared" in arms]
            if "blend15" in arms and splits:
                eq = min(splits, key=lambda a: abs(fl[a] - fl["blend15"]))
                cons.append((eq, "blend15"))
                cons += [(a, "blend15") for a in sblend]
            cons += [(a, a.split("b")[0]) for a in sblend if a.split("b")[0] in arms]
            ps = {}
            for a, ref in cons:
                key = f"{a} - {ref}"
                out["contrasts"][key] = {**paired(prim, a, ref, idx=idx), "flops": [fl[a], fl[ref]]}
                ps[key] = out["contrasts"][key]["f1"]["wilcoxon_p"]
            for key, p in holm(ps).items():
                out["contrasts"][key]["f1"]["p_holm"] = p
            for a in arms:
                out["curve"][a] = {
                    "flops_frac": fl[a], "f1": float(_g(prim, a, "f1").mean()),
                    "kl_full": float(_g(prim, a, "kl_full").mean()),
                    "tf_lp_minus_full": float((_g(prim, a, "tf_lp_full") - _g(prim, "full", "tf_lp_full")).mean()),
                    "same_text": float(_g(prim, a, "same_text").mean()),
                    "vdist_mean": float(np.mean([np.mean(r["arms"][a]["vdist"]) for r in prim])),
                    "t_rel": float(_g(prim, a, "t_rel").mean())}
    if b2:
        out["B2"] = analyze_b2(b2)
        out["B2_vs_shared"] = b2_vs(b2, "shared")
        out["B2_flops"] = _b2_extra(b2, "flops_frac")
    return out


def gold_pair_stats(rows):
    """E(b): does the gold supporting pair have the largest mutual delta?"""
    from scipy.stats import binomtest

    ranks, pct, chance, hit, len_hit, len_pct = [], [], [], [], [], []
    d_hit, d_chance = [], []
    for r in rows:
        sc, gold, n = r.get("scores"), r.get("gold"), r["chunk_tokens"]
        if not sc or not gold:
            continue
        m = len(sc)
        pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
        if any(sc[a][b] is None or sc[b][a] is None for a, b in pairs):
            continue
        sym = {(a, b): (sc[a][b] + sc[b][a]) / 2 for a, b in pairs}
        g = tuple(gold)
        rank = 1 + sum(v > sym[g] for v in sym.values())
        lrank = 1 + sum(n[a] + n[b] > n[g[0]] + n[g[1]] for a, b in pairs)
        ranks.append(rank)
        pct.append((rank - 1) / max(1, len(pairs) - 1))
        len_pct.append((lrank - 1) / max(1, len(pairs) - 1))
        chance.append(1 / len(pairs))
        hit.append(rank == 1)
        len_hit.append(lrank == 1)
        j, i = g  # j earlier, i later in the prompt
        if i >= 2:
            d_hit.append(max(range(i), key=lambda x: sc[i][x]) == j)
            d_chance.append(1 / i)
    if not ranks:
        return {}
    n = len(ranks)
    out = {"n": n, "top1": wilson(sum(hit), n), "chance_top1": float(np.mean(chance)),
           "binom_p": float(binomtest(int(sum(hit)), n, float(np.mean(chance)), alternative="greater").pvalue),
           "mrr": float(np.mean(1 / np.array(ranks, float))), "median_rank": float(np.median(ranks)),
           "rank_percentile": boot_mean(pct), "length_baseline_top1": wilson(sum(len_hit), n),
           "length_baseline_rank_percentile": boot_mean(len_pct)}
    if d_hit:
        out["directed_top1"] = wilson(sum(d_hit), len(d_hit))
        out["directed_chance"] = float(np.mean(d_chance))
        out["directed_binom_p"] = float(binomtest(int(sum(d_hit)), len(d_hit), float(np.mean(d_chance)),
                                                  alternative="greater").pvalue)
    return out


def resid_stats(rows):
    """E(a): layer-averaged and per-layer additivity residuals, mean over prompts."""
    rows = [r for r in rows if r.get("resid")]
    if not rows:
        return {}
    variants = list(rows[0]["resid"])
    out = {"n": len(rows), "variants": {}}
    lm = {v: {x: np.array([np.mean(r["resid"][v][x]) for r in rows]) for x in ("k", "v")} for v in variants}
    idx = _idx(len(rows))
    for v in variants:
        out["variants"][v] = {"k": boot_mean(lm[v]["k"], idx), "v": boot_mean(lm[v]["v"], idx),
                              "v_by_layer": np.mean([r["resid"][v]["v"] for r in rows], 0).tolist(),
                              "k_by_layer": np.mean([r["resid"][v]["k"] for r in rows], 0).tolist()}
    for v in variants:
        ref = "base_tg" if v.endswith("_tg") else "base"
        if v != ref and ref in lm:
            out["variants"][v]["v_minus_base"] = boot_mean(lm[v]["v"] - lm[ref]["v"], idx)
            out["variants"][v]["k_minus_base"] = boot_mean(lm[v]["k"] - lm[ref]["k"], idx)
    pr = [r["pairs"] for r in rows if r.get("pairs")]
    if pr:
        out["offline"] = {"pairs_used_mean": float(np.mean([p["n_used"] for p in pr])),
                          "x_ctx_mean": float(np.mean([p["x_ctx"] for p in pr])),
                          "pairs_encoded_adj_mean": float(np.mean([p["n_adj"] for p in pr])),
                          "t_adj_mean_s": float(np.mean([p["t_adj"] for p in pr])),
                          "t_tg_mean_s": float(np.mean([p["t_tg"] for p in pr]))}
    return out


def analyze_e(rows):
    out = {}
    for part in ("G", "A"):
        items = [r for r in rows if r["part"] == part]
        if not items:
            continue
        e = {"qa": {s: analyze_a(items, s) for s in ("primary", "all")}, "resid": resid_stats(items),
             "vs_shared": {}}
        for subset in ("primary", "all"):
            sel = [r for r in items if subset == "all" or _primary(r)]
            if sel:
                idx = _idx(len(sel))
                e["vs_shared"][subset] = {a: paired(sel, a, "shared", idx=idx) for a in sel[0]["arms"]
                                          if a.startswith("add_")}
        if part == "G":
            e["gold_pair"] = gold_pair_stats(items)
        out[part] = e
    b2 = [r for r in rows if r["part"] == "B2"]
    if b2:
        seen, uniq = set(), []
        for r in b2:  # one residual record per (k, seed): every add_* row carries the same one
            if r.get("resid") and (r["k"], r["seed"]) not in seen:
                seen.add((r["k"], r["seed"]))
                uniq.append(r)
        out["B2"] = {"acc": analyze_b2(b2), "vs_shared": b2_vs(b2, "shared"),
                     "resid": {f"k{k}": resid_stats([r for r in uniq if r["k"] == k])
                               for k in sorted({r["k"] for r in uniq})}}
    return out


def analyze(dirs):
    rows = load(dirs)
    res = {"A": {s: analyze_a(rows["A"], s) for s in ("primary", "all", "yes_no")} if rows["A"] else {},
           "B1": analyze_b1(rows["B1"]), "B2": analyze_b2(rows["B2"])}
    if rows.get("C"):
        res["C"] = analyze_c(rows["C"])
    if rows.get("D"):
        res["D"] = analyze_d(rows["D"])
    if rows.get("E"):
        res["E"] = analyze_e(rows["E"])
    return res


def _ci(e, nd=3):
    if not e or e.get("n", 1) == 0 or (isinstance(e.get("mean"), float) and math.isnan(e["mean"])):
        return "n/a"
    return f"{e['mean']:+.{nd}f} [{e['lo']:+.{nd}f}, {e['hi']:+.{nd}f}]"


def _w(e):
    return "n/a" if not e or e["n"] == 0 else f"{e['rate']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}] ({e['k']}/{e['n']})"


def report_new(res):
    c = res.get("C", {})
    for name, d in c.get("C1", {}).get("primary", {}).items():
        print(f"\n== C1 {name} (primary subset, n={d['n']}): arm vs full, same item ==")
        print(f"{'arm':13s} {'F1':>6s} {'rec':>6s} {'flops':>6s}  {'F1 - full [95% CI]':28s} {'in +-0.03':>9s} "
              f"{'same text':>9s} {'KL':>8s} {'tf_lp - full':>12s} {'V dist':>8s}")
        for arm, e in d["arms"].items():
            vf = e.get("vs_full")
            print(f"{arm:13s} {e['f1']:6.3f} {e['frac_recomputed']:6.3f} {e['flops_frac']:6.3f}  "
                  f"{_ci(vf) if vf else '':28s} {(str(vf['within_margin']) if vf else ''):>9s} "
                  f"{(format(e['same_text']['mean'], '.3f') if vf else ''):>9s} "
                  f"{(format(e['kl_full']['mean'], '.4f') if vf else ''):>8s} "
                  f"{(format(e['tf_lp_minus_full']['mean'], '+.3f') if vf else ''):>12s} "
                  f"{(format(e['vdist_mean'], '.4f') if 'vdist_mean' in e else ''):>8s}")
        if "stale_vs_rerot" in d:
            print(f"  stale - rerot: F1 {_ci(d['stale_vs_rerot'].get('f1'))}")
        for lab in ("shift0", "shifted"):
            e = d.get(f"stale_kl_{lab}")
            if e:
                print(f"  stale KL, header {lab}: {e['mean']:.4f} [{e['lo']:.4f}, {e['hi']:.4f}] (n={e['n']})")
    p = c.get("C1", {}).get("primary", {}).get("pooled")
    if p and "vdist_by_layer" in p["arms"].get("stale", {}):
        print("  per-layer V cosine distance of reused passages to the true ones (pooled): layer stale | rerot")
        st, rr = p["arms"]["stale"]["vdist_by_layer"], p["arms"].get("rerot", {}).get("vdist_by_layer")
        for l in range(len(st)):
            print(f"   {l:3d}  {st[l]:.5f} | " + (f"{rr[l]:.5f}" if rr else "n/a"))
    for part, what in (("C2", "answer contains the NEW / OLD header value"),
                       ("C3", "answer follows the NEW / OLD format instruction")):
        for name, d in c.get(part, {}).items():
            print(f"\n== {part} {name} (n={d['n']}): {what} ==")
            for arm, e in d["arms"].items():
                print(f"  {arm:13s} " + " ".join(f"{k}={v}" for k, v in e["counts"].items())
                      + f" | new {_w(e['new'])} | KL {e['kl_full']:.4f} same text {e['same_text']:.3f}")
            for arm in d["arms"]:
                e = d.get(f"{arm}_given_full_new")
                if e:
                    print(f"  {arm} | full answered new (n={d['n_full_new']}): new {_w(e['new'])}; "
                          f"LEAK (old or both) {_w(e['leak'])}; neither {_w(e['neither'])}; "
                          f"McNemar p {e['mcnemar_new_p']:.3f} (only arm new {e['only_arm_new']}, "
                          f"only full new {e['only_full_new']})")
    d = res.get("D", {})
    if d.get("A"):
        for ds, x in d["A"]["primary"].items():
            _a_rows(ds, x, "D on A's items,")
        print("\n== D cost-quality curve (primary subset, both datasets pooled) ==")
        print(f"{'arm':12s} {'flops':>6s} {'t_rel':>6s} {'F1':>6s} {'KL':>8s} {'tf_lp-full':>10s} {'same':>6s} {'V dist':>8s}")
        for arm, e in d["curve"].items():
            print(f"{arm:12s} {e['flops_frac']:6.3f} {e['t_rel']:6.2f} {e['f1']:6.3f} {e['kl_full']:8.4f} "
                  f"{e['tf_lp_minus_full']:+10.3f} {e['same_text']:6.3f} {e['vdist_mean']:8.4f}")
        print("  paired contrasts (primary, pooled):")
        for k, e in d["contrasts"].items():
            print(f"  {k:22s} flops {e['flops'][0]:.2f} vs {e['flops'][1]:.2f}  F1 {_ci(e['f1'])} "
                  f"p_holm {e['f1'].get('p_holm', float('nan')):.3f}  tf_lp {_ci(e.get('tf_lp_full'))}")
    if d.get("B2"):
        _b2_table(d["B2"], "D on B2", d.get("B2_vs_shared"), d.get("B2_flops"))
    e = res.get("E", {})
    for part in ("G", "A"):
        x = e.get(part)
        if not x:
            continue
        for ds, y in x["qa"]["primary"].items():
            _a_rows(ds, y, f"E part {part},")
        for arm, v in x["vs_shared"].get("primary", {}).items():
            print(f"  {arm} - shared: F1 {_ci(v.get('f1'))}  tf_lp {_ci(v.get('tf_lp_full'))}")
        _resid_table(x["resid"], f"E part {part}")
        g = x.get("gold_pair")
        if g:
            print(f"\n== E dependency graph (n={g['n']}): is the gold supporting pair the largest mutual delta? ==")
            print(f"  top-1 {_w(g['top1'])} vs chance {g['chance_top1']:.3f} (binomial p {g['binom_p']:.2g}); "
                  f"MRR {g['mrr']:.3f}; median rank {g['median_rank']:.0f}; rank percentile "
                  f"{_ci(g['rank_percentile'])} (0 = top, chance 0.5)")
            print(f"  length-only baseline: top-1 {_w(g['length_baseline_top1'])}; rank percentile "
                  f"{_ci(g['length_baseline_rank_percentile'])}")
            if "directed_top1" in g:
                print(f"  directed (earlier gold = top-1 predecessor of the later gold): {_w(g['directed_top1'])} "
                      f"vs chance {g['directed_chance']:.3f} (p {g['directed_binom_p']:.2g})")
    if e.get("B2"):
        _b2_table(e["B2"]["acc"], "E on B2", e["B2"].get("vs_shared"))
        for k, r in e["B2"]["resid"].items():
            _resid_table(r, f"E on B2 {k}")


def _resid_table(r, title):
    if not r:
        return
    print(f"\n== {title}: additivity residual, relative squared error to the true K/V (n={r['n']} prompts) ==")
    for v, x in r["variants"].items():
        print(f"  {v:10s} K {x['k']['mean']:.4f}  V {x['v']['mean']:.4f}"
              + (f"   V - base {_ci(x['v_minus_base'], 4)}" if "v_minus_base" in x else ""))
    if "offline" in r:
        o = r["offline"]
        print(f"  offline: {o['pairs_used_mean']:.1f} pair encodes per prompt = {o['x_ctx_mean']:.2f} x one context "
              f"encode (in tokens); measured {o['t_adj_mean_s']:.1f} s adjacent, {o['t_tg_mean_s']:.1f} s true-gap")


def _b2_table(b2, title, vs_shared=None, flops=None):
    print(f"\n== {title}: pooled over orderings (cluster bootstrap over items) ==")
    for k, e in b2["pooled"].items():
        nan = float("nan")
        wf = nan if e["well_formed_rate"] is None else e["well_formed_rate"]
        print(f"  {k:16s} acc {e['accuracy']:.3f} well-formed {wf:.2f}"
              + (f" flops {flops[k]:.2f}" if flops and k in flops else "")
              + (f"  vs full {_ci(e['vs_full'])}" if "vs_full" in e else "")
              + (f"  vs shared {_ci(vs_shared[k])}" if vs_shared and k in vs_shared else ""))


def report(res):
    for ds, d in res.get("A", {}).get("primary", {}).items():
        _a_rows(ds, d, "A")
    _report_b(res)
    report_new(res)


def _a_rows(ds, d, title="A"):
    if True:
        print(f"\n== {title} {ds} (primary subset, n={d['n']}) ==")
        print(f"{'arm':9s} {'F1':>6s} {'rec':>5s} {'flops':>5s}  {'F1 - full [95% CI]':28s} {'p_holm':>7s}  "
              f"{'F1 - rerot [95% CI]':28s} {'KL(full||arm)':>14s} {'recovery F1':>22s}")
        w = max(9, max(len(a) for a in d["arms"]))
        for arm, e in d["arms"].items():
            vf, vr = e.get("vs_full", {}), e.get("vs_rerot", {})
            rec = e.get("recovery_f1")
            rs = (f"{rec['frac']:.2f} [{rec['lo']:.2f}, {rec['hi']:.2f}]" if rec and rec["reported"]
                  else ("not reported" if rec else ""))
            kl = e.get("kl_full", {}).get("mean")
            print(f"{arm:{w}s} {e['f1']:6.3f} {e['frac_recomputed']:5.2f} {e['flops_frac']:5.2f}  "
                  f"{_ci(vf) if vf else '':28s} {vf.get('p_holm', float('nan')):7.3f}  {_ci(vr) if vr else '':28s} "
                  f"{(f'{kl:.4f}' if kl is not None else ''):>14s} {rs:>22s}")


def _report_b(res):
    b1 = res.get("B1")
    if b1:
        print(f"\n== B1 (n={b1['n']}): gap = F1(full) - F1(arm) per condition ==")
        for c, e in b1["per_condition"].items():
            print(f"  {c:12s} full F1 {e['full_f1']:.3f} | " +
                  " | ".join(f"{a}: {_ci(v['gap_f1'])}" for a, v in e.items() if isinstance(v, dict)))
        print("  difference-in-differences of the gap:")
        for k, e in b1["did"].items():
            print(f"  {k:34s} F1 {_ci(e['did_f1'])} (p {e['did_f1']['wilcoxon_p']:.3f})"
                  + (f"  tf_lp {_ci(e['did_tf_lp'])}" if "did_tf_lp" in e else ""))
    b2 = res.get("B2")
    if b2:
        print("\n== B2 pooled over orderings (cluster bootstrap over items) ==")
        for k, e in b2["pooled"].items():
            nan = float("nan")
            len_acc = nan if e["accuracy_lenient"] is None else e["accuracy_lenient"]
            wf = nan if e["well_formed_rate"] is None else e["well_formed_rate"]
            print(f"  {k:14s} acc {e['accuracy']:.3f} lenient {len_acc:.3f} well-formed {wf:.2f}"
                  + (f"  vs full {_ci(e['vs_full'])}" if "vs_full" in e else ""))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--boot", type=int, default=B)
    a = ap.parse_args(argv)
    globals()["B"] = a.boot
    res = analyze(a.dirs)
    report(res)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
