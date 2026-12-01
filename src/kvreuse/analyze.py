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
                rows[r["exp"]].append(r)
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


def analyze(dirs):
    rows = load(dirs)
    return {"A": {s: analyze_a(rows["A"], s) for s in ("primary", "all", "yes_no")} if rows["A"] else {},
            "B1": analyze_b1(rows["B1"]), "B2": analyze_b2(rows["B2"])}


def _ci(e, nd=3):
    if not e or e.get("n", 1) == 0 or (isinstance(e.get("mean"), float) and math.isnan(e["mean"])):
        return "n/a"
    return f"{e['mean']:+.{nd}f} [{e['lo']:+.{nd}f}, {e['hi']:+.{nd}f}]"


def report(res):
    for ds, d in res.get("A", {}).get("primary", {}).items():
        print(f"\n== A {ds} (primary subset, n={d['n']}) ==")
        print(f"{'arm':9s} {'F1':>6s} {'rec':>5s} {'flops':>5s}  {'F1 - full [95% CI]':28s} {'p_holm':>7s}  "
              f"{'F1 - rerot [95% CI]':28s} {'KL(full||arm)':>14s} {'recovery F1':>22s}")
        for arm, e in d["arms"].items():
            vf, vr = e.get("vs_full", {}), e.get("vs_rerot", {})
            rec = e.get("recovery_f1")
            rs = (f"{rec['frac']:.2f} [{rec['lo']:.2f}, {rec['hi']:.2f}]" if rec and rec["reported"]
                  else ("not reported" if rec else ""))
            kl = e.get("kl_full", {}).get("mean")
            print(f"{arm:9s} {e['f1']:6.3f} {e['frac_recomputed']:5.2f} {e['flops_frac']:5.2f}  "
                  f"{_ci(vf) if vf else '':28s} {vf.get('p_holm', float('nan')):7.3f}  {_ci(vr) if vr else '':28s} "
                  f"{(f'{kl:.4f}' if kl is not None else ''):>14s} {rs:>22s}")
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
