"""Pre-registered analysis of Experiment H, "primed" chunk caches. Called from
``kvreuse.analyze`` when H shards are present.

STATUS (2026-12-03). Written and committed BEFORE any primed arm ran on any model: the
exactness tests were committed first (b20f31b; ``kvreuse.primed`` did not exist), then
this text, then the code. Written AFTER the 3B result of Experiment E was reported to
the implementer by the author, and H exists because of it:

    Known (Qwen2.5-3B, GPU), Experiment E: summing pairwise K/V deltas fails. But
    ``add_top1`` (the passage encoded right after ONE other passage, exactly
    KV(i | prefix, j)) halves the K/V residual against the passage cached alone, and
    gave F1 0.453 against 0.401 for rerot on the 10-paragraph HotpotQA items (not
    significant, n = 113) and few-shot k = 16 accuracy 0.850 = full; a position-only
    shift did not help.

Hypothesis, the author's: caching each chunk after a GENERIC filler predecessor is
better than caching it alone, at zero online cost and with ONE cache entry per chunk
(content-addressed, order-free). The implementer has no result on it and no prior
worth stating beyond the above; note only that add_top1's predecessor was chosen by
content score, a filler is not, and that ``shared`` already gives every chunk a
predecessor (the instruction), so the filler must add something to THAT.

Arm ``primed_<filler>``: K/V of chunk i from one offline encode of
[prefix][filler][i] (the filler encoded once after the prefix and shared by all
chunks), keys re-rotated to the chunk's true position, the filler's K/V discarded.
Nothing is recomputed online. Fillers, fixed texts in ``primed.py``:
  a      a neutral, content-free paragraph of about 100 tokens (written for this
         experiment; it says that reference material follows), in both tasks
  a30, a300   the same kind of text, about 30 and about 300 tokens
  b      same domain and format: on A's items a Wikipedia-style paragraph about a
         fictional bridge, formatted as "Passage 0:"; on B2 one fixed demo written for
         this experiment ("Question: ... / Type: number"). A demo carries a label, so on
         B2 this filler can bias towards "number": the per-class accuracy is not
         analysed here, only said.
  c      ANOTHER chunk of the same prompt, drawn once per chunk (seeded by the chunk's
         tokens): KV(i | prefix, j). Not order-free, not one entry per chunk: the upper
         reference, add_top1 without the content score.
``primed_a_blend15``: primed_a + the 15 % token recompute of ``shared_blend15`` (same
rule, same cost convention).

A's items (LongBench hotpotqa + 2wikimqa, A's truncation; primary subset = answer in
  context and not yes/no). Two tiers, to fit the budget: every item runs the CORE arms
  full, rerot, shared, primed_a; the first ``n_h_full`` items of each dataset also run
  blend15, shared_blend15, primed_a30, primed_a300, primed_b, primed_c,
  primed_a_blend15. Per arm, on the items that have it, pooled over the two datasets
  and per dataset: F1 and EM; F1 difference to full, to rerot and to shared (paired
  bootstrap CI, Wilcoxon); KL(full || arm) on the first token, tf_lp difference,
  same-text rate; the per-layer K and V cosine distance to the true in-context K/V
  (what A and D report as the residual; E's relative squared error is not computed
  here), layer mean and the mean over the upper third of the layers.
  PRIMARY (one contrast, uncorrected): F1(primed_a) - F1(rerot), pooled over both
  datasets, primary subset. The hypothesis is SUPPORTED iff its 95 % CI lies above 0.
  The contrast that isolates the filler is the first secondary one, primed_a - shared:
  if primed_a beats rerot but not shared, what helped is the instruction prefix, which
  ``shared`` already had, and that is how it will be written.
  SECONDARY (Holm among themselves): primed_a - shared (all items); on the full-arm
  tier: primed_b - shared, primed_c - shared, primed_c - primed_a, primed_a30 -
  primed_a, primed_a300 - primed_a, primed_a_blend15 - shared_blend15,
  primed_a_blend15 - blend15. The same contrasts on KL and on the layer-mean V
  distance, as description.
  Power, stated: the default is 150 items per dataset, about 128 primary each, 255
  pooled: a CI half-width of about 0.04 F1 on a paired difference (A's spread). The
  author asked for n >= 150 primary per dataset; that needs about 180 items per dataset
  and does not fit the budget next to F and G (see the README). The full-arm tier has
  30 per dataset, about 50 primary pooled: half-width about 0.09, so its contrasts
  only detect large effects and are there to choose what to scale up.
B2 (TREC few-shot, k = 16 and 32, three orderings, B2's first test questions): arms
  full, rerot, shared, blend15, shared_blend15 and all primed arms. B2's own analysis
  (accuracy strict / lenient, well-formed rate, McNemar per config) plus, pooled over
  orderings AND over k with a cluster bootstrap over test questions, and per k:
  PRIMARY: accuracy(primed_b) - accuracy(shared). SECONDARY: every other
  primed arm - shared, primed_a_blend15 - shared_blend15, primed_c - primed_b. K/V
  distance per arm.
  [Correction of 2026-12-03, made when the code was written and before any 3B run: the
  B2 secondary contrasts are cluster-bootstrap CIs with no p-value, so no Holm
  correction is applied to them, as first written here; with six of them, one CI
  excluding 0 is not evidence.]
"""

from __future__ import annotations

import numpy as np

from . import analyze as AN

QA_PRIMARY = ("primed_a", "rerot")
QA_SECONDARY = [("primed_a", "shared"), ("primed_b", "shared"), ("primed_c", "shared"), ("primed_c", "primed_a"),
                ("primed_a30", "primed_a"), ("primed_a300", "primed_a"), ("primed_a_blend15", "shared_blend15"),
                ("primed_a_blend15", "blend15")]
B2_PRIMARY = ("primed_b", "shared")
B2_SECONDARY = [("primed_a", "shared"), ("primed_a30", "shared"), ("primed_a300", "shared"), ("primed_c", "shared"),
                ("primed_a_blend15", "shared_blend15"), ("primed_c", "primed_b")]


def _has(items, *arms):
    return [it for it in items if all(a in it["arms"] for a in arms)]


def _qa_group(items):
    """Per arm (on the items that ran it) and the pre-registered contrasts."""
    L = len(items[0]["arms"]["rerot"]["vdist"])
    up = list(range(round(2 * L / 3), L))
    out = {"n": len(items), "arms": {}, "contrasts": {}}
    arms = sorted({a for it in items for a in it["arms"]}, key=lambda a: (a not in ("full", "rerot", "shared"), a))
    for arm in arms:
        its = _has(items, arm)
        idx = AN._idx(len(its))
        g = lambda a, f: np.array([float(it["arms"][a][f]) for it in its])
        e = {"n": len(its), "f1": float(g(arm, "f1").mean()), "em": float(g(arm, "em").mean()),
             "flops_frac": float(g(arm, "flops_frac").mean())}
        if arm != "full":
            for ref in ("full", "rerot", "shared"):
                if ref != arm:
                    d = g(arm, "f1") - g(ref, "f1")
                    e[f"vs_{ref}"] = {**AN.boot_mean(d, idx), "wilcoxon_p": AN.wilcoxon_p(d)}
            e["kl_full"] = AN.boot_mean(g(arm, "kl_full"), idx)
            e["same_text"] = AN.boot_mean(g(arm, "same_text"), idx)
            e["tf_lp_minus_full"] = AN.boot_mean(g(arm, "tf_lp_full") - g("full", "tf_lp_full"), idx)
            for x in ("kdist", "vdist"):
                by = np.mean([it["arms"][arm][x] for it in its], 0)
                e[f"{x}_by_layer"] = by.tolist()
                e[f"{x}_mean"], e[f"{x}_upper"] = float(by.mean()), float(by[up].mean())
        out["arms"][arm] = e
    ps = {}
    for a, ref in [QA_PRIMARY] + QA_SECONDARY:
        its = _has(items, a, ref)
        if not its:
            continue
        idx = AN._idx(len(its))
        g = lambda arm, f: np.array([float(np.mean(it["arms"][arm][f])) for it in its])
        d = g(a, "f1") - g(ref, "f1")
        key = f"{a} - {ref}"
        c = {"n": len(its), "primary": (a, ref) == QA_PRIMARY, "f1": {**AN.boot_mean(d, idx), "wilcoxon_p": AN.wilcoxon_p(d)},
             "kl": AN.boot_mean(g(a, "kl_full") - g(ref, "kl_full"), idx),
             "vdist": AN.boot_mean(g(a, "vdist") - g(ref, "vdist"), idx)}
        if c["primary"]:
            c["supported"] = bool(c["f1"]["lo"] > 0)
        else:
            ps[key] = c["f1"]["wilcoxon_p"]
        out["contrasts"][key] = c
    for key, p in AN.holm(ps).items():
        out["contrasts"][key]["f1"]["p_holm"] = p
    return out


def _b2_diff(rows, arm, ref, k=None):
    """accuracy(arm) - accuracy(ref): per test question, the mean over the configs
    (k, ordering) that have both; cluster bootstrap over questions."""
    by = {(r["k"], r["seed"], r["arm"]): r for r in rows}
    acc = {}
    for (kk, s, a), r in by.items():
        if a != arm or (k is not None and kk != k) or (kk, s, ref) not in by:
            continue
        base = {it["i"]: float(it["correct"]) for it in by[(kk, s, ref)]["items"]}
        for it in r["items"]:
            if it["i"] in base:
                acc.setdefault(it["i"], []).append(float(it["correct"]) - base[it["i"]])
    d = [float(np.mean(v)) for _, v in sorted(acc.items())]
    return AN.boot_mean(d) if d else None


def analyze_h(rows):
    qa = [r for r in rows if r["part"] in ("A", "A_core")]
    b2 = [r for r in rows if r["part"] == "B2"]
    out = {"A": {}, "B2": {}}
    for subset in ("primary", "all"):
        items = [r for r in qa if subset == "all" or AN._primary(r)]
        if not items:
            continue
        res = {"pooled": _qa_group(items)}
        for ds in sorted({r["dataset"] for r in items}):
            res[ds] = _qa_group([r for r in items if r["dataset"] == ds])
        out["A"][subset] = res
    if b2:
        ks = sorted({r["k"] for r in b2})
        con, ps = {}, {}
        for a, ref in [B2_PRIMARY] + B2_SECONDARY:
            e = {"primary": (a, ref) == B2_PRIMARY, "pooled": _b2_diff(b2, a, ref),
                 **{f"k{k}": _b2_diff(b2, a, ref, k) for k in ks}}
            if e["pooled"] is None:
                continue
            if e["primary"]:
                e["supported"] = bool(e["pooled"]["lo"] > 0)
            con[f"{a} - {ref}"] = e
        out["B2"] = {"table": AN.analyze_b2(b2), "vs_shared": AN.b2_vs(b2, "shared"), "vs_rerot": AN.b2_vs(b2, "rerot"),
                     "contrasts": con, "flops": AN._b2_extra(b2, "flops_frac"),
                     "vdist": {f"k{r['k']}_{r['arm']}": float(np.mean(r["vdist"])) for r in b2 if r["seed"] == min(
                         x["seed"] for x in b2)}}
    return out


def report_h(res):
    h = res.get("H")
    if not h:
        return
    ci = AN._ci
    for name, d in h.get("A", {}).get("primary", {}).items():
        print(f"\n== H primed caches, A's items, {name} (primary subset, n={d['n']}) ==")
        print(f"{'arm':17s} {'n':>4s} {'F1':>6s} {'flops':>6s}  {'F1 - full':26s} {'F1 - rerot':26s} {'F1 - shared':26s} "
              f"{'KL':>7s} {'same':>5s} {'V dist':>7s} {'upper':>7s}")
        for arm, e in d["arms"].items():
            if arm == "full":
                print(f"{arm:17s} {e['n']:4d} {e['f1']:6.3f} {1.0:6.3f}")
                continue
            print(f"{arm:17s} {e['n']:4d} {e['f1']:6.3f} {e['flops_frac']:6.3f}  {ci(e.get('vs_full')):26s} "
                  f"{ci(e.get('vs_rerot')):26s} {ci(e.get('vs_shared')):26s} {e['kl_full']['mean']:7.4f} "
                  f"{e['same_text']['mean']:5.2f} {e['vdist_mean']:7.4f} {e['vdist_upper']:7.4f}")
        for key, c in d["contrasts"].items():
            tag = f"PRIMARY -> hypothesis supported: {c['supported']}" if c["primary"] else \
                f"Holm p {c['f1'].get('p_holm', float('nan')):.3f}"
            print(f"   {key:36s} n={c['n']:3d}  F1 {ci(c['f1'])}  KL {ci(c['kl'], 4)}  V dist {ci(c['vdist'], 4)}  [{tag}]")
    b2 = h.get("B2")
    if b2:
        print("\n== H primed caches, B2 (TREC few-shot), pooled over orderings: accuracy | arm - shared | V dist ==")
        for key, e in b2["table"]["pooled"].items():
            print(f"   {key:24s} {e['accuracy']:.3f}  {ci(b2['vs_shared'].get(key)) if key in b2['vs_shared'] else '':26s} "
                  f"{b2['vdist'].get(key, float('nan')):.4f}")
        for key, c in b2["contrasts"].items():
            tag = f"PRIMARY -> hypothesis supported: {c['supported']}" if c["primary"] else "secondary"
            print(f"   {key:36s} pooled over k {ci(c['pooled'])}  " + "  ".join(
                f"{k} {ci(v)}" for k, v in c.items() if k.startswith("k") and v) + f"  [{tag}]")
