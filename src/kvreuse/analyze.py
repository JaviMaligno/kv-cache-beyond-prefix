"""Pre-registered analysis of the result shards (written before the Kaggle run; for C, D, E see
the note on what that means and the dated amendment below).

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

Experiments C, D, E. What "pre-registered" means here, exactly: this plan was fixed on
2026-12-02 BEFORE any run on the 3B model, but AFTER a CPU smoke of the same pipeline
on Qwen2.5-0.5B (2-6 items per part, results/smoke-new-tiny). The three implementation
commits carry the same timestamp, so git does not show the order; the smoke outputs
existed first. What the smoke changed: the ``add_mean`` arm and the ``oracle1``
diagnostic of E were added because of it. AMENDMENT of 2026-12-02 (after an
independent review of the code and of the 0.5B smoke shards, still before any 3B run):
E(b) below was rewritten (the symmetric score was confounded by passage length and its
length baseline pointed the wrong way), E gained a gap-only control and true-gap
mean/top1, D's equal-cost contrast got a token-dial arm on the same base and became
the single primary contrast, C3 is read per direction against a neutral-header
control, and C2's name family gained a lenient token-level label. A SECOND AMENDMENT of the
same day, for E only and after that smoke had shown the plain sum of deltas failing,
is at the end of this docstring.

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
  stale on "answers NEW". Per family (code, name, date) and pooled. SECONDARY
  (amendment): the same with the lenient label, which in the name family counts ANY
  first/last name token (a first-name-only answer is "new"; an answer mixing an old
  token with a new one is "both" = leak). Per-answer token flags are stored.
C3 (instruction edit): which format instruction the answer follows (new / old /
  neither, mechanical check). Amended: (i) every statistic PER FAMILY AND DIRECTION
  (case: upper->lower, lower->upper; length: short->sentence, sentence->short); the
  pooled rows are shown but not interpreted, because an arm that merely stops
  following the header looks like a leak in one direction and like obedience in the
  other. (ii) A control arm ``default`` = true computation with a neutral header (no
  format instruction) gives the model's default format. PRIMARY leak statistic:
  among items where full follows NEW and the default answer is NOT in the old
  instruction's class, the rate at which stale follows OLD (Wilson CI); the number of
  items whose default IS in the old class is reported next to it. (iii) length
  family: only questions whose gold answers have <= 2 words; "sentence" needs >= 5
  words, final sentence punctuation and must not start with "Passage". The case family
  (mechanically clean) has 60 % of the items. Power, stated: with 100 items the cells
  are 30 (case) and 20 (length) per direction; 0 leaks in 20 bounds the leak rate
  below about 16 % (Wilson), in 30 below about 11 %.
D (layer-split): on A's items the A analysis itself (so split arms sit next to full,
  rerot, shared, blend15, shared_blend15 with the same CIs), plus paired contrasts
  pooled over both datasets on the primary subset. PRIMARY (one contrast, uncorrected):
  the split arm whose flops_frac is closest to shared_blend15's (split30 of 36 on the
  3B model) vs ``shared_blend15`` = layers dial vs tokens dial at equal cost ON THE
  SAME BASE CACHE (both start from the ``shared`` encodings). SECONDARY (Holm among
  themselves): every split arm, split+blend and shared_blend15 vs shared; the split
  closest to blend15 vs ``blend15`` (the old arm on the rerot base: this one mixes
  dial and base and is only the link to the 2026-12-01 results); shared_blend15 vs
  blend15 (same dial, base differs); split+blend vs its plain split and vs
  shared_blend15. The cost-quality curve (flops_frac, F1, KL, tf_lp) is tabulated per
  arm. On B2: the B2 analysis, each arm vs shared, and each split vs shared_blend15.
E (pairwise-additive deltas): (a) additivity residual = relative squared error of the
  assembled K/V to the true in-context K/V over the tokens of passages 2..m, per
  layer and layer-averaged, for every variant of the adjacent scheme (base, all,
  mean, top1, top2, gap, c_all, c_mean, c_top1, cg_all, oracle1) and of the true-gap
  scheme (base, all, mean, top1, top2, oracle1; suffix _tg); paired bootstrap CI of
  resid(variant) - resid(base of its scheme) on the layer-averaged residual
  (negative = the deltas help). Reading rule for the positional confound: a gain of
  mean/top1 counts as CONTENT only if ``gap`` (positional term alone) does not
  reproduce it and the true-gap mean/top1 (no positional term at all) show it too.
  (b) dependency graph (HotpotQA distractor), amended. score(i|j) is normalised by
  ||V_base(i)||, so it is mostly a function of the RECEIVER's length (0.5B smoke:
  Spearman -0.74 with len(i)), and gold paragraphs are shorter than distractors: a
  symmetric rank of raw scores would be "significant" for a reason unrelated to
  dependency. Therefore, on the CONTENT score (pair minus gap-only control):
  PRIMARY = directed, within-row test: with the later gold passage i as the receiver
  (row and normalisation fixed), is the earlier gold its top-1 predecessor among the
  i passages before it (exact binomial against the mean chance 1/i) [corrected
  2026-12-03 after an external review: the per-item chances 1/i are unequal, so the
  null is their Poisson-binomial, computed by convolution]; next to it the
  rates of "the earlier gold is the shortest / the longest predecessor".
  SECONDARY = rank of the gold pair on the row/column-CENTRED symmetric score (least
  squares s_ij = mu + r_i + c_j removed on the off-diagonal, then symmetrised): top-1
  vs chance 1/C(m,2), MRR, rank percentile with a bootstrap CI; the centred row test
  on the full matrix. For reference only: the uncentred symmetric rank, always shown
  next to BOTH length-only baselines (shortest and longest summed length first).
  Reported with them: Spearman of the score with len(i) and with len(j), and the
  fraction of variance left after removing row and column means. All of it repeated
  for the raw and the gap-only score matrices, and the directed test for the true-gap
  scores. (c) F1 etc. on the graph items and on A's items via the A analysis, plus
  paired contrasts of every add_* arm vs shared. Power, stated: E on A's items has
  about 35 primary items, a 95% half-width of about 0.11 F1, so it only detects
  |dF1| > ~0.11; the F1 reading of E rests on the graph items (about 113 primary,
  half-width ~0.06). (d) B2 analysis plus each arm vs shared. Offline cost, three
  numbers per prompt: pair encodes for this order m(m-1)/2, for an order-free store
  m(m-1), and the storage of that store in copies of the base K/V per passage (m-1
  for all deltas; top-k keeps k but every pair is still encoded to rank them); the
  content score needs one gap-only encode per pair on top.

SECOND AMENDMENT of 2026-12-02, Experiment E only (C and D are not touched; their
Kaggle run from commit 4d405f9 was in progress when this was written).

Status, stated honestly. This amendment FOLLOWS the 0.5B CPU smoke of E
(kaggle_work/results_smoke: 3 graph items, 2 of A's items, TREC), in which the
hypothesis as registered above FAILED: the plain sum of deltas (``all``) had a value
residual of 0.90 against 0.099 for the base alone, while the mean delta and a single
delta got about 3x closer than the base (0.031, 0.035). What follows is therefore a
second attempt, designed after seeing that failure on the small model. It is still
before any run of E on the 3B model, and before ANY run of the new arms, of the gate
test or of the dynamic few-shot part on any model: their exactness tests were written
and committed first (tests/test_e_composition.py, not run: the code did not exist),
then this text, then the code.

Why the sum fails (the critique of an external design review): softmax
normalisation. Each source changes the denominator for the others. One head, D reads
0 alone, 1/2 with A, 1/2 with B, 2/3 with both; the sum of the two deltas predicts 1.

E0, GATE TEST (their proposal; runs first, costs minutes). 24 short triples (A, B, D)
  from HotpotQA distractor bridge questions, one instruction prefix: 12 dependent (D =
  the supporting paragraph that holds the answer; the other supporting paragraph is A
  in half of them and B in the other half; the remaining slot is a distractor of the
  same question) and 12 unrelated controls (the SAME 12 D, with A and B taken from
  other questions). Passages of 8-150 tokens. Five forward passes per triple with
  RESERVED positions (A at P.., B after A, D after both, in every arm): D, A+D, B+D,
  A+B+D, and B+A+D (A and B swapped, D where it was). An absent passage is not in the
  cache at all, so it is in no numerator and no denominator. Keys are compared in D's
  local RoPE frame. Per layer, separately for K and V, over D's rows:
    I = F_AB - F_A - F_B + F_0     the error of the pairwise sum under these
                                   interventions, exactly
  Reported: ||I|| / ||F_AB - F_0||, as the root of (sum over triples of squared
  Frobenius norms), with a paired bootstrap CI over triples (numerator and
  denominator resampled together), and the ABSOLUTE denominator next to it (RMS over
  triples of ||F_AB - F_0||, and that norm relative to ||F_AB||; near-zero base error
  on the controls makes their ratio unstable, so it is read with that number).
  Layers round(2L/3)..L-1 individually (24-35 of 36 on the 3B model, 16-23 of 24 on
  0.5B) and aggregated ("upper"); all layers aggregated. Same statistic for: the mean
  delta, the odds-normalised sum (below), the best SINGLE parent chosen with the truth
  (oracle; chosen per triple by the value error summed over layers), and
  ||F_AB - F_BA|| / 2 = a lower bound on the worse of the two orders' errors for ANY
  estimator that returns the same estimate for both orders (triangle inequality);
  next to it the worse-order error of the sum and of the odds sum. Dependent and
  control triples separately. A smaller set (the first 8 triples: 4 + 4) is repeated
  with naturally PACKED positions (D alone right after the prefix, A+D, B+D each
  packed: the positions a pair store would really hold): the same ratios, plus the
  placement terms ||F_x(packed) - F_x(reserved)|| for x = 0, A, B.
  Reading, fixed now: if the sum does not improve on the base on the dependent
  triples in the upper layers (CI of the ratio not entirely below 1), the gate fails
  for the sum, as their text says. Given the smoke, that is the expected outcome. The
  same rule is then applied to the odds-normalised sum; if it fails too, pairwise
  composition is not pursued beyond reporting. If the swap bound is at least half the
  base error (ratio >= 0.5), no commutative estimator can rescue both orders and that
  is reported as the ceiling.

NEW ARM ``add_odds``, the odds-normalised sum. In the pair encode [prefix][j][i] the
  attention mass m_j that each token of i puts on j's span is recorded per layer
  (mean over heads; a forward hook on q_proj, core.py is unchanged). Odds
  o_j = m_j / (1 - m_j). For predecessors S: w_j = [o_j / (1 + sum_{l in S} o_l)] / m_j
  = 1 / ((1 - m_j)(1 + sum o_l)), which is finite at m_j = 0; m is clamped at 1 - 1e-6.
  Assembled K/V = base + sum_j w_j * d_raw(i|j), per token and per layer. With one
  predecessor w = 1. For a single attention with fixed queries, keys and values this is
  exact for any number of sources (test O2; on the real model, per head, at layer 0:
  test O7). It is NOT exact for the model: masses are averaged over heads, later
  layers compound, and in the full prompt later passages have read earlier ones.
  A choice made by the implementer, before any result: the K/V of layer l are produced
  by the attention of layers BELOW l, so layer l is weighted with the mean mass over
  layers 0..l-1 (layer 0 has no delta). The literal same-layer reading (layer l's own
  mass) is kept as a residual-only diagnostic, ``odds_same``; it does not answer.
  ``add_odds_top2``: the two predecessors with the largest mean mass (hence odds),
  weights normalised within those two. Both need NO gap-only control encode.
  The true-gap scheme gets ``odds_tg`` (residual only).

What is cut to pay for it, and said so: the answering arms add_top2, add_cg_all,
  add_all_tg, add_mean_tg and add_top1_tg are dropped (their residuals stay; true-gap
  residuals only on the graph items, where passages are short). The positional reading
  rule above now rests on the residuals and on add_gap's F1. E on A's items goes from
  20 to 12 per dataset (pair encodes dominate there; it only checks residuals at A's
  context length). Arms that answer on the graph items and on A's items: full, rerot,
  blend15, shared, add_all, add_mean, add_top1, add_gap, add_odds, add_odds_top2. On
  B2: full, shared, add_all, add_mean, add_top1, add_odds, add_odds_top2.

CRITERIA, fixed by the author before any result (the operational rules in brackets
were chosen by the implementer on the same day, also before any result, and can be
tightened by the author before the 3B run but not after):
  (i) In the upper layers the composed cache must be clearly closer to the truth than
      the base alone. [Primary arm: add_odds. Two places: the gate (dependent triples,
      reserved positions) and E(a) on the graph items (real prompts, adjacent scheme).
      In each, R = sqrt(error of the arm / error of the base), squared errors summed
      over the upper layers (gate: over triples; graph: mean over items of the
      layer-mean relative residual), paired bootstrap over triples / items. "Closer":
      the 95 % CI of R entirely below 1, for K and for V. "Clearly": in addition
      R^2 <= 0.5, the squared error at least halved. Both places must hold. add_all,
      add_mean, add_top1 and oracle1 are reported by the same rule for comparison.]
  (ii) At zero online token recompute it must recover at least half of the paired
      rerot -> full F1 gap, or match blend15 at lower online cost. [Graph items,
      primary subset, add_odds. Recovery = (F1_arm - F1_rerot) / (F1_full - F1_rerot),
      point estimate >= 0.5, bootstrap CI shown; only defined if the CI of
      F1_full - F1_rerot excludes 0, otherwise the criterion is undecidable on these
      items and reported as such. "Matches blend15": the CI of F1(arm) - F1(blend15)
      lies above -0.03 (the margin already used in C1). The add_* arms recompute no
      context token online (flops_frac 0 against blend15's 0.19), but they are not
      free online: i-1 delta tensors per passage are read, re-rotated and summed, 1 or
      2 for the top-k arms. Those counts are reported; their wall time is not measured
      separately, and pair creation is offline cost, reported as before. On A's
      items (24) the same numbers are shown without a verdict: no power.]
  (iii) One or two deltas per passage must give nearly the same as all. [The CI of
      F1(add_odds_top2) - F1(add_odds) and of F1(add_top1) - F1(add_odds) on the same
      items lies inside +-0.03; next to it the upper-layer residual ratio of top-2 to
      all. If (ii) fails for add_odds this is reported without a verdict.]
  The three are gates in sequence, not a family of tests; no multiplicity correction.
  B2 (few-shot): accuracy per arm vs full and vs shared as before, plus the residual
  table with the new variants.

E-DYN, dynamic few-shot (where pairs recur). Pool of 64 TREC train demos
  (class-balanced, the first 64 of B2's sampling order). For each of 200 test
  questions (the first 200 of B2's test sample) two assemblies of k = 8 demos: RANDOM
  (a fixed-seed subset, in sampled order) and NEAREST (the 8 demos with the largest
  Jaccard similarity of lower-cased word sets to the question, most similar last).
  Arms: full, shared (base only), add_odds, add_top1, all from one pair store per
  worker keyed by the token ids of (i, j): the adjacent scheme makes a pair's delta
  independent of where the two demos sit. Reported per condition: accuracy per arm
  (Wilson), paired differences vs full, vs shared and add_odds - add_top1 (bootstrap
  over questions), the residual table; and the recurrence, from the logged demo
  orders over the WHOLE run (not per worker): prompt assemblies, pair uses (28 per
  assembly), distinct ordered pairs, uses per distinct pair, the fraction of pair
  uses already seen earlier in question order (hit rate; also over the second half),
  the cumulative curve, against the 64 * 63 pairs of an order-free store. Descriptive
  break-even, in token-forwards: a cold assembly costs (k-1)/2 context encodes in pair
  encodes, so the store beats recomputing the 8 demos only at a hit rate above
  1 - 2/(k-1) = 0.71 (add_top1 also needs the gap-only controls to rank, about twice
  that). No threshold is attached to accuracy here; the F1 criteria above decide.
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


def poisson_binomial_sf(k, ps):
    """P(X >= k) for X = a sum of independent Bernoulli(p_i) with UNEQUAL p_i: the exact
    distribution by convolution. (An exact binomial at the mean p is not this tail: the
    Poisson-binomial has the smaller variance.)"""
    dist = np.ones(1)
    for p in ps:
        dist = np.convolve(dist, [1.0 - p, p])
    k = int(k)
    return 1.0 if k <= 0 else 0.0 if k > len(ps) else float(min(1.0, dist[k:].sum()))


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
            if arm.startswith("add_"):   # E's add_* arms: delta reads and sums were never timed (logged as 0)
                e["t_rel"] = None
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


def _given_full_new(items, arm, field="label"):
    valid = [it for it in items if it["arms"]["full"].get(field) == "new"]
    labs = [it["arms"][arm][field] for it in valid]
    p, n01, n10 = mcnemar_p([it["arms"]["full"][field] == "new" for it in items],
                            [it["arms"][arm][field] == "new" for it in items])
    return {"n_full_new": len(valid), "new": wilson(labs.count("new"), len(labs)),
            "leak": wilson(labs.count("old") + labs.count("both"), len(labs)),
            "neither": wilson(labs.count("neither"), len(labs)),
            "mcnemar_new_p": p, "only_arm_new": n01, "only_full_new": n10}


def analyze_labels(rows):
    """C2 / C3: label rates per arm and stale vs full. Groups: pooled, per family and,
    for C3, per family AND direction (``length: short -> sentence``): the two directions
    are never pooled for the reading, because "ignored the header" looks like a leak in
    one direction and like obedience in the other."""
    out = {}
    groups = {"pooled": rows}
    for r in rows:
        groups.setdefault(r["family"], []).append(r)
        if "class_new" in r:
            groups.setdefault(f"{r['family']}: {r['class_old']} -> {r['class_new']}", []).append(r)
    ref_arms = ("full", "old", "default")
    for name, items in sorted(groups.items()):
        arms = {}
        for arm in items[0]["arms"]:
            labs = [it["arms"][arm]["label"] for it in items]
            arms[arm] = {"counts": {l: labs.count(l) for l in ("new", "old", "both", "neither")},
                         "new": wilson(labs.count("new"), len(labs)),
                         "kl_full": float(np.mean([it["arms"][arm]["kl_full"] for it in items])),
                         "same_text": float(np.mean([it["arms"][arm]["same_text"] for it in items]))}
            if "format" in items[0]["arms"][arm]:
                fm = [it["arms"][arm]["format"] for it in items]
                arms[arm]["formats"] = {f: fm.count(f) for f in sorted(set(fm))}
        e = {"n": len(items), "arms": arms}
        e["n_full_new"] = sum(it["arms"]["full"]["label"] == "new" for it in items)
        for arm in items[0]["arms"]:
            if arm in ref_arms:
                continue
            e[f"{arm}_given_full_new"] = _given_full_new(items, arm)
            if "label_lenient" in items[0]["arms"][arm]:   # C2: any name token counts
                e[f"{arm}_lenient"] = _given_full_new(items, arm, "label_lenient")
            if "default" in items[0]["arms"]:
                # C3: leak that the default format cannot explain. Keep the items where the
                # neutral-header answer is NOT in the old instruction's class: there an
                # old-format answer is not "the model's default", it is the old instruction.
                clean = [it for it in items if it["arms"]["default"]["label"] != "old"
                         and it["arms"]["full"]["label"] == "new"]
                labs = [it["arms"][arm]["label"] for it in clean]
                e[f"{arm}_leak_beyond_default"] = {
                    "n_default_is_old": sum(it["arms"]["default"]["label"] == "old" for it in items),
                    "new": wilson(labs.count("new"), len(labs)),
                    "leak": wilson(labs.count("old") + labs.count("both"), len(labs))}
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
    out = {"A": {}, "contrasts": {}, "curve": {}, "B2": {}, "B2_vs_shared": {}, "B2_vs_token_dial": {},
           "B2_flops": {}}
    if qa:
        out["A"] = {s: analyze_a(qa, s) for s in ("primary", "all")}
        prim = [r for r in qa if _primary(r)]
        arms = list(qa[0]["arms"])
        splits = [a for a in arms if a.startswith("split") and "b" not in a]
        sblend = [a for a in arms if a.startswith("split") and "b" in a]
        if prim:
            idx = _idx(len(prim))
            fl = {a: float(_g(prim, a, "flops_frac").mean()) for a in arms}
            tok = "shared_blend15"    # token dial on the SAME base cache as the split arms
            primary, cons = None, []
            if tok in arms and splits:
                eq = min(splits, key=lambda a: abs(fl[a] - fl[tok]))
                primary = (eq, tok)
            cons += [(a, "shared") for a in splits + sblend + [tok] if "shared" in arms and a in arms]
            if "blend15" in arms and splits:  # link to the 2026-12-01 results; the BASE differs too
                eqb = min(splits, key=lambda a: abs(fl[a] - fl["blend15"]))
                cons.append((eqb, "blend15"))
                if tok in arms:
                    cons.append((tok, "blend15"))   # same dial, shared vs rerot base
            cons += [(a, tok) for a in sblend if tok in arms]
            cons += [(a, a.split("b")[0]) for a in sblend if a.split("b")[0] in arms]
            ps = {}
            for a, ref in ([primary] if primary else []) + cons:
                key = f"{a} - {ref}"
                out["contrasts"][key] = {**paired(prim, a, ref, idx=idx), "flops": [fl[a], fl[ref]],
                                         "primary": (a, ref) == primary}
                if (a, ref) != primary:
                    ps[key] = out["contrasts"][key]["f1"]["wilcoxon_p"]
            for key, p in holm(ps).items():   # Holm over the SECONDARY contrasts only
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
        out["B2_vs_token_dial"] = b2_vs(b2, "shared_blend15")
        out["B2_flops"] = _b2_extra(b2, "flops_frac")
    return out


def _centre(sc):
    """Remove row and column effects from an m x m score matrix with an empty diagonal:
    least-squares fit of s_ij = mu + r_i + c_j on the off-diagonal entries; returns the
    residual matrix (None on the diagonal) and the fraction of variance left."""
    m = len(sc)
    ij = [(i, j) for i in range(m) for j in range(m) if i != j]
    y = np.array([sc[i][j] for i, j in ij], float)
    X = np.zeros((len(ij), 1 + 2 * m))
    X[:, 0] = 1
    for t, (i, j) in enumerate(ij):
        X[t, 1 + i] = 1
        X[t, 1 + m + j] = 1
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    out = [[None] * m for _ in range(m)]
    for t, (i, j) in enumerate(ij):
        out[i][j] = float(res[t])
    return out, float(res.var() / max(y.var(), 1e-30))


def _rank_of(vals, key, larger_first=True):
    v = vals[key]
    return 1 + sum((x > v) if larger_first else (x < v) for x in vals.values())


def _graph_block(mats, golds, lens):
    """Statistics of one score matrix family over items. ``mats``: list of m x m
    matrices (row = receiving passage i, col = the passage j before it)."""
    from scipy.stats import spearmanr

    pct = lambda rank, n: (rank - 1) / max(1, n - 1)
    acc = defaultdict(list)
    S, Li, Lj = [], [], []
    for sc, g, n in zip(mats, golds, lens):
        m = len(sc)
        j, i = g   # j earlier, i later in the prompt
        full = all(sc[a][b] is not None for a in range(m) for b in range(m) if a != b)
        # directed, WITHIN ROW i (the receiver and its normalisation are fixed): is the earlier
        # gold the top-1 among the predecessors of the later gold. Needs only j < i.
        if i >= 2 and all(sc[i][x] is not None for x in range(i)):
            acc["d_hit"].append(max(range(i), key=lambda x: sc[i][x]) == j)
            acc["d_chance"].append(1 / i)
            acc["d_short"].append(min(range(i), key=lambda x: n[x]) == j)
            acc["d_long"].append(max(range(i), key=lambda x: n[x]) == j)
        if not full:
            continue
        pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
        for a in range(m):
            for b in range(m):
                if a != b:
                    S.append(sc[a][b]); Li.append(n[a]); Lj.append(n[b])
        cen, left = _centre(sc)
        acc["var_left"].append(left)
        sym = {(a, b): (sc[a][b] + sc[b][a]) / 2 for a, b in pairs}
        csym = {(a, b): (cen[a][b] + cen[b][a]) / 2 for a, b in pairs}
        r_raw, r_cen = _rank_of(sym, tuple(g)), _rank_of(csym, tuple(g))
        acc["sym_pct"].append(pct(r_raw, len(pairs))); acc["sym_hit"].append(r_raw == 1)
        acc["cen_pct"].append(pct(r_cen, len(pairs))); acc["cen_hit"].append(r_cen == 1)
        acc["cen_rr"].append(1 / r_cen)
        acc["chance"].append(1 / len(pairs))
        # row test on the full matrix: for each gold as the receiver, is the other gold its
        # top-1 partner among all m-1 others (centred scores; chance 1/(m-1))
        acc["row_hit"].append(np.mean([max((x for x in range(m) if x != a), key=lambda x: cen[a][x]) == b
                                       for a, b in ((i, j), (j, i))]))
        acc["row_chance"].append(1 / (m - 1))
    out = {}
    if acc["d_hit"]:
        k, nn, ch = int(sum(acc["d_hit"])), len(acc["d_hit"]), float(np.mean(acc["d_chance"]))
        out["directed"] = {"top1": wilson(k, nn), "chance": ch, "null": "poisson-binomial",
                           "null_p": poisson_binomial_sf(k, acc["d_chance"]),
                           "shortest_predecessor_baseline": wilson(sum(acc["d_short"]), nn),
                           "longest_predecessor_baseline": wilson(sum(acc["d_long"]), nn)}
    if acc["cen_pct"]:
        nn, ch = len(acc["cen_pct"]), float(np.mean(acc["chance"]))
        k = int(sum(acc["cen_hit"]))
        out["n_full"] = nn
        out["centred"] = {"top1": wilson(k, nn), "chance": ch, "null": "poisson-binomial",
                          "null_p": poisson_binomial_sf(k, acc["chance"]),
                          "mrr": float(np.mean(acc["cen_rr"])), "rank_percentile": boot_mean(acc["cen_pct"])}
        out["symmetric_uncentred"] = {"top1": wilson(sum(acc["sym_hit"]), nn), "chance": ch,
                                      "rank_percentile": boot_mean(acc["sym_pct"])}
        out["row_test_centred"] = {**boot_mean(acc["row_hit"]), "chance": float(np.mean(acc["row_chance"]))}
        out["variance_left_after_row_col"] = float(np.mean(acc["var_left"]))
        a, b = spearmanr(S, Li), spearmanr(S, Lj)
        out["spearman_len_receiver"] = {"rho": float(a[0]), "p": float(a[1])}
        out["spearman_len_predecessor"] = {"rho": float(b[0]), "p": float(b[1])}
    return out


def gold_pair_stats(rows):
    """E(b): do the two gold supporting passages stand out in the delta-norm graph?
    (amended 2026-12-02: the per-receiver normalisation makes score(i|j) mostly a
    function of len(i), and gold paragraphs are short.)"""
    use = [r for r in rows if r.get("scores") and r.get("gold")]
    if not use:
        return {}
    golds, lens = [tuple(r["gold"]) for r in use], [r["chunk_tokens"] for r in use]
    out = {"n": len(use)}
    for name, field in (("content", "scores"), ("raw", "scores_raw"), ("gap_only", "scores_gap"),
                        ("true_gap", "scores_tg")):
        if all(r.get(field) for r in use):
            out[name] = _graph_block([r[field] for r in use], golds, lens)
    # length-only baselines for the symmetric rank, in BOTH directions
    pct = {"shortest": [], "longest": []}
    hit = {"shortest": [], "longest": []}
    for g, n in zip(golds, lens):
        m = len(n)
        tot = {(a, b): n[a] + n[b] for a in range(m) for b in range(a + 1, m)}
        for lab, larger in (("shortest", False), ("longest", True)):
            r = _rank_of(tot, g, larger_first=larger)
            pct[lab].append((r - 1) / max(1, len(tot) - 1))
            hit[lab].append(r == 1)
    out["length_baselines"] = {lab: {"top1": wilson(sum(hit[lab]), len(use)), "rank_percentile": boot_mean(pct[lab])}
                               for lab in pct}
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
        mean = lambda k: float(np.mean([p.get(k, float("nan")) for p in pr]))
        out["offline"] = {"pairs_used_mean": mean("n_used"), "x_ctx_mean": mean("x_ctx"),
                          "pairs_order_free_mean": mean("n_order_free"),
                          "x_ctx_order_free_mean": mean("x_ctx_order_free"),
                          "storage_copies_all_mean": mean("storage_copies_all"),
                          "storage_copies_top1_mean": mean("storage_copies_top1"),
                          "storage_copies_top2_mean": mean("storage_copies_top2"),
                          "pairs_encoded_adj_mean": mean("n_adj"), "gap_encodes_mean": mean("n_gap"),
                          "pairs_encoded_tg_mean": mean("n_tg"),
                          "online_delta_loads_all_mean": mean("online_delta_loads_all"),
                          "online_delta_loads_top1_mean": mean("online_delta_loads_top1"),
                          "online_delta_loads_top2_mean": mean("online_delta_loads_top2"),
                          "t_adj_mean_s": mean("t_adj"), "t_tg_mean_s": mean("t_tg")}
    return out


def upper_layers(n_layers):
    """The layers reported one by one in E: the top third (24-35 of 36)."""
    return list(range(round(2 * n_layers / 3), n_layers))


def _ratio(num, den, idx):
    """sqrt(sum num / sum den) over units, paired bootstrap (the same resample for both)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() <= 0:
        return dict(ratio=float("nan"), lo=float("nan"), hi=float("nan"), n=len(num))
    b = np.sqrt(num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-300))
    return dict(ratio=float(math.sqrt(num.sum() / den.sum())), lo=float(np.percentile(b, 2.5)),
                hi=float(np.percentile(b, 97.5)), n=len(num))


GATE_EST = ("sum", "mean", "odds", "odds_same")


def _gate_block(rows, scheme, layers, x, idx):
    """One table cell: triples ``rows``, ``fixed`` or ``packed`` numbers, a layer set,
    K or V. Ratios are ||error|| / ||F_AB - F_0|| (root of sums over triples)."""
    s = lambda r, k: sum(r[scheme][x][k][l] for l in layers)
    den = [s(r, "base") for r in rows]
    true = [s(r, "true") for r in rows]
    out = {"n": len(rows), "den_abs": float(math.sqrt(np.mean(den))) if rows else float("nan"),
           "den_rel": float(math.sqrt(sum(den) / max(sum(true), 1e-300))) if rows else float("nan"),
           "ratios": {}}
    have = lambda k: bool(rows) and k in rows[0][scheme][x]
    for k in GATE_EST:
        if have(k):
            out["ratios"][k] = _ratio([s(r, k) for r in rows], den, idx)
    par = "oracle_parent" if scheme == "fixed" else "oracle_parent_packed"
    out["ratios"]["single_oracle"] = _ratio([s(r, "p" + (r.get(par) or r["oracle_parent"])) for r in rows], den, idx)
    if have("swap"):   # commutative lower bound, and the worse of the two orders for the estimates
        out["ratios"]["swap_bound"] = _ratio([s(r, "swap") for r in rows], den, idx)
        for k in ("sum", "odds"):
            out["ratios"][f"{k}_worse_order"] = _ratio([max(s(r, k), s(r, "ba_" + k)) for r in rows], den, idx)
    for k in ("place0", "placeA", "placeB"):
        if have(k):
            out["ratios"][k] = _ratio([s(r, k) for r in rows], den, idx)
    return out


def gate_stats(rows):
    """E0, the gate test. Per group of triples (dep / ctrl / all), position scheme
    (fixed = reserved, packed) and K / V: the upper layers aggregated, each upper layer
    alone, and all layers aggregated."""
    rows = [r for r in rows if r.get("part", "GATE") == "GATE"]
    if not rows:
        return {}
    L = rows[0]["n_layers"]
    up = upper_layers(L)
    out = {"n": {}, "n_layers": L, "upper_layers": up, "groups": {}}
    for grp in ("dep", "ctrl", "all"):
        sel = [r for r in rows if grp == "all" or r["kind"] == grp]
        out["n"][grp] = len(sel)
        g = {}
        for scheme in ("fixed", "packed"):
            ss = [r for r in sel if r.get(scheme)]
            if not ss:
                continue
            idx = _idx(len(ss))
            g[scheme] = {"n": len(ss)}
            for x in ("k", "v"):
                g[scheme][x] = {"upper": _gate_block(ss, scheme, up, x, idx),
                                "all": _gate_block(ss, scheme, range(L), x, idx),
                                "by_layer": {str(l): _gate_block(ss, scheme, [l], x, idx) for l in up}}
        if grp == "dep" and sel:
            g["oracle_is_bridge"] = wilson(sum(r["oracle_parent"] == r.get("bridge_slot") for r in sel), len(sel))
        out["groups"][grp] = g
    # the pre-registered reading: dependent triples, reserved positions, upper layers
    dep = out["groups"]["dep"].get("fixed")
    if dep:
        rat = lambda k, x: dep[x]["upper"]["ratios"][k]
        v = {}
        for k in ("sum", "mean", "odds"):
            v[k] = {x: bool(rat(k, x)["hi"] < 1) for x in ("k", "v")}                       # closer than base
            v[k + "_clearly"] = {x: bool(rat(k, x)["hi"] < 1 and rat(k, x)["ratio"] ** 2 <= 0.5) for x in ("k", "v")}
        v["swap_bound_at_least_half_base"] = {x: bool(rat("swap_bound", x)["ratio"] >= 0.5) for x in ("k", "v")}
        out["verdict"] = v
    return out


def report_gate(g):
    if not g:
        return
    up, L = g["upper_layers"], g["n_layers"]
    print(f"\n== E0 GATE TEST: D after A and B, {g['n']['dep']} dependent + {g['n']['ctrl']} control triples, "
          f"layers {up[0]}-{up[-1]} of {L} ==", flush=True)
    print("   ratio = ||error of the estimate|| / ||F_AB - F_0|| over D's rows (root of sums over triples), "
          "paired bootstrap 95% CI.\n   sum: I = F_AB - F_A - F_B + F_0 (plain sum of deltas); mean: half of each "
          "delta; odds: odds-normalised sum;\n   single: best single parent (oracle); swap: ||F_AB - F_BA|| / 2 = "
          "lower bound for ANY commutative estimator.\n   |den| = RMS over triples of ||F_AB - F_0||; rel = that "
          "norm relative to ||F_AB||.")
    c = lambda e: "n/a" if not e or math.isnan(e["ratio"]) else f"{e['ratio']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]"
    for scheme, lab in (("fixed", "RESERVED positions"), ("packed", "PACKED positions (smaller set)")):
        for grp in ("dep", "ctrl"):
            b = g["groups"][grp].get(scheme)
            if not b:
                continue
            print(f"  -- {lab}, {grp} (n={b['n']})")
            cols = ["sum", "mean", "odds", "single_oracle"] + (["swap_bound"] if scheme == "fixed" else [])
            print(f"     {'':3s}{'layers':>7s} {'|den|':>9s} {'rel':>6s}  " + "  ".join(f"{k:>22s}" for k in cols))
            for x in ("k", "v"):
                cells = [("upper", b[x]["upper"]), ("all", b[x]["all"])] + [(l, e) for l, e in b[x]["by_layer"].items()]
                for name, e in cells:
                    print(f"     {x.upper():3s}{name:>7s} {e['den_abs']:9.3f} {e['den_rel']:6.3f}  "
                          + "  ".join(f"{c(e['ratios'].get(k)):>22s}" for k in cols))
            e = b["v"]["upper"]["ratios"]
            if scheme == "fixed":
                print(f"     worse of the two orders, V upper: sum {c(e.get('sum_worse_order'))}, odds "
                      f"{c(e.get('odds_worse_order'))}; odds with the same-layer mass (diagnostic): K "
                      f"{c(b['k']['upper']['ratios'].get('odds_same'))} V {c(e.get('odds_same'))}")
            else:
                print(f"     placement, ||F_x(packed) - F_x(reserved)|| / ||F_AB - F_0(packed)||, upper: "
                      + "; ".join(f"{x.upper()} " + ", ".join(f"{k[5:]} {c(b[x]['upper']['ratios'].get(k))}"
                                                              for k in ("place0", "placeA", "placeB"))
                                  for x in ("k", "v")))
    ob = g["groups"]["dep"].get("oracle_is_bridge")
    if ob:
        print(f"  oracle single parent is the bridge paragraph in {_w(ob)} of the dependent triples")
    v = g.get("verdict")
    if v:
        yn = lambda d: f"K {'yes' if d['k'] else 'NO'}, V {'yes' if d['v'] else 'NO'}"
        print("  PRE-REGISTERED READING (dependent triples, reserved positions, upper layers; closer = CI of the "
              "ratio entirely below 1; clearly = and squared error at least halved):")
        for k in ("sum", "mean", "odds"):
            print(f"    {k:5s} closer than the base alone: {yn(v[k])}; clearly: {yn(v[k + '_clearly'])}")
        print(f"    swap bound at least half the base error (no commutative estimator can rescue both orders): "
              f"{yn(v['swap_bound_at_least_half_base'])}", flush=True)


def recurrence(orders):
    """How often an ORDERED pair of demos recurs across prompt assemblies. ``orders``:
    one list of pool ids per assembly, in prompt order; the pair (i | j) is used
    whenever j stands before i."""
    seen, pools = set(), set()
    uses = hits = hits2 = uses2 = 0
    curve = []
    half = len(orders) // 2
    for t, o in enumerate(orders):
        pools.update(o)
        for a in range(len(o)):
            for b in range(a):
                p = (o[a], o[b])
                uses += 1
                hit = p in seen
                hits += hit
                if t >= half:
                    uses2 += 1
                    hits2 += hit
                seen.add(p)
        curve.append([t + 1, len(seen)])
    step = max(1, len(curve) // 20)
    n = len(pools)
    return {"assemblies": len(orders), "pair_uses": uses, "distinct_ordered": len(seen),
            "distinct_unordered": len({frozenset(p) for p in seen}),
            "uses_per_distinct": uses / max(1, len(seen)), "hit_rate": hits / max(1, uses),
            "hit_rate_second_half": hits2 / max(1, uses2), "demos_seen": n, "order_free_store": n * (n - 1),
            "curve": [c for i, c in enumerate(curve) if (i + 1) % step == 0 or i == len(curve) - 1]}


def dyn_stats(rows):
    """E-DYN: accuracy per arm and condition, paired differences, residuals, recurrence."""
    out = {}
    for cond in sorted({r["cond"] for r in rows}):
        sel = sorted((r for r in rows if r["cond"] == cond), key=lambda r: r["i"])
        arms = list(sel[0]["arms"])
        idx = _idx(len(sel))
        c = lambda a, f="correct": np.array([float(r["arms"][a][f]) for r in sel])
        e = {"n": len(sel), "k": sel[0]["k"], "n_pool": sel[0]["n_pool"],
             "ctx_tokens_mean": float(np.mean([r["ctx_tokens"] for r in sel])),
             "acc": {a: wilson(int(c(a).sum()), len(sel)) for a in arms}, "kl_full": {}, "diff": {}}
        for a in arms:
            if a != "full":
                e["kl_full"][a] = float(c(a, "kl_full").mean())
                e["diff"][f"{a} - full"] = boot_mean(c(a) - c("full"), idx)
            if a.startswith("add_"):
                e["diff"][f"{a} - shared"] = boot_mean(c(a) - c("shared"), idx)
        if "add_odds" in arms and "add_top1" in arms:
            e["diff"]["add_odds - add_top1"] = boot_mean(c("add_odds") - c("add_top1"), idx)
        e["resid"] = resid_stats(sel)
        e["recurrence"] = recurrence([r["demos"] for r in sel])
        k = sel[0]["k"]
        e["break_even_hit_rate"] = 1 - 2 / (k - 1) if k > 1 else float("nan")
        e["pairs_encoded_logged"] = int(sum(r["n_new_pairs"] for r in sel))
        e["gap_controls_encoded_logged"] = int(sum(r["n_new_gap"] for r in sel))
        out[cond] = e
    if len(out) > 1:   # one store serves both conditions: the union over the whole run
        allr = sorted(rows, key=lambda r: (r["i"], r["cond"]))
        out["both"] = {"recurrence": recurrence([r["demos"] for r in allr])}
    return out


def resid_upper(rows):
    """Criterion (i) on real prompts: R = sqrt(mean residual(variant) / mean residual(base
    of its scheme)) over the upper layers, paired bootstrap over prompts."""
    rows = [r for r in rows if r.get("resid")]
    if not rows:
        return {}
    L = len(rows[0]["resid"]["base"]["v"])
    up = upper_layers(L)
    idx = _idx(len(rows))
    m = lambda v, x: [float(np.mean([r["resid"][v][x][l] for l in up])) for r in rows]
    out = {"n": len(rows), "upper_layers": up, "variants": {}}
    for v in rows[0]["resid"]:
        ref = "base_tg" if v.endswith("_tg") else "base"
        if v == ref:
            continue
        e = {x: _ratio(m(v, x), m(ref, x), idx) for x in ("k", "v")}
        e["closer"] = bool(e["k"]["hi"] < 1 and e["v"]["hi"] < 1)
        e["clearly"] = bool(e["closer"] and e["k"]["ratio"] ** 2 <= 0.5 and e["v"]["ratio"] ** 2 <= 0.5)
        out["variants"][v] = e
    if "odds" in rows[0]["resid"] and "odds_top2" in rows[0]["resid"]:
        out["top2_over_all"] = {x: _ratio(m("odds_top2", x), m("odds", x), idx) for x in ("k", "v")}
    return out


MARGIN = 0.03   # the non-inferiority / equivalence margin on F1 (as in C1)


def e_criteria(items, gate=None, resid=None):
    """The three criteria of the second amendment, on one set of QA items (primary
    subset, pooled over datasets). Verdicts are booleans or None (= undecidable)."""
    sel = [r for r in items if _primary(r)]
    out = {"n": len(sel)}
    if not sel or "add_odds" not in sel[0]["arms"]:
        return out
    idx = _idx(len(sel))
    f = lambda a: _g(sel, a, "f1")
    d = lambda a, b: boot_mean(f(a) - f(b), idx)
    arms = sel[0]["arms"]
    out["f1"] = {a: float(f(a).mean()) for a in arms}
    out["flops_frac"] = {a: float(_g(sel, a, "flops_frac").mean()) for a in arms}
    # (i)
    g_ok = None if not gate or "verdict" not in gate else all(gate["verdict"]["odds_clearly"].values())
    r_ok = None if not resid or "odds" not in resid.get("variants", {}) else resid["variants"]["odds"]["clearly"]
    out["i"] = {"gate_odds_clearly_closer": g_ok, "resid_odds_clearly_closer": r_ok,
                "met": None if g_ok is None or r_ok is None else bool(g_ok and r_ok)}
    # (ii)
    ii = {}
    if "rerot" in arms:
        for a in ("add_odds", "add_odds_top2", "add_top1", "add_mean", "add_all", "shared"):
            if a in arms:
                ii[a] = {"recovery": recovery(f(a), f("rerot"), f("full"), idx)}
                if "blend15" in arms:
                    ii[a]["vs_blend15"] = d(a, "blend15")
                    ii[a]["matches_blend15"] = bool(ii[a]["vs_blend15"]["lo"] > -MARGIN)
        rec = ii["add_odds"]["recovery"]
        half = bool(rec["frac"] >= 0.5) if rec["reported"] else None
        match = ii["add_odds"].get("matches_blend15")
        # met by either route; if the gap itself is not established and blend15 is not matched: undecidable
        ii["met"] = True if (half or match) else None if half is None else False
        ii["recovery_defined"] = rec["reported"]
    out["ii"] = ii
    # (iii)
    iii = {}
    for a in ("add_odds_top2", "add_top1"):
        if a in arms:
            e = d(a, "add_odds")
            iii[a] = {**e, "within_margin": bool(e["lo"] > -MARGIN and e["hi"] < MARGIN)}
    if resid and "top2_over_all" in resid:
        iii["resid_top2_over_all"] = resid["top2_over_all"]
    iii["met"] = (None if not ii.get("met") else
                  bool(any(iii[a]["within_margin"] for a in ("add_odds_top2", "add_top1") if a in iii)))
    out["iii"] = iii
    return out


def analyze_e(rows):
    out = {}
    gate = gate_stats([r for r in rows if r["part"] == "GATE"])
    if gate:
        out["GATE"] = gate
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
        e["resid_upper"] = resid_upper(items)
        e["criteria"] = e_criteria(items, gate=gate, resid=e["resid_upper"])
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
                               for k in sorted({r["k"] for r in uniq})},
                     "resid_upper": {f"k{k}": resid_upper([r for r in uniq if r["k"] == k])
                                     for k in sorted({r["k"] for r in uniq})}}
    dyn = [r for r in rows if r["part"] == "DYN"]
    if dyn:
        out["DYN"] = dyn_stats(dyn)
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
    if rows.get("F") or rows.get("G"):   # pre-registration and code in analyze_fg
        from .analyze_fg import analyze_f, analyze_g
        if rows.get("F"):
            res["F"] = analyze_f(rows["F"])
        if rows.get("G"):
            res["G"] = analyze_g(rows["G"])
    if rows.get("H"):                    # pre-registration and code in analyze_h
        from .analyze_h import analyze_h
        res["H"] = analyze_h(rows["H"])
    if rows.get("I"):                    # pre-registration and code in analyze_i
        from .analyze_i import analyze_i
        res["I"] = analyze_i(rows["I"])
    if rows.get("J"):                    # pre-registration and code in analyze_j
        from .analyze_j import analyze_j
        res["J"] = analyze_j(rows["J"])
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
                if "formats" in e:
                    print(f"  {'':13s} format classes: {e['formats']}")
            for arm in d["arms"]:
                for key, lab in ((f"{arm}_given_full_new", "strict"), (f"{arm}_lenient", "lenient (any name token)")):
                    e = d.get(key)
                    if e:
                        print(f"  {arm} [{lab}] | full answered new (n={e['n_full_new']}): new {_w(e['new'])}; "
                              f"LEAK (old or both) {_w(e['leak'])}; neither {_w(e['neither'])}; "
                              f"McNemar p {e['mcnemar_new_p']:.3f} (only arm new {e['only_arm_new']}, "
                              f"only full new {e['only_full_new']})")
                e = d.get(f"{arm}_leak_beyond_default")
                if e:
                    print(f"  {arm} | full = new AND the neutral-header answer is not in the old class "
                          f"(default is old-class in {e['n_default_is_old']} of {d['n']}): new {_w(e['new'])}; "
                          f"LEAK {_w(e['leak'])}")
    d = res.get("D", {})
    if d.get("A"):
        for ds, x in d["A"]["primary"].items():
            _a_rows(ds, x, "D on A's items,")
        print("\n== D cost-quality curve (primary subset, both datasets pooled) ==")
        print(f"{'arm':12s} {'flops':>6s} {'t_rel':>6s} {'F1':>6s} {'KL':>8s} {'tf_lp-full':>10s} {'same':>6s} {'V dist':>8s}")
        for arm, e in d["curve"].items():
            print(f"{arm:12s} {e['flops_frac']:6.3f} {e['t_rel']:6.2f} {e['f1']:6.3f} {e['kl_full']:8.4f} "
                  f"{e['tf_lp_minus_full']:+10.3f} {e['same_text']:6.3f} {e['vdist_mean']:8.4f}")
        print("  paired contrasts (primary subset, pooled). PRIMARY = layers dial vs tokens dial on the same "
              "base at equal cost; the rest are secondary, Holm-corrected among themselves:")
        for k, e in d["contrasts"].items():
            tag = "PRIMARY  " if e.get("primary") else "secondary"
            pv = (f"p {e['f1']['wilcoxon_p']:.3f} (uncorrected)" if e.get("primary")
                  else f"p_holm {e['f1'].get('p_holm', float('nan')):.3f}")
            print(f"  {tag} {k:28s} flops {e['flops'][0]:.2f} vs {e['flops'][1]:.2f}  F1 {_ci(e['f1'])} "
                  f"{pv}  tf_lp {_ci(e.get('tf_lp_full'))}")
    if d.get("B2"):
        _b2_table(d["B2"], "D on B2", d.get("B2_vs_shared"), d.get("B2_flops"))
        for k, e in d.get("B2_vs_token_dial", {}).items():
            if "split" in k:
                print(f"  {k:16s} vs shared_blend15 (token dial, same base): {_ci(e)}")
    e = res.get("E", {})
    report_gate(e.get("GATE"))
    for part in ("G", "A"):
        x = e.get(part)
        if not x:
            continue
        for ds, y in x["qa"]["primary"].items():
            _a_rows(ds, y, f"E part {part},")
        for arm, v in x["vs_shared"].get("primary", {}).items():
            print(f"  {arm} - shared: F1 {_ci(v.get('f1'))}  tf_lp {_ci(v.get('tf_lp_full'))}")
        _resid_table(x["resid"], f"E part {part}")
        _resid_upper_table(x.get("resid_upper"), f"E part {part}")
        _criteria(x.get("criteria"), f"E part {part}", verdict=(part == "G"))
        g = x.get("gold_pair")
        if g:
            print(f"\n== E dependency graph (n={g['n']}): do the two gold supporting passages stand out? ==")
            for name in ("content", "raw", "gap_only", "true_gap"):
                b = g.get(name)
                if not b:
                    continue
                print(f"  -- score = {name} delta norm" + (" (PRIMARY)" if name == "content" else ""))
                d_ = b.get("directed")
                if d_:
                    print(f"     directed, within the later gold's row (earlier gold = its top-1 predecessor): "
                          f"{_w(d_['top1'])} vs mean chance {d_['chance']:.3f} (Poisson-binomial p {d_['null_p']:.2g}); "
                          f"baselines: shortest predecessor {_w(d_['shortest_predecessor_baseline'])}, "
                          f"longest {_w(d_['longest_predecessor_baseline'])}")
                if "centred" in b:
                    c_, u_ = b["centred"], b["symmetric_uncentred"]
                    print(f"     row/column-centred symmetric score: top-1 {_w(c_['top1'])} vs chance "
                          f"{c_['chance']:.3f} (Poisson-binomial p {c_['null_p']:.2g}); MRR {c_['mrr']:.3f}; rank percentile "
                          f"{_ci(c_['rank_percentile'])} (0 = top, chance 0.5)")
                    print(f"     row test (centred, each gold's top-1 partner is the other gold): "
                          f"{_ci(b['row_test_centred'])} vs chance {b['row_test_centred']['chance']:.3f}")
                    print(f"     uncentred symmetric score (confounded by length, shown for reference): top-1 "
                          f"{_w(u_['top1'])}; rank percentile {_ci(u_['rank_percentile'])}")
                    print(f"     Spearman(score, len receiver) {b['spearman_len_receiver']['rho']:+.3f}, "
                          f"(score, len predecessor) {b['spearman_len_predecessor']['rho']:+.3f}; variance left "
                          f"after removing row and column means: {b['variance_left_after_row_col']:.3f}")
            for lab, b in g["length_baselines"].items():
                print(f"  length-only baseline, {lab} summed length first: top-1 {_w(b['top1'])}; rank percentile "
                      f"{_ci(b['rank_percentile'])}")
    if e.get("B2"):
        _b2_table(e["B2"]["acc"], "E on B2", e["B2"].get("vs_shared"))
        for k, r in e["B2"]["resid"].items():
            _resid_table(r, f"E on B2 {k}")
            _resid_upper_table(e["B2"].get("resid_upper", {}).get(k), f"E on B2 {k}")
    _dyn_table(e.get("DYN"))


def _rt(e):
    return "n/a" if not e or math.isnan(e["ratio"]) else f"{e['ratio']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]"


def _resid_upper_table(r, title):
    if not r:
        return
    up = r["upper_layers"]
    print(f"  {title}, criterion (i) on real prompts: R = sqrt(residual / residual of the base), layers "
          f"{up[0]}-{up[-1]}, n={r['n']} (closer: CI below 1 for K and V; clearly: and R^2 <= 0.5)")
    for v, e in r["variants"].items():
        print(f"    {v:10s} K {_rt(e['k']):>22s}  V {_rt(e['v']):>22s}  closer {'yes' if e['closer'] else 'no':3s} "
              f"clearly {'yes' if e['clearly'] else 'no'}")
    if "top2_over_all" in r:
        t = r["top2_over_all"]
        print(f"    odds_top2 / odds (sqrt of the residual ratio): K {_rt(t['k'])}  V {_rt(t['v'])}")


def _criteria(c, title, verdict=True):
    if not c or "ii" not in c:
        return
    yn = lambda b: "undecidable" if b is None else "MET" if b else "NOT met"
    print(f"\n== {title}: the three pre-registered criteria (primary subset pooled, n={c['n']})"
          + ("" if verdict else "; shown WITHOUT a verdict: no power on these items") + " ==")
    print("  F1: " + "  ".join(f"{a} {v:.3f}" for a, v in c["f1"].items()))
    if verdict and c["n"] < 30:
        print(f"  NOTE: only {c['n']} items: the rules below are applied mechanically and decide nothing at this n")
    i = c["i"]
    print(f"  (i) add_odds clearly closer than the base in the upper layers: gate {yn(i['gate_odds_clearly_closer'])}, "
          f"real prompts {yn(i['resid_odds_clearly_closer'])}" + (f" -> {yn(i['met'])}" if verdict else ""))
    ii = c["ii"]
    for a, e in ii.items():
        if not isinstance(e, dict):
            continue
        rec = e["recovery"]
        rs = (f"{rec['frac']:.2f} [{rec['lo']:.2f}, {rec['hi']:.2f}]" if rec["reported"]
              else f"undefined (full - rerot {_ci(rec['gap'])})")
        print(f"  (ii) {a:14s} recovery of the rerot -> full F1 gap {rs}; F1 - blend15 {_ci(e.get('vs_blend15'))}"
              + (f", matches blend15 (CI above -{MARGIN}): {'yes' if e.get('matches_blend15') else 'no'}"
                 if "vs_blend15" in e else "")
              + f"; online flops {c['flops_frac'].get(a, float('nan')):.2f} vs blend15 "
                f"{c['flops_frac'].get('blend15', float('nan')):.2f}")
    if verdict and "met" in ii:
        print(f"  (ii) add_odds recovers at least half of the gap, or matches blend15: {yn(ii['met'])}")
    iii = c["iii"]
    for a in ("add_odds_top2", "add_top1"):
        if a in iii:
            print(f"  (iii) F1({a}) - F1(add_odds) {_ci(iii[a])}, inside +-{MARGIN}: "
                  f"{'yes' if iii[a]['within_margin'] else 'no'}")
    if verdict:
        print(f"  (iii) one or two deltas give nearly the same as all: {yn(iii['met'])}"
              + ("" if ii.get("met") else " (no verdict unless (ii) is met)"))


def _dyn_table(d):
    if not d:
        return
    for cond, e in d.items():
        if cond == "both":
            continue
        r = e["recurrence"]
        print(f"\n== E-DYN, {cond} demos: k={e['k']} of a pool of {e['n_pool']}, {e['n']} prompt assemblies, "
              f"context {e['ctx_tokens_mean']:.0f} tokens ==")
        for a, w in e["acc"].items():
            print(f"  {a:10s} acc {_w(w)}" + (f"  KL to full {e['kl_full'][a]:.4f}" if a in e["kl_full"] else ""))
        for k, v in e["diff"].items():
            print(f"  {k:22s} {_ci(v)}")
        print(f"  recurrence: {r['pair_uses']} pair uses over {r['assemblies']} assemblies need "
              f"{r['distinct_ordered']} distinct ordered pairs ({r['distinct_unordered']} unordered) = "
              f"{r['uses_per_distinct']:.2f} uses per pair; hit rate {r['hit_rate']:.3f} "
              f"(second half {r['hit_rate_second_half']:.3f}); an order-free store of the {r['demos_seen']} demos "
              f"seen holds {r['order_free_store']} pairs. Break-even hit rate against recomputing the "
              f"{e['k']} demos: {e['break_even_hit_rate']:.2f}")
        print("  distinct pairs after n assemblies: " + " ".join(f"{a}:{b}" for a, b in r["curve"]))
        _resid_table(e["resid"], f"E-DYN {cond}")
    if "both" in d:
        r = d["both"]["recurrence"]
        print(f"\n  E-DYN, both conditions on one store: {r['pair_uses']} pair uses, {r['distinct_ordered']} "
              f"distinct ordered pairs, hit rate {r['hit_rate']:.3f} (second half {r['hit_rate_second_half']:.3f})")


def _resid_table(r, title):
    if not r:
        return
    print(f"\n== {title}: additivity residual, relative squared error to the true K/V (n={r['n']} prompts) ==")
    for v, x in r["variants"].items():
        print(f"  {v:10s} K {x['k']['mean']:.4f}  V {x['v']['mean']:.4f}"
              + (f"   V - base {_ci(x['v_minus_base'], 4)}" if "v_minus_base" in x else ""))
    if "offline" in r:
        o = r["offline"]
        print(f"  offline, pair encodes per prompt: {o['pairs_used_mean']:.1f} for THIS passage order "
              f"(= {o['x_ctx_mean']:.2f} x one context encode, in tokens); {o['pairs_order_free_mean']:.1f} for a "
              f"store that serves any order (= {o['x_ctx_order_free_mean']:.1f} x). The content score needs one "
              f"gap-only encode per pair on top (x2). top1/top2 still need every pair encoded to rank them.")
        print(f"  storage of the order-free store, in copies of the base K/V per passage: "
              f"{o['storage_copies_all_mean']:.1f} (all deltas), {o['storage_copies_top2_mean']:.1f} (top-2 kept), "
              f"{o['storage_copies_top1_mean']:.1f} (top-1 kept)")
        if not math.isnan(o.get("online_delta_loads_all_mean", float("nan"))):
            print(f"  ONLINE work of the add_* arms (no token is recomputed): delta tensors read, re-rotated and "
                  f"summed per prompt: {o['online_delta_loads_all_mean']:.1f} (all / mean / odds), "
                  f"{o['online_delta_loads_top2_mean']:.1f} (top-2), {o['online_delta_loads_top1_mean']:.1f} (top-1)")
        print(f"  actually encoded here: {o['pairs_encoded_adj_mean']:.1f} adjacent pairs + "
              f"{o['gap_encodes_mean']:.1f} gap-only controls ({o['t_adj_mean_s']:.1f} s), "
              f"{o['pairs_encoded_tg_mean']:.1f} true-gap pairs ({o['t_tg_mean_s']:.1f} s)")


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
    if res.get("F") or res.get("G"):
        from .analyze_fg import report_fg
        report_fg(res)
    if res.get("H"):
        from .analyze_h import report_h
        report_h(res)
    if res.get("I"):
        from .analyze_i import report_i
        report_i(res)
    if res.get("J"):
        from .analyze_j import report_j
        report_j(res)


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
