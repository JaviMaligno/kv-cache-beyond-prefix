# Results

Full run: Kaggle, Qwen2.5-3B-Instruct, fp16, 2 x T4, 2026-12-01, 117.6 min, 0 answers with
non-finite logits. Full analysis output: `results/full-2026-12-01/summary.txt` and
`analysis.json` (pre-registered analysis in `src/kvreuse/analyze.py`, written before the run).

## A — gap ladder (F1, primary subset: answer in context, no yes/no)

| arm | context recomputed | HotpotQA (n=163) | 2WikiMQA (n=174) |
|---|---|---|---|
| full prefill | 100 % | 0.505 | 0.390 |
| prefix (first chunk exact) | ~88 % | 0.505 | 0.386 |
| naive (no re-rotation) | 0 | 0.316 | 0.276 |
| rerot (RoPE re-rotated) | 0 | 0.304 | 0.290 |
| epic2 / epic16 | 0 / 2-3 % | 0.347 / 0.346 | 0.282 / 0.278 |
| sink / shared (APE-lite) | 0 | 0.329 / 0.339 | 0.263 / 0.276 |
| blend5 | 5 % | 0.371 | 0.305 |
| blend15 | 15 % | 0.407 | 0.371 |

* rerot vs full: -0.201 [-0.273, -0.130] (HotpotQA), -0.100 [-0.174, -0.023] (2Wiki).
* Fixing the position (naive -> rerot) changes nothing measurable.
* blend15 recovers 0.51 [0.22, 0.76] of the rerot gap on HotpotQA and 0.81 [0.16, 1.70] on 2Wiki.

## B1 — same document, different neighbours (HotpotQA, n=200)

Gap F1(full) - F1(rerot) is ~0 with nothing dependent before the answer document
(answer_first: -0.026) and grows when it follows its bridge (+0.046) or a related
paragraph (+0.072 [+0.018, +0.128]). Difference-in-differences bridge vs answer_first
+0.073 [+0.017, +0.133], Wilcoxon p 0.080 (not significant after correction); unrelated
distractors in between (d1/d3/d9) add nothing measurable. Read as a trend.

## B2 — few-shot demos cached independently (TREC coarse, 3 orderings, cluster bootstrap)

| arm | 16 demos | 32 demos |
|---|---|---|
| full | 0.800 | 0.859 |
| rerot | 0.360 | 0.244 |
| sink | 0.308 | 0.314 |
| shared (instruction before each demo) | 0.751 | 0.728 |
| parallel (APE-style shared positions) | 0.702 | 0.653 |
| blend15 | 0.473 | 0.299 |

Well-formed answers fall to 51 % / 36 % under rerot (the model loses the output format).

## Caveats

One 3B model, contexts <= ~6K tokens; EPIC/APE/CacheBlend are simplified re-implementations
(see README); time is not reported as a speed-up, only the fraction of tokens recomputed.

## Validation (Qwen2.5-0.5B-Instruct, CPU, fp32) — `uv run pytest -s tests/`

| check | what it can catch | result |
|---|---|---|
| V0 manual forward vs HF `model()` | forward | max abs logit diff 2.6e-05 |
| V1 one chunk at offset 0, reused vs full | plumbing only (delta 0, no rotation) | max abs logit diff 1.6e-05 |
| V2 encode at p0 vs encode at 0 + rotate p0 (K, all layers) | rotation | rel. 3.4e-06 to 6.5e-05 (p0 = 1 to 4000), within the fp32 RoPE-angle precision measured against an exact fp64 rotation |
| V3 rerot + recompute all context tokens vs full | plumbing only (every row overwrites its own slot) | max abs logit diff 1.7e-05 (epic and blend paths) |
| V4 deviation profile (2 chunks) | rotation at layer 0 | rerot: layer 0 exact, layers >= 1 deviate; naive: layer-0 K off by rotation, V exact |
| V5 assembled cache -> DynamicCache -> HF forward vs manual | forward on a reused cache | max abs logit diff 1.5e-05 |
| T1 recompute a scattered subset on the exact full cache | partial path (fixed point) | max abs KV diff 1.5e-05 |
| T2 exact [prefix+chunk 1], re-rotated chunks 2-3, recompute only 2-3 vs full | partial path reading reused rows | logits 2.3e-05, KV 4.7e-05 |
| T2b recompute in place vs append | partial path | 0.0 |
| T3 context cache reused across questions vs fresh | B2 reuse | 0.0 |
| T4 blend15: unselected rows keep rerot KV at layers > 1; all rows exact at layers <= 1 | CacheBlend-lite selection | 0.0 and 3.1e-05 |
| T5 recompute chunk 2 over re-rotated chunk 1 vs encoded together (p0 = 13, 900) | rotation through the partial path | rel. 2.7e-07, 2.8e-06 |
| sink / parallel arms; answer_first reuse range; non-finite flag in greedy | new arms | pass |

Mutation check (rerotate patched to rotate by −delta): V1, T1 and T2 still pass (they
do not exercise rotation, by design); V4, T5 and the sink/parallel test fail.

## Experiment A — gap ladder (LongBench hotpotqa, 2wikimqa; 200 each)

Primary subset: answer_in_context (163 hotpotqa, 174 2wikimqa). Differences are paired,
with bootstrap 95 % CIs (see the README's pre-registered analysis).

| arm | hotpotqa F1 | 2wikimqa F1 | F1 − full [CI] | KL(full ‖ arm) | frac recomputed | flops frac |
|---|---|---|---|---|---|---|
| full | | | | | 1 | 1 |
| prefix | | | | |  |  |
| naive | | | | | 0 | 0 |
| rerot | | | | | 0 | 0 |
| epic2 | | | | |  |  |
| epic16 | | | | |  |  |
| sink | | | | | 0 | 0 |
| shared | | | | | 0 | 0 |
| blend5 | | | | |  |  |
| blend15 | | | | |  |  |

Per-layer K/V cosine distance profiles and sink attention mass: _to add_.

## Experiment B1 — same document, different neighbours (HotpotQA distractor, 200)

Both supporting paragraphs are in every condition. Read the gap columns and the
difference-in-differences, not raw F1 across conditions.

| condition | full F1 | gap rerot | gap sink | gap shared | gap blend15 | answer-doc V distance (rerot) |
|---|---|---|---|---|---|---|
| answer_first | | | | | | |
| bridge | | | | | | |
| bridge_d1 | | | | | | |
| bridge_d3 | | | | | | |
| bridge_d9 | | | | | | |
| bridge_rel | | | | | | |

| contrast (DiD of the gap, paired) | rerot | sink | shared | blend15 |
|---|---|---|---|---|
| bridge − answer_first | | | | |
| bridge − bridge_d1 | | | | |
| bridge − bridge_d9 | | | | |
| bridge_rel − bridge_d1 | | | | |

## Experiment B2 — few-shot ICL (TREC coarse, 300 questions, 3 orderings)

Strict accuracy (first line is exactly one label), pooled over orderings; lenient
accuracy and well-formed rate in the analysis output.

| k | full | rerot | sink | shared | parallel | blend15 |
|---|---|---|---|---|---|---|
| 16 | | | | | | |
| 32 | | | | | | |

Reference: APE reports about a 49 % drop for **naive parallel encoding** in ICL; only
the `parallel` arm is that setting (without temperature/scale). The other reuse arms
use sequential re-rotated positions and are not directly comparable to that figure.

## C to J — attempts to reuse beyond the prefix (branch `new-methods`)

Kaggle, Qwen2.5-3B-Instruct, fp16, 2 x T4, 0 answers with non-finite logits in the three
runs: C and D on 2026-12-02 (80.3 min), E on 2026-12-02 (71.7 min), F, G and H on
2026-12-03 (108.3 min). Printed analyses: `results/new-methods-2026-12-03/summary-cd.txt`,
`summary-e.txt`, `summary-fgh.txt` (pre-registered in `src/kvreuse/analyze.py`,
`analyze_fg.py` and `analyze_h.py` before each run). The numbers quoted in the article
section are recomputed from the raw shards by `scripts/article_section_numbers.py`
(output in `results/new-methods-2026-12-03/article-section-numbers.txt`). Differences are
paired, with bootstrap 95 % CIs; QA tables use the primary subset (answer in context, no
yes/no) unless stated.

Summary: one positive result, with a boundary. Reusing the cache of the previous call
when a request id and date before the passages change stayed inside the ±0.03 F1 margin
(C1, and the chained F3); it returned the old answer in 95 % of the valid cases when the
later text depends on the edited block and both candidate answers stay in the passages
(F1, two constructed families). In between, replacing 200 or 800 tokens of prose is
inside the margin only for the mid-prompt 800-token case (F2, n=45: too few to place the
boundary). The mechanism is published (PIE, arXiv 2407.03157; PatchKV, arXiv 2609.26219);
the boundary is what is measured here. None of D, E, G1, G2 and H showed a serving win
under its own criteria on this model; that is not the same as "nothing works" (E's mean
and single delta move the K/V closer to the truth, A's blend15 beats rerot).

An external review of the code and the shards (2026-12-03) found five reporting errors,
fixed in the analysis and re-run on the same shards; the lines it changed are marked
"corrected" below. Its caveats on scope are in the README ("What these results do and do
not show").

### C — stale reuse: `[instructions][header][passages][question]`, the header changes

The passages keep the K/V of the previous call (they read the old header); only the new
header is recomputed.

C1, header edit unrelated to the question (~30 tokens; A's items, n=169):

| arm | context recomputed | F1 | F1 − full [95 % CI] | same text as full | KL(full ‖ arm) |
|---|---|---|---|---|---|
| full | 100 % | 0.451 | | | |
| stale | 0.5 % | 0.450 | −0.001 [−0.009, +0.006] | 0.988 | 0.0037 |
| stale_blend5 | 5.5 % | 0.453 | +0.002 [+0.000, +0.006] | 0.994 | 0.0031 |
| rerot (passages cached alone) | 0.5 % | 0.279 | −0.172 [−0.254, −0.090] | 0.201 | 3.3969 |
| old (previous call's cache, old header) | 0 | 0.444 | −0.007 [−0.023, +0.004] | 0.970 | 0.0041 |

The stale interval is inside the pre-registered ±0.03 margin. Layer-mean V distance of
the reused passages to the true ones: at most 3e-4 at any layer (stale) against up to 0.12 (rerot).

C2, the question asks for the header value that changed (n=200; code, date, name):
full answers the new value in 199/200; among those, stale answers new in 199/199 and
old (or both) in 0/199 (Wilson upper bound 1.9 %). The previous call's cache used as is
answers old in 200/200.

C3, the header changes the answer format (n=100): full follows the new format in 94/100;
among those, stale follows it in 94/94, old format 0/94; same text as full 0.85.

### D — recompute the upper layers of every token instead of some tokens

Lower layers `< k` cached per chunk, layers `k..35` recomputed with full attention
(`splitk`). A's items, both datasets pooled, n=169.

| arm | flops | F1 | KL(full ‖ arm) | same text |
|---|---|---|---|---|
| full | 1.000 | 0.462 | 0 | 1.000 |
| rerot | 0.000 | 0.282 | 3.370 | 0.237 |
| shared | 0.000 | 0.296 | 3.604 | 0.361 |
| blend15 | 0.174 | 0.375 | 2.007 | 0.527 |
| shared_blend15 | 0.174 | 0.414 | 1.665 | 0.550 |
| split6 | 0.833 | 0.432 | 1.167 | 0.657 |
| split12 | 0.667 | 0.376 | 1.701 | 0.550 |
| split18 | 0.500 | 0.346 | 2.931 | 0.479 |
| split24 | 0.333 | 0.290 | 3.537 | 0.367 |
| split30 | 0.167 | 0.286 | 3.621 | 0.361 |
| split12b15 | 0.124 | 0.360 | 2.292 | 0.456 |

* PRIMARY, layers dial vs tokens dial on the same base at equal cost (0.17):
  split30 − shared_blend15 = −0.128 [−0.197, −0.060], p 0.006.
* shared_blend15 − blend15 = +0.039 [−0.008, +0.086] (not significant).
* Few-shot (TREC, 3 orderings): split12 (cost 0.67) matches full (0.853 / 0.850 against
  0.833 / 0.860 for 16 / 32 demos); k32_split18 falls to 0.580 (non-monotonic, unexplained).

### E — pairwise deltas, added up

`KV(D | A, B) ≈ base(D) + delta(D | A) + delta(D | B)`: one cached delta per pair of chunks.

Gate test, D after A and B, 12 dependent triples, layers 24–35, ratio
`‖error of the estimate‖ / ‖F_AB − F_0‖` (1 = no better than the base alone):

| | sum | mean | odds-normalised sum | best single parent | bound for any commutative estimator |
|---|---|---|---|---|---|
| K | 0.850 [0.745, 0.979] | 0.468 [0.412, 0.541] | 0.716 [0.616, 0.840] | 0.494 [0.428, 0.563] | 0.204 [0.160, 0.261] |
| V | 0.876 [0.827, 0.920] | 0.530 [0.494, 0.573] | 0.720 [0.676, 0.766] | 0.569 [0.496, 0.643] | 0.207 [0.175, 0.243] |

Real prompts, HotpotQA distractor, 10 paragraphs, n=113:

| arm | F1 | F1 − full [95 % CI] | KL(full ‖ arm) |
|---|---|---|---|
| full | 0.507 | | |
| rerot | 0.401 | −0.106 [−0.206, −0.009] | 3.767 |
| shared | 0.392 | −0.116 [−0.208, −0.029] | 3.571 |
| blend15 | 0.417 | −0.090 [−0.172, −0.013] | 2.937 |
| add_all (sum of all deltas) | 0.001 | −0.506 [−0.589, −0.426] | 13.966 |
| add_odds | 0.022 | −0.486 [−0.571, −0.403] | 12.817 |
| add_odds_top2 | 0.364 | −0.144 [−0.232, −0.057] | 4.897 |
| add_mean | 0.445 | −0.062 [−0.139, +0.012] | 1.943 |
| add_top1 (one delta) | 0.453 | −0.054 [−0.120, +0.012] | 2.085 |
| add_gap (position-only delta) | 0.403 | −0.105 [−0.201, −0.011] | 3.971 |

The pre-registered criteria (i) additivity and (ii) accuracy are not met. One delta or
the mean is closer to the true K/V than the base (V residual 0.058 / 0.047 against 0.135)
but its F1 gain over rerot is not significant (add_top1 − rerot +0.052 [−0.041, +0.147]);
H tests that observation as its own arm. Few-shot: add_top1 / add_mean 0.850 / 0.844 with
16 demos (full 0.850, shared 0.783) and 0.378 / 0.717 with 32. Dependency graph
from the delta norm: the earlier gold paragraph is the top-scored predecessor of the later
one in 43/119 prompts (mean chance 0.188; p 3.2e-06 against the Poisson-binomial of the
unequal per-prompt chances 1/i — corrected: 6.4e-06 was an exact binomial at the mean
chance), below the shortest-predecessor baseline (50/119). The context time logged for the
add arms was a hard-coded 0, not a measurement: no latency can be read from E.

### F — the boundary of stale reuse

F1, later text depends on the edited block. Valid pair = full answers the new value and
the previous call's cache the old one. Share of valid pairs where the OLD answer comes out:

| family | n | valid | stale | stale_blend5 | stale_blend15 | stale_sel5 |
|---|---|---|---|---|---|---|
| alias (a note defines a code name) | 100 | 91 | 90/91 | 90/91 | 88/91 | 90/91 |
| unit (a note says which currency counts) | 100 | 98 | 90/98 | 83/98 | 70/98 | 84/98 |
| pooled | 200 | 189 | 180/189 = 0.952 [0.912, 0.975] | 173/189 | 158/189 = 0.836 [0.777, 0.882] | 174/189 |
| coref (unusable on this model, 43 % valid) | 100 | 43 | 0/43 | 0/43 | 0/43 | 0/43 |

Paired against stale on the 189 valid pairs (corrected: the printed analysis had the two
discordant cells under each other's label): stale_blend15 removes the old answer in 23
pairs and introduces it in 1 (alias 2 / 0, unit 21 / 1; exact McNemar p < 0.001);
stale_blend5 8 / 1 (p 0.039); stale_sel5 8 / 2 (p 0.11). So the repair helps, mostly in
the unit family and there in one direction (euros → dollars: 40/48 stale, 24/48
stale_blend15; dollars → euros 50/50 and 46/50), and leaves 158/189. stale recomputes
1.6 % of the context, stale_blend15 16.4 %.

The coref family (an early passage names a person, the edit replaces the name) gave the old
name in 0 of 43 valid pairs, but full and old were right only about half the time (52/100
and 50/100), so no conclusion is drawn from it; I1 below redoes that case with a one-hop
design. 30 of the 300 F1 items had been used in a short 3B validity pilot; without them
the pooled count is 163/171.

F2, size × position of an unrelated edit (n=45 per condition), stale against full:

| condition | block tokens | F1 − full [95 % CI] | same text | KL |
|---|---|---|---|---|
| front30 | 30 | +0.000 [+0.000, +0.000] | 1.000 | 0.0053 |
| mid30 | 30 | +0.000 [+0.000, +0.000] | 1.000 | 0.0018 |
| front200 | 200 | −0.063 [−0.152, +0.022] | 0.644 | 0.3166 |
| mid200 | 200 | +0.039 [−0.011, +0.111] | 0.911 | 0.0470 |
| front800 | 800 | −0.082 [−0.167, −0.016] | 0.667 | 0.3570 |
| mid800 | 800 | +0.003 [+0.000, +0.010] | 0.933 | 0.0695 |

F3, chained edits without refreshing the cache (n=45): after 1, 3 and 6 edits the chain's
cache against the true computation gives F1 − full +0.000, same text 1.000 / 0.978 / 0.978,
KL 0.0053 / 0.0052 / 0.0046. No accumulation (depth 6 − depth 1: KL −0.0008 [−0.0053, +0.0052]).

### G — two probes (24 prompts each)

G1, sparse top-k attention with a certificate of the rows an edit leaves untouched.
Share of the token-layer work after the edit that survives (the gate was 0.30):

| edit | k=8 | k=32 |
|---|---|---|
| entity (8 tokens) | 0.025 [0.023, 0.027] | 0.013 [0.011, 0.015] |
| header (11.5 tokens) | 0.032 [0.030, 0.033] | 0.018 [0.017, 0.018] |

Rows are certified at layer 0 (0.46–0.87) and, with k=8, also at layer 1 (0.13 entity,
0.26 header); with k=32 only at layer 0; none from layer 2 on at either k. The sparse model itself keeps F1 with k=32 (0.535 against 0.547 dense; 0.472
with k=8; rerot 0.426).

G2, reconstructing the MLP output from a low-rank subspace sampled on a few neurons:

| edit | full F1 | stale | frozen | recon64 | recon128 | oracle rank 128 / frozen error (upper layers) |
|---|---|---|---|---|---|---|
| entity | 0.510 | 0.498 | 0.488 | 0.101 | 0.062 | 0.532 [0.434, 0.641] |
| header | 0.547 | 0.547 | 0.547 | 0.076 | 0.069 | 0.355 [0.231, 0.577] |

The sampled reconstruction is 2.3–4.4 times worse than freezing the old output. On the
registered stop rule (oracle / frozen ≤ 0.5) the header edit passes and the entity edit
fails, and both intervals cross 0.5. Sensitivity, not registered (added after the review):
the last layer's MLP output on the context is never read (the question is computed
separately) and holds 38 % / 37 % of the upper-layer frozen error; without that layer the
ratios are 0.477 [0.328, 0.743] (header) and 0.653 [0.529, 0.790] (entity).

### H — cache each chunk after a neutral filler paragraph

A's items, both datasets pooled, n=308:

| arm | F1 | F1 − full [95 % CI] | KL(full ‖ arm) |
|---|---|---|---|
| full | 0.445 | | |
| rerot (cached alone) | 0.292 | −0.153 [−0.209, −0.098] | 3.154 |
| shared | 0.303 | −0.142 [−0.192, −0.091] | 3.641 |
| primed_a | 0.310 | −0.134 [−0.187, −0.082] | 3.476 |

* PRIMARY: primed_a − rerot = +0.019 [−0.023, +0.060]; hypothesis not supported.
  primed_a − shared = +0.007 [−0.016, +0.031]. By dataset: HotpotQA +0.060 [+0.009, +0.113]
  (n=150), 2WikiMQA −0.021 [−0.083, +0.042] (n=158).
* Few-shot (TREC, pooled over 16 and 32 demos): primed_b − shared +0.056 [−0.014, +0.133]
  (primary, not supported); primed_a300 − shared +0.069 [+0.014, +0.131] (secondary).

### I — controls of the boundary (2026-12-03, 102.2 min)

Printed analysis: `results/new-methods-2026-12-03/summary-i.txt`. 0 answers with
non-finite logits.

I1, mechanism of the stale answer, on 300 fresh items (disjoint from F1 and its pilot,
order of the two candidate facts counterbalanced). `stale_target` recomputes only the
sentences that hold the disputed facts; `stale_target_other` recomputes the same number
of tokens elsewhere. OLD answer among valid pairs:

| family | valid | stale | stale_blend15 | stale_target | stale_target_other | target sentences / reused tokens |
|---|---|---|---|---|---|---|
| alias (a note defines a code name) | 97 | 97/97 | 95/97 | 91/97 | 97/97 | 2.6 % |
| unit (a note says which currency counts) | 64 | 60/64 | 48/64 | 1/64 | 60/64 | 1.9 % |
| removed (the edit replaces a name; the old one leaves the text) | 98 | 0/98 | 0/98 | 0/98 | 0/98 | 1.2 % |

* PRIMARY, stale_target against stale_target_other: unit removes 59 old answers and
  introduces 0 (exact McNemar p < 0.0001); alias 6 / 0 (p 0.031). In the unit family the old
  choice lives in the K/V of the sentences with the two amounts; in the alias family the
  targeted repair leaves 91/97 (the memo that uses the code name was not a target).
* Total recomputed, block included: stale 1.5 %, stale_target 3.5–4.0 %, stale_blend15 16 %.
* Construction controls: the note alone never yields a number in alias and unit (0/200);
  the passages alone pick about at random in unit (54 new / 46 old).
* In `removed`, stale answers the new name in 98/98.

I2, size × position of an unrelated edit with the text type held constant (prose blocks),
primary subset, n=84 per condition, stale against full:

| condition | F1 − full [95 % CI] | same text | same text, entire old prompt | KL | context build: full / stale / exact prefix (s) |
|---|---|---|---|---|---|
| front30 | −0.003 [−0.053, +0.046] | 0.857 | 0.845 | 0.123 | 3.17 / 0.05 / 3.16 |
| front200 | −0.013 [−0.063, +0.038] | 0.810 | 0.798 | 0.193 | 3.30 / 0.09 / 3.29 |
| front800 | −0.044 [−0.093, −0.001] | 0.786 | 0.786 | 0.309 | 3.78 / 0.30 / 3.82 |
| mid30 | −0.012 [−0.036, +0.000] | 0.976 | 0.952 | 0.016 | 3.51 / 0.07 / 1.94 |
| mid200 | −0.013 [−0.063, +0.036] | 0.893 | 0.857 | 0.045 | 3.65 / 0.13 / 1.93 |
| mid800 | +0.021 [−0.000, +0.049] | 0.869 | 0.833 | 0.068 | 4.19 / 0.44 / 2.34 |

* No interval fits inside the ±0.03 margin (half-widths of about 0.05): the test lacks the
  power to call any cell equivalent; it does not show a failure either, except that
  front800's interval excludes 0.
* Controls: `prefix_only` (today's exact reuse) reproduces full (KL ≤ 0.0001);
  `split_same` (same computation split at the block) gives the same text in 96–100 %, the
  numerical floor of splitting the fp16 prefill.
* Times are medians of 3 warm repeats on 5 questions per condition, research code on a T4:
  not a serving number.

### J — quality cost of a cache-chosen order (2026-12-03, 150.3 min)

The mechanism is not ours: reordering blocks so that they follow an already cached prefix
is published (CacheWeaver, arXiv 2606.19667; ContextPilot, arXiv 2511.03475; KaleidoKV,
arXiv 2611.19253). What is measured here is its quality cost. Unlike C–I, **nothing is
approximated**: every arm is a full, exact prefill of the same blocks, and only their
order changes. `app` = the application's order (few-shot: most similar demo last;
retrieval: BM25 rank); `best` = the longest cached path the simulated cache had for that
request. Hit rate = share of the reorderable block tokens served from a prefix trie whose
entries expire 200 requests after their last use, simulated on CPU on the same requests;
it is a token count, not a timing. 4,650 items, 0 non-finite answers. Printed analysis:
`results/new-methods-2026-12-03/summary-j.txt`. An independent review rescored the shards
and replayed the orders; the wording below is the one it allows.

Primary contrast of each setting (registered margin: the lower bound of the paired 95 % CI
above −2 points):

| setting | n | simulated hits, `app` → primary | primary − `app`, points | verdict at −2 | answers scored better / worse | answer differs from `app` | two random orders differ |
|---|---|---|---|---|---|---|---|
| TREC few-shot, 8 of 64, `best` | 1,500 | 12.8 % → 42.9 % | +2.2 [+0.3, +4.0] accuracy | meets it | 117 / 84 | 235 (15.7 %) | 218 (14.5 %) |
| TREC few-shot, 16 of 256, `best` | 1,500 | 4.1 % → 20.0 % | −0.6 [−2.3, +1.2] accuracy | inconclusive | 84 / 93 | 206 (13.7 %) | 191 (12.7 %) |
| MultiHopRAG, BM25 top 10, `best` | 850 | 6.2 % → 22.6 % | +1.3 [−0.5, +3.1] F1 | meets it | 39 / 27 | 112 (13.2 %) | 108 (12.7 %) |
| HotpotQA distractor, 10 paragraphs, `hash` | 500 | 0 % → 0.07 % | −7.2 [−10.6, −3.9] F1 | fails | 40 / 88 | 181 (36.2 %) | 164 (32.8 %) |
| LongBench 6k tokens, `hash` | 300 | no trace | −0.2 [−4.4, +3.9] F1 | inconclusive | 32 / 34 | 118 (39.3 %) | 119 (39.7 %) |

* **TREC with 8 demos and MultiHopRAG meet the mean-quality margin; individual answers
  still change.** With 8 demos the cache-chosen order turns 117 wrong answers right and 84
  right answers wrong; on MultiHopRAG F1 rises on 39 questions and falls on 27. The number
  of changed answers is of the size of the disagreement between two random orders (excess
  +1.1 [−1.0, +3.3] and +0.5 [−2.1, +3.2] points), but an interval that includes zero does
  not show that as few answers change: that claim is not made.
* **TREC with 16 demos is inconclusive**: the interval admits a loss larger than the margin
  and a small gain.
* **HotpotQA: the loss is real and the reuse negligible.** There the application's order is
  BM25 *within the question's ten paragraphs*, which puts a supporting paragraph first in
  448 of 500 prompts (97 of 500 in the dataset's own order) and both supports in the first
  two positions in 187 (9). Any order that discards it loses: hash −7.2 F1 (EM −7.6
  [−11.2, −4.0]), pin −5.6 [−9.1, −2.2], the two random orders −4.5 and −6.7. The paragraph
  sets of different questions hardly overlap, so no order buys reuse (below).
* **Pinning the most relevant block next to the question** (`pin` against `pop`) reduces the
  label changes against `app` by 5.5 points [3.9, 7.0] with 8 demos (10.8 % against 16.3 %)
  and 2.1 [0.9, 3.3] with 16, and costs hit rate: 30.6 % → 26.3 % and 11.7 % → 10.7 %. On
  MultiHopRAG it does not reduce them (15.2 % against 14.0 %).
* Most-similar-last shows no accuracy advantage here: the random orders score +1.8 / +1.3
  points against it with 8 demos and −0.5 / −1.6 with 16.

Cost-benefit, all arms (points against `app` with 95 % CI; hit rate on the evaluated requests):

| arm | TREC 8 of 64: hits, accuracy | TREC 16 of 256: hits, accuracy | MultiHopRAG: hits, F1 |
|---|---|---|---|
| `app` | 12.8 %, 70.1 | 4.1 %, 79.4 | 6.2 %, 56.1 |
| `hash` | 28.0 %, +2.1 [+0.3, +3.8] | 10.7 %, +0.4 [−1.3, +2.1] | 12.2 %, +0.8 [−1.0, +2.5] |
| `pop` | 30.6 %, +2.1 [+0.3, +4.0] | 11.7 %, −0.2 [−2.0, +1.6] | 18.2 %, +0.6 [−1.3, +2.4] |
| `best` | 42.9 %, +2.2 [+0.3, +4.0] | 20.0 %, −0.6 [−2.3, +1.2] | 22.6 %, +1.3 [−0.5, +3.1] |
| `pin` | 26.3 %, +1.1 [−0.5, +2.6] | 10.7 %, −0.1 [−1.7, +1.5] | 14.2 %, +0.7 [−1.2, +2.6] |
| `rand1` | 13.2 %, +1.8 [+0.1, +3.5] | 3.8 %, −0.5 [−2.2, +1.1] | 2.4 %, +2.2 [+0.4, +3.9] |
| `rand2` | 13.4 %, +1.3 [−0.6, +3.1] | 4.0 %, −1.6 [−3.3, +0.1] | 2.5 %, +0.1 [−1.8, +1.9] |

Only the `best` rows are primary; the others are secondary and uncorrected.

Limits:

* One model (greedy Qwen2.5-3B-Instruct, fp16), one trace per setting, one pool and one
  policy history; the evaluated TREC questions are training questions outside the demo pool.
* **The cache bound is one scenario.** Entries expire after 200 requests, no byte cap, each
  policy with its own cache. On MultiHopRAG the same simulator gives, `app` → `best` on the
  evaluated requests, 1.8 % → 10.0 % with a 20-request expiry and 30.7 % → 49.9 % with no
  expiry (`scripts/make_j_orders.py --mhr-bounds`). At those bounds the policies choose
  other orders, so the quality intervals above hold for the 200-request bound only.
* Hits are whole reorderable blocks in a simulation: no shared header, no partial-block or
  page-boundary effect, no routing or lookup time. No latency was measured.
* **HotpotQA accounting error in the run's orders** (found by the review, not corrected in
  the data): the order generator assumed no reuse there, stored a hit rate of 0 for every
  arm and shipped `pop` and `best` as copies of `hash`. Replaying the shipped orders gives
  0.07 % for hash; real popularity and best-path orders give 0.12 % and differ from hash
  in 7 and 26 of 500 items. So on HotpotQA only `hash`, `pin` and the two random orders
  are distinct comparisons. The generator now simulates that trace like the others for
  future runs; the shipped file and the results above are those of the run.
* The five primary contrasts are uncorrected. At 99 % the two that meet the margin still
  clear −2; TREC-8's interval then includes zero ([−0.2, +4.7]).
