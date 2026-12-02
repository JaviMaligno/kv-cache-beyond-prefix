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

## C, D, E (branch `new-methods`)

Not run on GPU yet. Mechanics validated on CPU (README, "Validation of the new mechanics");
analysis pre-registered in `src/kvreuse/analyze.py`; estimated cost about 4.3 GPU-h.
