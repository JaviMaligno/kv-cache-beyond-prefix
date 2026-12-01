# Results

**Placeholder.** Nothing in this file is a finding yet: the Kaggle run (Qwen2.5-3B-Instruct,
fp16, 2 x T4) has not been launched. CPU smoke numbers on Qwen2.5-0.5B with 3 items are
plumbing checks, not results, and are deliberately not reported here.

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
