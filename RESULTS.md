# Results

**Placeholder.** Nothing in this file is a finding yet: the Kaggle run (Qwen2.5-3B-Instruct,
fp16, 2 x T4) has not been launched. CPU smoke numbers on Qwen2.5-0.5B with 3 items are
plumbing checks, not results, and are deliberately not reported here.

## Validation (Qwen2.5-0.5B-Instruct, CPU, fp32) — `uv run pytest -s tests/`

See the test output; summary filled in at commit time:

| check | result |
|---|---|
| V0 manual forward vs HF `model()` | max abs logit diff 2.7e-05 |
| V1 one chunk at offset 0, reused vs full | max abs logit diff 0.0 |
| V2 encode at p0 vs encode at 0 + rotate p0 (K, all layers) | rel. 3.4e-06 to 6.5e-05 (p0 = 1 to 4000), within the fp32 RoPE-angle precision measured against an exact fp64 rotation |
| V3 rerot + recompute all context tokens vs full | max abs logit diff 1.5e-05 (epic and blend paths) |
| V4 deviation profile (2 chunks) | rerot: layer 0 exact, layers >= 1 deviate; naive: layer-0 K off by rotation, V exact |
| V5 assembled cache -> DynamicCache -> HF forward vs manual | max abs logit diff 1.5e-05 |

## Experiment A — gap ladder (LongBench hotpotqa, 2wikimqa; 200 each)

| arm | hotpotqa F1 | 2wikimqa F1 | frac recomputed | t_rel |
|---|---|---|---|---|
| full | | | 1 | 1 |
| prefix | | | | |
| naive | | | 0 | |
| rerot | | | 0 | |
| epic2 | | | | |
| epic16 | | | | |
| shared | | | 0 | |
| blend5 | | | | |
| blend15 | | | | |

Per-layer K/V cosine distance profiles and sink attention mass: _to add_.

## Experiment B1 — same document, different neighbours (HotpotQA distractor, 200)

| condition | full F1 | rerot F1 | shared F1 | blend15 F1 | answer-doc KV distance (rerot, mean over layers) |
|---|---|---|---|---|---|
| alone | | | | | |
| d1 | | | | | |
| d3 | | | | | |
| d9 | | | | | |
| bridge | | | | | |

## Experiment B2 — few-shot ICL (TREC coarse, 300 questions, 3 orderings)

| k | full | rerot | shared | blend15 |
|---|---|---|---|---|
| 16 | | | | |
| 32 | | | | |

Reference: APE reports about a 49 % drop for naive parallel encoding in ICL.
