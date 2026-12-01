# kv-cache-beyond-prefix

Why does prompt caching only reuse the **prefix**? This repo tests a specific
explanation instead of assuming it:

> When a chunk whose KV cache was computed on its own is reused later in a prompt,
> re-rotating RoPE fixes its **position** exactly; what costs accuracy is the
> **missing attention to the text before it**. Cheap partial recomputation recovers
> most of it.

Two other things also change when a chunk is encoded on its own, and the arms separate
them: the chunk's first token becomes an **attention sink** (it was at position 0), and
the chunk never sees the **task instruction**. The ladder `rerot → sink → shared →
full` attributes the gap to the sink, then the instruction context, then cross-chunk
attention.

Everything is plain Hugging Face `transformers` + `torch` (no vLLM). The KV
manipulation goes through one manual, layer-by-layer forward
(`src/kvreuse/core.py`) built from the model's own modules (embeddings, q/k/v/o
projections, the model's `rotary_emb` and `apply_rotary_pos_emb`, MLP, norms). It is
validated against the model's own forward (tests V0, V5).

## Mechanics (`src/kvreuse/`)

| piece | what it does |
|---|---|
| `core.encode_chunk(mw, tokens, start_pos=0, prefix_cache=None)` | per-layer K/V of a chunk, encoded alone (RoPE positions `start_pos..`) or after a cached prefix. Keys are stored rotated, as HF does |
| `core.rerotate(mw, K, delta)` | `R(p+δ) = R(δ)R(p)`: applies the model's own rotary embedding at position `δ` to cached keys. The rotary module's `attention_scaling` is divided out. V is untouched. Dynamic-NTK/longrope are refused because they are not pure compositions; default, linear, llama3 and yarn compose |
| `core.forward_tokens(...)` | runs the decoder for any set of query rows at given cache slots. Rows at existing slots **recompute** (overwrite that slot's K/V layer by layer), and rows past the end are appended. Each row attends causally to the cache as it stands at that layer: reused entries for slots not recomputed, fresh entries for recomputed ones |
| `arms.prepare_context` / `arms.answer` | builds the context cache for an arm, then prefills the question and decodes greedily (pure argmax, stops at EOS; max 32 new tokens in A/B1; B2 stops at the first newline, max 6). A non-finite logit at ANY step sets `nonfinite` |
| `KV.to_dynamic_cache()` | exports an assembled cache to a `transformers.DynamicCache` (cross-checked in V5) |

Prompts are `[system + instruction prefix][chunk_1]…[chunk_n][question + assistant header]`.
The chat template is rendered once around a sentinel and the segments are tokenized
separately, so **every arm sees identical token ids**.

### Arms

| arm | context cache | online cost (fraction of context tokens recomputed) |
|---|---|---|
| `full` | normal prefill of everything (ground truth) | 1 |
| `prefix` | `[prefix][chunk_1]` precomputed as a real prefix, the rest computed online | 1 − len(chunk_1)/ctx |
| `naive` | chunks encoded alone at position 0, concatenated, **no** re-rotation | 0 |
| `rerot` | same encodings, keys re-rotated to their true positions | 0 |
| `epic2`, `epic16` | `rerot` + recompute the first k tokens of every chunk (EPIC/LegoLink-lite) | k·n_chunks/ctx |
| `sink` | each chunk encoded after a **content-free** prefix (the bare chat-template header: generic system message, no task instruction), then re-rotated. Absorbs the sink only | 0 |
| `shared` | each chunk encoded after the real system+instruction prefix, then re-rotated to **sequential** true positions (APE-lite: absorbs the sink and sees the instruction, no temperature/scale) | 0 |
| `parallel` (B2 only) | APE's naive parallel encoding without temperature/scale: the `shared` encodings all **kept** at positions P.. (chunks overlap in position); the question goes at position P + longest chunk | 0 |
| `blend5`, `blend15` | `rerot` + CacheBlend-lite, see below | r (tokens); `flops_frac` = (1 + (L−1)·r)/L |

**CacheBlend-lite deviation.** All reused context tokens are recomputed at layer 0 and
at layer `BLEND_LAYER = 1`. At layer 1, for each token, deviation =
`Σ_heads Σ_dims (V_new − V_reused)²` (value states, after the layer-1 projection, so
they reflect layer-0 attention over the true preceding text). After re-rotation,
layer-0 K/V are already exact, so layer 1 is the first layer where reuse can deviate.
The top r % tokens by deviation continue through layers 2…L−1 and the rest keep their
reused K/V. All tokens get fresh K/V at layers 0–1.

**Cost.** Report cost as `frac_recomputed` (context tokens recomputed online) and
`flops_frac` (blend: layer-weighted), not wall time. `t_rel` is logged for
completeness only: every arm, `full` included, runs on the same explicit-mask SDPA path
so it is at least measured on one path, but it is an unoptimised Python loop.

### Differences from the papers

* **EPIC (LegoLink)**: recomputes the first k tokens of each chunk with full attention
  to the preceding text, at every layer, and keeps their new K/V. Same here. EPIC's
  kernels and batching are not reproduced; we only measure accuracy and relative time
  in this HF implementation.
* **CacheBlend**: selects at one early layer and then filters gradually across layers.
  Here selection happens once at layer 1 (no gradual filtering), the deviation is on
  V only, the fraction is a fixed r, and there is no pipelining with KV loading.
* **APE**: APE's ~49 % ICL drop is for **naive parallel encoding** (all chunks share
  one position range after the prefix). Only the `parallel` arm reproduces that
  setting (without temperature or scale). `rerot`, `sink` and `shared` place chunks at
  **sequential** re-rotated positions, so their B2 numbers are not directly comparable
  to the APE figure.
* **Selective recompute (common to EPIC/CacheBlend-lite)**: a recomputed token's hidden
  state at layer l comes from its own recomputed path. Non-recomputed tokens have no
  hidden states, only reused K/V. This is the same approximation as both papers.
* Timing is wall clock of this unoptimised Python implementation, relative to `full`
  on the same hardware. Indicative, not a TTFT claim. Chunk encodings are offline
  (cacheable) work, recorded separately in `offline_s`.

## Experiments

**A, "gap ladder"**: LongBench `hotpotqa` and `2wikimqa` (200 items each, from
`THUDM/LongBench` `data.zip`), one chunk per `Passage i:`. Contexts are capped at 6000
tokens by **truncation, not filtering**. Every passage is kept and cut to a
water-filled per-passage cap (short passages stay whole). Recorded per item:
`ctx_tokens_orig`, `n_passages_cut`, `truncated`, `answer_in_context`. With the Qwen
tokenizer, 185/200 hotpotqa and 123/200 2wikimqa items are truncated, and the gold
answer string survives (whole-word match, yes/no excluded) in 163/200 and 174/200.
Arms: the ten in the table other than `parallel`. LongBench prompt
and `qa_f1` normalization.

**B1, placement**: HotpotQA distractor validation, bridge questions whose answer
string occurs (as whole words) in exactly one supporting paragraph (the "answer doc";
the other is the "bridge"). **Both supporting paragraphs are in every condition**, so
the information in the prompt is constant; only what sits right before the answer doc
changes:

| condition | chunks | what precedes the reused answer doc |
|---|---|---|
| `answer_first` | [answer][bridge] | nothing (control; under causal attention full prefill cannot see the bridge from the answer doc either) |
| `bridge` | [bridge][answer] | the paragraph it depends on |
| `bridge_d1/d3/d9` | [bridge][d1..dK][answer] | K unrelated paragraphs (from other questions, nested) |
| `bridge_rel` | [bridge][rel][answer] | one related but unneeded paragraph (HotpotQA's own retrieved distractor) |

The answer doc is encoded **once** in isolation and reused in every condition.
Paragraphs before it are an exact prefix; paragraphs after it (`answer_first`) are
computed online on top of the reused cache. Unrelated distractors are rejected if they
contain the answer or share a title with the bridge/answer doc (9 rejections in 8 of
200 items). Arms: `full`, `rerot`, `sink`, `shared`, `blend15`. KV distances are
measured over the answer doc's tokens. 200 items. **Report B1 as the gap
F1(full) − F1(arm) per condition and its difference-in-differences between conditions,
paired by item.** Raw accuracy across conditions is not interpreted.

**B2, few-shot ICL**: TREC coarse labels (`SetFit/TREC-QC`, coarse labels written as
words), 16 and 32 class-balanced demos, one demo per chunk, 3 orderings (seeds 0, 1,
2), 300 test questions. Arms: `full`, `rerot`, `sink`, `shared`, `parallel`,
`blend15`. The context cache is built once per (k, seed, arm) and reused for all
questions, as a real system would. Decoding stops at the first newline (max 6 tokens,
same for every arm). The scorer reads **only the first line**: `accuracy` (strict) needs
that line to be exactly one label (an optional leading `Type:` is allowed);
`accuracy_lenient` accepts a line that names exactly one distinct label (word boundary,
so `identity` is not `entity`). A line naming two labels is wrong under both. Rambling
is itself an effect of the arm, so `well_formed_rate` is reported per arm.

Logged per item and arm: prediction, F1/EM (accuracy for B2), the **paired
fine-grained distance to `full`** (`kl_full` = KL(full ‖ arm) on the first generated
token, `lp_full_top1` = arm's log-prob of full's first token, `top1_agree`,
`same_text` = whole generation equals full's, `tf_lp_full` = mean teacher-forced
log-prob of full's whole answer under the arm), `frac_recomputed`,
`flops_frac`, online time `t_online` and `t_rel` = t_online / t_online(full), per-layer
mean cosine distance between the arm's and full prefill's K and V over context tokens
(`kdist`, `vdist`), and an attention probe: at layers {0, 1, L/4, L/2, 3L/4, L−1}, the
mean (over heads and question tokens) attention probability on slot 0, on each chunk's
first token (`first`) and on each whole chunk (`span`). `nonfinite` flags fp16
overflow at any decoding step.

## Pre-registered analysis (`python -m kvreuse.analyze <results dir>`)

Fixed before the Kaggle run (`src/kvreuse/analyze.py`); everything is paired by item.

* **A** (per dataset). **Primary subset: `answer_in_context == True`** (whole-word
  match; yes/no items are a separate stratum, `yes_no`, and never count as in
  context: 163/200 hotpotqa and 174/200 2wikimqa items are primary; 14 and 19 are
  yes/no). For F1(arm) − F1(full) and F1(arm) − F1(rerot): paired bootstrap 95 % CI
  (10k resamples over items) and Wilcoxon signed-rank, McNemar (exact) on EM, Holm
  correction within each family across arms × datasets. **Recovery fraction**
  (F1_arm − F1_rerot)/(F1_full − F1_rerot) with a bootstrap CI, reported only when the
  CI of F1_full − F1_rerot excludes 0. The same recovery fraction on `tf_lp_full`
  (more sensitive). KL, top-1 agreement and same-text rate with CIs: these are the
  primary measures of how big the gap is; F1 is the task-level measure.
* **B1**: per-condition gap F1(full) − F1(arm) (and on `tf_lp_full`), and
  difference-in-differences with paired bootstrap CIs for `bridge − answer_first`,
  `bridge − bridge_dK` (K = 1, 3, 9) and `bridge_rel − bridge_d1`.
* **B2**: McNemar per (k, seed) for arm vs full; pooled over the 3 orderings with a
  cluster bootstrap over test items (an item is resampled with all its orderings).
  Strict and lenient accuracy, well-formed rate.
* **Planning numbers.** A per-item F1 difference SD of about 0.3 gives a paired SE of
  about 0.021 at n = 200 (MDE ≈ 0.06 at 80 % power, α = 0.05), about 0.015 pooled over
  400 (MDE ≈ 0.04). B2 at 300 items per ordering detects about 6–8 accuracy points per
  ordering, less pooled. Gaps smaller than that are reported as not detected, not as
  zero; the logit-based measures are there for exactly that case.

## Running

```bash
uv sync
uv run pytest -s tests/                      # V0-V5, T1-T5, arms, parsers + end-to-end smoke (~5 min on CPU)
KVREUSE_SKIP_SMOKE=1 uv run pytest -s tests/ # validation only (~1 min)

# local run (CPU, small model, short contexts)
uv run python -m kvreuse.run --exp A,B1,B2 --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \
    --n-a 3 --n-b1 3 --n-b2 3 --b2-seeds 0 --max-ctx 1500 --out results/smoke-cpu
```

This Mac is Intel (x86_64), so torch is capped at 2.2.2 and therefore
transformers < 4.58 (5.x needs torch ≥ 2.6). The Kaggle script pins
`transformers==4.57.6` to match what was validated here.

### Kaggle (2 × T4)

```bash
uv run python kaggle/build.py   # bundles src/kvreuse into kaggle/kv-beyond-prefix/run.py
kaggle kernels push -p kaggle/kv-beyond-prefix
```

* Model: `Qwen/Qwen2.5-3B-Instruct`, fp16, SDPA (T4: no bf16, no FlashAttention-2).
  Override with env `KV_MODEL`.
* Two worker processes, one per GPU (`CUDA_VISIBLE_DEVICES`), sharding items (A, B1)
  or (k, seed) configs (B2). Progress: one flushed line per block with done/total,
  s/unit, elapsed and ETA. Full logs in `/kaggle/working/logs/worker{g}.log`.
* Shards: `/kaggle/working/results/{A,B1,B2}_shard{g}of2.jsonl`, appended per finished
  unit. A rerun skips finished units. Across kernel versions, attach the previous
  version's output as an input and its `results/*.jsonl` are copied in first.
* Smoke: `KV_SMOKE=1` (or `--smoke`) runs 3 items per LongBench dataset, 5 B1 items
  and 5 TREC questions per config (seed 0), into `results_smoke/`.
* **Estimated cost of the full run: about 3.1 GPU-h (about 1.6 h wall on 2 × T4), with a
  pessimistic bound of about 4.7 GPU-h (about 2.4 h wall).** Kaggle smoke: about 10–15
  min, mostly pip and the 6 GB model download. How it was derived: in the CPU smoke
  (0.5B, fp32, 1500-token contexts, 3 items each) A took 4.8 min, B1 3.1 min and B2
  0.7 min. One A item costs about 6.8 full-prefill equivalents (online context passes,
  question passes, offline chunk encodings including the `sink` ones) plus about 70
  decoded tokens and 10 teacher-forced passes over 10 arms. Scaling to 3B fp16 at
  6000 tokens on a T4: one full prefill is about 47 TFLOP, roughly 2–2.5 s at an
  effective 20 TFLOP/s. Decode runs at about 35 ms/token (6 GB of weights over about
  250 GB/s plus per-layer Python overhead). That gives about 18 s per A item, so 400
  items is about 2.0 GPU-h. B1 (6 conditions × 5 arms, contexts of 0.3–3.2k tokens,
  median 1.6k for `bridge_d9`) is about 11 s/item, so 0.6 GPU-h. B2 is 10,800
  question passes (6 configs × 6 arms × 300); decoding stops at the first newline
  (max 6 tokens) for every arm, so about 0.17 s per question including the
  teacher-forced pass, 0.5 GPU-h. The ×1.5 bound covers HF fp16 matmuls on T4 running
  nearer 12–15 TFLOP/s.
* Adding Llama-3.2-3B-Instruct: `KV_MODEL=meta-llama/Llama-3.2-3B-Instruct` (gated, so
  it needs an HF token). Its `llama3` rope scaling composes, and its template's date is
  fixed to 01 Dec 2026. Not validated yet: run the tests with
  `KVREUSE_TEST_MODEL=meta-llama/Llama-3.2-1B-Instruct` first.

## Layout

```
src/kvreuse/core.py     manual forward, KV store, re-rotation, encode_chunk, greedy
src/kvreuse/arms.py     arms, context assembly, run_prompt
src/kvreuse/data.py     LongBench / HotpotQA / TREC loaders
src/kvreuse/run.py      sharded, resumable experiment runner
src/kvreuse/analyze.py  pre-registered paired analysis (bootstrap, Wilcoxon, McNemar, Holm)
tests/                  V0-V5 + T1-T5 validation, scorer tests, end-to-end smoke
kaggle/                 build.py, run_template.py, kv-beyond-prefix/{run.py,kernel-metadata.json}
RESULTS.md              results (placeholder until the Kaggle run)
```
