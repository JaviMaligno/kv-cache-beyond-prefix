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

## New methods: experiments C, D, E (branch `new-methods`)

A, B1 and B2 all cache each chunk **in isolation** and then repair it. The three
experiments below change what is cached, each along a different axis. Their arms and
results live next to the old ones and do not touch them (`src/kvreuse/methods.py`,
`run_new.py`, `data_new.py`; analysis pre-registered in `analyze.py` before any GPU
run). Prior-art notes come from a literature check on 2026-12-02 and should be
re-read against the papers before publishing.

### C, stale-context reuse (the API user's case)

Prompt: `[system + instruction][volatile header][passages][question]`. Call 1 computes
everything with header `H_old`. Call 2 arrives with `H_new`. A prefix cache discards
everything after the header. Here the passages' K/V are taken from call 1 **as they
are** (they attended to `H_old`), and only the header and the question are computed.

| arm | context cache for call 2 | recomputed (of header + passage tokens) |
|---|---|---|
| `full` | true computation with `H_new` | 1 |
| `stale` | prefix reused, `H_new` computed (it only reads the prefix, so it is exact), passages copied from call 1; if the header's token count changed, their keys are re-rotated by the shift | header only, about 0.5 % at 6000 tokens |
| `stale_blend5` | `stale` + the 5 % of passage tokens with the largest value deviation at layer 1 recomputed (same rule as `blend`) | header + 5 % |
| `rerot` | passages cached in isolation and re-rotated (existing code); prefix and header exact | header only |
| `old` | call 1's own cache and header answering the same question | 0 (a yardstick, not a method) |

`old` measures how far apart two **true** computations are when only the header
differs; `stale` should be read against it, not against zero.

* **C1, unrelated edit.** Header `Request id: 48213. Date: Tuesday 3 March 2026, 09:14.`
  vs another id and date (real calendar dates, seeded per item). Passages, questions,
  truncation and the primary subset are A's (LongBench hotpotqa + 2wikimqa). Metrics:
  F1/EM, same text, KL(full ‖ arm) on the first token, `tf_lp_full`, and the per-layer
  K/V cosine distance of the reused passages to the true ones, next to the
  isolated-cache profile.
* **C2, leak test.** Header `Reference code: 48213. User: Marta Kowalczyk. Date: Tuesday
  3 March 2026, 09:14.`; every field changes between the calls and the question asks
  for one of them (three families, cycling by item: the code, the user name, the
  weekday). Old and new values always differ (for names, first and last name both
  differ) and neither occurs in the passages (whole-word check). Passages are
  LongBench hotpotqa capped at 2000 tokens and stay in the prompt. Each answer is
  labelled `new` / `old` / `both` / `neither` by strict whole-word match of the whole
  value. `full` must say `new` and `old` must say `old` for the test to mean anything.
* **C3, instruction edit.** The header is a format instruction that flips between the
  calls: `Format: answer in one word.` ↔ `Format: answer in a full sentence.` (family
  `length`: ≤ 3 words counts as short, ≥ 5 as a sentence, 4 as neither) and
  `UPPERCASE letters only` ↔ `lowercase letters only` (family `case`: every letter in
  that case). Both directions. LongBench 2wikimqa passages capped at 2000 tokens. The
  label says which instruction the answer follows.

**Versus PIE, PatchKV, KVShare and the KV-repair line.** Those edit or repair the K/V
around a change and report quality after their repair; "direct KV reuse" appears as
the baseline to beat. C does not propose a repair. It isolates the case they do not
separate, an edit that is **unrelated** to what follows it, and asks two things they
do not report: how far the stale K/V are from the true ones layer by layer compared
with an isolated cache, and whether the **old value leaks into the answer** when the
question does depend on the edited block (C2, C3).

### D, layer-split reuse (a dial by layers instead of by tokens)

Offline, each passage is encoded in isolation after the shared system+instruction
prefix (exactly the `shared` arm's encoding) and the store keeps the K/V of layers
< k plus the hidden states entering layer k. Online, the passages are assembled (keys
re-rotated to their true positions) and layers k…L−1 run for **all** context tokens,
starting from the stored hidden states, with full causal attention across passages.
The question is computed normally: it reads isolated K/V below layer k and recomputed
K/V from k up.

| arm | what runs online | `flops_frac` |
|---|---|---|
| `split{k}`, k ∈ {6, 12, 18, 24, 30} of 36 (scaled to the model's depth: 4, 8, 12, 16, 20 of 24 on the 0.5B model) | layers k…L−1 for every context token | (L−k)/L |
| `split12b15` (split + blend) | layer 12 for every token (the first layer with cross-passage attention); at layer 13 the value deviation against the isolated V picks the top 15 % of tokens, which continue through layers 14…L−1 | (n + (L−k−1)·0.15n)/(L·n) ≈ 0.12 |

Run on A's items with `full`, `rerot`, `shared` and `blend15` re-run on the same items
for pairing, and on B2 (TREC, 16 and 32 demos, 3 orderings) with `full` and `shared`.
`split30` costs 6/36 = 0.17 of the layer-work, the same as `blend15`: that pair is the
pre-registered equal-cost comparison of the two dials (deep layers for all tokens vs
all layers for few tokens).

**Versus CoMem and EncBank (and DeFormer before them).** They also encode the lower
layers per chunk in isolation and the upper layers jointly, but with a trained
adapter (LoRA) that teaches the upper layers to work from isolated lower layers. D is
**training-free**, keeps the lower-layer **K/V** so that the question still attends to
them at those layers, re-rotates RoPE keys instead of re-encoding positions, and
reports the whole cost-quality curve over k next to a token-selective method at equal
cost.

### E, pairwise-additive deltas (links that add up instead of a chain)

A prefix cache keys a chunk by everything before it: one indivisible link. E tests an
expansion by interactions instead:

    K/V(i | passages before i)  ≈  base(i) + Σ_j delta(i|j)

* `base(i)` = K/V of passage i encoded as `[prefix][i]` (the `shared` encoding).
* `delta(i|j)` = K/V of i encoded as `[prefix][j][i]`, minus `base(i)`. Keys are brought
  to a common position before subtracting: in the pair, i sits `len(j)` positions
  later than in `base`, so the pair's keys are rotated by −len(j); values are
  subtracted directly. The sum is formed at the common position and rotated once to
  i's true position. Rotation is linear, so rotating and subtracting commute (test E3).
* **Gap mismatch, stated plainly.** The pair is encoded with j immediately before i. In
  the real prompt j usually ends farther back, with other passages in between, and
  the prefix is farther from both. Under RoPE the attention of i to j depends on that
  distance, so `delta(i|j)` is j's effect at distance zero standing in for its effect
  at the true distance. The arm `add_all_tg` removes that mismatch as an upper bound:
  base and pairs are encoded at the **true** positions of i and j (the positions in
  between are left empty). It is not cacheable across prompts.

| arm | assembled K/V of passage i | pair encodes |
|---|---|---|
| `shared` (= base only) | base(i) | 0 |
| `add_all` | base + every delta(i\|j), j < i | m(m−1)/2 |
| `add_top1`, `add_top2` | base + the 1 or 2 deltas with the largest value-delta norm for that i | the same pairs must exist to rank them |
| `add_mean` (diagnostic, not in the original plan) | base + the **mean** of the deltas | same |
| `add_all_tg` | true-gap base + true-gap deltas | m(m−1)/2, not reusable |

Value-delta norm of (i|j) = sqrt of the layer-mean of ‖ΔV_l‖² / ‖V_base,l‖². `add_mean`
was added after the first CPU checks: if every delta carries a component that only
says "something precedes me", `add_all` counts it i−1 times and the mean counts it
once.

Reported: **(a)** the additivity residual per layer (relative squared error of the
assembled K/V to the true in-context K/V over passages 2…m) for base, all, mean,
top1, top2, the true-gap variants and `oracle1`, the single predecessor that minimises
the residual when chosen with the truth; **(b)** the delta-norm matrix as an empirical
dependency graph on HotpotQA distractor (10 paragraphs, all ordered pairs encoded):
does the gold supporting pair have the largest mutual delta, against chance 1/45 and
against a length-only baseline; **(c)** F1 and the paired distances to `full` on those
items and on A's items; **(d)** B2 with demos. The offline cost is logged per prompt
(`pairs`: pair encodes, token-forwards, seconds, and `x_ctx` = pair token-forwards in
units of one context encode). Each pair encode costs len(i) token-forwards because j's
own K/V in `[prefix][j][i]` are `base(j)`, already cached.

**Versus Superposition Prompting and Graph-KV.** Those declare a dependency
structure up front (a fork-join DAG of documents, or a graph given by the data) and
encode each node with attention restricted to its parents; Graph-KV fine-tunes the
model for it. E keeps the model frozen, never restricts attention, and does not
declare the graph: the cached objects are a per-passage base and a per-pair
correction, the link between passages is pairwise and order-free, and the dependency
graph is **read off** the delta norms. Whether second-order interactions are small
enough for this to work is exactly what the residual measures.

### Validation of the new mechanics (`tests/test_new_methods.py`, 0.5B, CPU, fp32)

| check | what it can catch | result |
|---|---|---|
| C1 `H_new == H_old`: stale vs full | plumbing | max abs logit diff 1.4e-05 |
| C2 reused passage K/V, rotated back by the header shift (29 → 26 tokens), vs HF's own forward with `H_old` | the stale cache is the call-1 computation; rotation by a negative shift | max abs KV diff 3.1e-05; vs the true (`H_new`) K/V: layer 0 exact, deeper layers differ (V cos dist up to 1.2e-03) |
| C3 stale + recompute all passage tokens vs full | plumbing of the blend path | max abs logit diff 2.2e-05 |
| D1 split at k = 0 vs full | re-entry from stored embeddings | max abs logit diff 2.3e-05 |
| D2 split at k = L vs `shared` | nothing recomputed | KV identical, logit diff 0 |
| D3 one chunk, re-enter at layers 1, 8, 12, 23 of 24 vs full | hidden-state capture and layer re-entry | max abs KV diff 4.9e-05, logit diff 1.7e-05 |
| D4 three chunks, k = 8 | which layers change | layers < k identical to `shared`; layer k equal through re-rotation (3.1e-05); upper-layer V distance to full 0.155 → 0.055 |
| D5 split + blend | selection and cost | blend 100 % equals split; unselected rows keep the isolated K/V |
| E1 two passages: base(2) + delta(2\|1) vs true K/V (adjacent and true-gap) | the delta algebra end to end | rel. 2.2e-07 of max abs K; logit diff ≤ 2.1e-05 (base alone is off by 10 in absolute K/V) |
| E2 dependent passage after a related vs an unrelated passage | delta responds to content | 0.463 vs 0.356. **The delta after an unrelated passage is smaller but not small** (77 % of the related one): most of a delta is "something precedes me" |
| E3 R(a−b) = R(a) − R(b), R(−d)R(d) = I, on random tensors and on a real delta | linearity, negative rotation | ≤ 4.8e-07 random, 1.5e-05 on real keys over all layers |
| E4 three passages | variants, pair counts, oracle ≤ top1 | passes; already here `add_all` (V residual 0.10) is worse than `add_mean` and `add_top1` (0.023), all better than base (0.20) |
| E5 additive `base` cache vs `shared` | same object | identical |

### What the CPU smoke already shows (0.5B model, 2–6 items per part: not a result)

Read these as "the pipeline produces sensible numbers", nothing more; the 3B run
decides.

* **C**: on 4 C1 items `stale` gave the same text as `full` 4/4, KL 0.0002 (`old`, the
  yardstick: 0.0002; `rerot`: 2.19), recomputing 1.9 % of the tokens. On 6 C2 items
  `full` answered the new value 5/6, `stale` 5/5 of those with 0 leaks, and `old`
  answered the old value 6/6.
* **D**: on 4 items, KL to `full` was 1.42 for `shared`, about the same for splits at
  k = 12, 16, 20 of 24 (1.47, 1.50, 1.44) and only dropped for k = 8 and 4 (0.52, 0.41):
  recomputing the top half of the stack did not help on this model.
* **E**: plain additivity fails. Summing all deltas is far worse than no delta at all
  (value residual 0.90 vs 0.10 for base on the graph items; 53 vs 0.32 with 32 TREC
  demos), and removing the gap mismatch (`add_all_tg`) does not rescue it. One delta
  helps: `add_top1` and `add_mean` cut the residual about 3× (0.035 and 0.031 vs 0.099)
  and `add_top2` is already worse than `add_top1`. Together with test E2 this says a
  delta is mostly a component common to "any predecessor" plus a smaller specific
  part, so deltas do not add; they are closer to interchangeable.

### Pre-registered analysis of C, D, E

Written in `analyze.py` (module docstring) before any GPU run; everything is paired by
item, with the same bootstrap/Wilcoxon/McNemar/Holm machinery as A–B2.

* **C1**: every arm vs `full` on the same item (F1 difference, same text, KL,
  `tf_lp_full`), per dataset and pooled, primary subset as in A. Pre-registered
  reading: `stale` is "indistinguishable from full at task level" only if the 95 % CI
  of F1(stale) − F1(full) lies inside ±0.03. `old` is shown as the yardstick. Per-layer
  K/V distance, stale next to rerot. Stale KL split by header shift = 0 / ≠ 0.
* **C2, C3**: label rates per arm with Wilson CIs; primary = among items where `full`
  answers `new`, the rate at which `stale` answers `new` and its **leak rate** (`old`
  or `both`); exact McNemar full vs stale.
* **D**: the A analysis on the D rows, the cost-quality curve, and paired contrasts
  (each split vs `shared`; the split closest in `flops_frac` to `blend15` vs `blend15`;
  split+blend vs both), Holm-corrected. B2: accuracy per arm, vs `full` and vs `shared`.
* **E**: residual table with paired CIs of residual(variant) − residual(base); gold-pair
  statistics (top-1 vs chance by exact binomial, MRR, rank percentile, length baseline,
  directed version); the A analysis plus each `add_*` vs `shared`; B2 as in D.

### Sizes and GPU cost of C + D + E

Defaults of the Kaggle script (and of `kvreuse.run`), chosen to keep the three
experiments near 4 GPU-h. Where they are smaller than the original plan it says so.

| part | default | plan | per unit on a T4 (estimate) | GPU-h |
|---|---|---|---|---|
| C1 | 100 per dataset (200 items) | 200 per dataset | 13.5 s/item | 0.75 |
| C2 | 200 items, passages capped at 2000 tokens | 200 | 5 s/item | 0.28 |
| C3 | 80 items, 2000 tokens | not fixed | 8 s/item (sentence-length answers) | 0.18 |
| D on A's items | 100 per dataset (200 items) | 200 per dataset | 25 s/item | 1.41 |
| D on B2 | 2 k × 3 orderings × 8 arms × 100 questions | 300 questions | 0.21 s/question | 0.28 |
| E graph (HotpotQA distractor) | 120 items | 200 | 16 s/item (135 pair encodes) | 0.53 |
| E on A's items | **20 per dataset (40 items)** | 200 per dataset | 47 s/item | 0.52 |
| E on B2 | 2 k × 3 orderings × 7 arms × 100 questions | 300 questions | 0.21 s/question + pair encodes | 0.33 |
| **total** | | | | **≈ 4.3 GPU-h (≈ 2.2 h wall on 2 × T4); ×1.3 pessimistic ≈ 5.6** |

E on A's items is the one cut hard, because **pair encodes dominate**: a 6000-token
prompt with about 10 passages needs 45 pair encodes for the adjacent scheme and 45
more for the true-gap bound, 4 to 4.5 context-encodes each (measured `x_ctx`), so one
item costs about 14 full prefills. At 200 per dataset E alone would take about
5 GPU-h. The additivity residual and the graph test do not need those long items;
the 40 items are there to check that the picture holds at A's context length. With the
plan's sizes for C and D (`KV_N_C1=200 KV_N_D=200 KV_N_D_B2=300`) the run is about
7 GPU-h.

How the estimate was derived: the CPU smoke of the bundled script (0.5B, fp32,
1500-token contexts, 24 min) gives each part's wall time in units of its own `full`
prefill (C1 4.1, C2 3.8, C3 6.7, D 7.7, E graph 15.2, E on A 14.4 prefills per item).
Those units are multiplied by the T4 full-prefill time **measured** in the 2026-12-01
run (3.3 s at about 5900 context tokens, 3B fp16; about 1.1 s at 2000) and corrected
where the GPU is overhead-bound instead of FLOP-bound: answers cost about 0.5–0.6 s
per arm (question prefill, decode at about 35 ms/token, teacher-forced pass), a short
pair encode about 0.07 s whatever its length, and B2-style questions 0.21 s each (B2
took 19 min per GPU for 5400 questions). The CPU machine was loaded during the smoke
(load average about 15), so the ratios are rough; the ×1.3 bound covers that.

## Running

```bash
uv sync
uv run pytest -s tests/                      # validation + both end-to-end smokes (25-40 min on CPU)
KVREUSE_SKIP_SMOKE=1 uv run pytest -s tests/ # validation only: V0-V5, T1-T5, C1-C3, D1-D5, E1-E5 (~5 min)

# local run (CPU, small model, short contexts)
uv run python -m kvreuse.run --exp A,B1,B2 --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \
    --n-a 3 --n-b1 3 --n-b2 3 --b2-seeds 0 --max-ctx 1500 --out results/smoke-cpu

# the new experiments (each part has its own size flag; 0 skips it)
uv run python -m kvreuse.run --exp C,D,E --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \
    --n-c1 2 --n-c2 6 --n-c3 4 --c2-max-ctx 800 --n-d 2 --n-d-b2 5 --n-e-graph 3 --n-e 1 --n-e-b2 5 \
    --b2-seeds 0 --max-ctx 1500 --out results/smoke-new
uv run python -m kvreuse.analyze results/smoke-new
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
* **Which experiments run: env `KV_EXPS`** (comma separated, from `A,B1,B2,C,D,E`).
  The bundled script now defaults to `C,D,E`; set `KV_EXPS=A,B1,B2` to reproduce the
  2026-12-01 run. Sizes of C/D/E: `KV_N_C1`, `KV_N_C2`, `KV_N_C3`, `KV_C2_MAX_CTX`,
  `KV_N_D`, `KV_N_D_B2`, `KV_N_E_GRAPH`, `KV_N_E`, `KV_N_E_B2` (see the size table
  above). Shards: `results/{C,D,E}_shard{g}of2.jsonl`, resumable like the others.
* Two worker processes, one per GPU (`CUDA_VISIBLE_DEVICES`), sharding items (A, B1)
  or (k, seed) configs (B2). Progress: one flushed line per block with done/total,
  s/unit, elapsed and ETA. Full logs in `/kaggle/working/logs/worker{g}.log`.
* Shards: `/kaggle/working/results/{A,B1,B2}_shard{g}of2.jsonl`, appended per finished
  unit. A rerun skips finished units. Across kernel versions, attach the previous
  version's output as an input and its `results/*.jsonl` are copied in first.
* Smoke: `KV_SMOKE=1` (or `--smoke`) runs 3 items per LongBench dataset, 5 B1 items
  and 5 TREC questions per config (seed 0), into `results_smoke/`. For C, D, E: 2 C1
  and 2 D items per dataset, 6 C2, 4 C3, 3 graph items, 1 E item per dataset and 5
  TREC questions per config.
* **Estimated cost of C + D + E: about 4.3 GPU-h (about 2.2 h wall on 2 × T4)**, see
  the size table above.
* **Estimated cost of the A/B1/B2 run (measured afterwards: 117.6 min wall): about 3.1 GPU-h (about 1.6 h wall on 2 × T4), with a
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
src/kvreuse/methods.py  C stale-context reuse, D layer-split reuse, E pairwise-additive deltas
src/kvreuse/data_new.py C headers (C1/C2/C3) and E's HotpotQA-distractor graph items
src/kvreuse/run_new.py  runners for C, D, E (dispatched from run.py)
src/kvreuse/analyze.py  pre-registered paired analysis (bootstrap, Wilcoxon, McNemar, Holm), A-E
tests/                  V0-V5 + T1-T5 validation, C/D/E exactness tests, scorer tests, two end-to-end smokes
kaggle/                 build.py, run_template.py, kv-beyond-prefix/{run.py,kernel-metadata.json}
RESULTS.md              results of the 2026-12-01 run (A, B1, B2); C, D, E not run on GPU yet
```
