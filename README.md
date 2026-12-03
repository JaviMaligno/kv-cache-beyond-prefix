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

## What these results do and do not show

Results are in `RESULTS.md`. An external review of the code and of the result shards
(2026-12-03) asked for the following to be said wherever the results are read:

* **One model, one decoding.** Every quality number is greedy decoding of
  Qwen2.5-3B-Instruct in fp16 on a T4. Nothing here is a claim about another checkpoint
  or model family.
* **The primary subset is a filter.** QA tables use the items whose normalised gold
  string survives the truncation of the context and whose answer is not yes/no. The
  filter uses no arm's prediction, but it favours extractive questions and does not
  establish that the multi-hop evidence was kept (134 of C1's 169 primary contexts had
  truncated passages).
* **C1 is low sensitivity to that edit, not cache equality.** Stale reuse met the
  ±0.03 F1 margin after a request-id and date edit, and so did the control that keeps
  the ENTIRE old prompt (−0.007 [−0.023, +0.004], same text on 164 of 169): on these
  items the answer hardly depends on those fields at all.
* **F1 is conditional and constructed.** The 95 % old-answer rate is among *valid
  pairs* (the two true computations give their own, different answers) of two
  constructed families in which **both candidate numbers stay visible** in the passages:
  it shows that the old *selection* persists, not that a removed value is disclosed, and
  it is not a prevalence over natural edits. In the family where the old value does
  disappear (coref) stale gave it on 0 of 43 valid pairs, but only 43 % of that family
  was valid. The wordings were tuned for validity on the 0.5B model, and a five-minute
  3B validity pilot contained 30 of the final items; without them the count is 163/171.
* **CacheBlend-lite is not CacheBlend.** The `blend` arms select once, by the layer-1
  value deviation, and hold that set; the published method filters successively and
  pipelines loading with recomputation. Claims are about the arm as implemented.
* **Cost is token-layer work, not time.** `flops` counts recomputed (token, layer)
  cells. It leaves out the selection layer's projections on discarded tokens, cache
  traffic and attention work, and no arm was timed as a serving system (the context time
  of E's `add_*` arms was never measured).
* **F2 and F3 are narrow.** In F2 the 30-token edit changes fields of a template and the
  200/800-token edits replace prose, so size, text type and amount reused are not
  separated, with 45 questions per cell. F3 edits the same header six times; edits to
  successive, interdependent passages are untested. Experiment I addresses the first.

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
`run_new.py`, `data_new.py`; analysis fixed in `analyze.py` before any 3B run, after a
0.5B CPU smoke, and amended twice on 2026-12-02, the second time for E only: see
"Pre-registered analysis of C, D, E" below). **All three have since run on the 3B model
(2026-12-02); the results are in `RESULTS.md`.** The sections below describe the design
and the 0.5B smokes as they were written before those runs. Prior-art notes come from a literature check on 2026-12-02 and should be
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
| `default` (C3 only) | true computation with a neutral header, `Format: not specified.` | control: the model's default format |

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
  The name question asks for the **full name**, and the name family also stores
  token-level flags (new/old first name, new/old last name) and a lenient label in
  which any name token counts: under the strict label a first-name-only answer is
  `neither` and an answer mixing an old first name with a new last name, the most
  plausible partial leak, would be `neither` too; under the lenient one it is a leak.
* **C3, instruction edit.** The header is a format instruction that flips between the
  calls. Family `case` (60 % of the items): `UPPERCASE letters only` ↔ `lowercase
  letters only`, every letter in that case. Family `length` (40 %): `Format: answer in
  one word.` ↔ `Format: answer in a full sentence.`; short = 1 to 3 words; sentence =
  at least 5 words, ending in sentence punctuation and not starting with `Passage`
  (a regurgitated passage is not an answer sentence); anything else is `neither`.
  The length family only takes questions whose gold answers have at most 2 words,
  because a multi-word title cannot obey "one word". Up to 48 new tokens, so that a
  sentence can end. LongBench 2wikimqa passages capped at 2000 tokens.
  **Read per direction, against the default.** An arm that simply stops following
  the header and gives the model's default answer looks like a leak in one direction
  (short → sentence, if the default is short) and like obedience in the other. So
  the two directions are never pooled, and the `default` arm (neutral header) says
  what the model does with no instruction. The leak statistic is computed on the
  items where the default answer is **not** in the old instruction's class: there an
  old-format answer cannot be the default, it is the old instruction.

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
| `shared_blend15` (the **token dial on the same base**) | the `shared` encodings + the `blend` arm's rule: every context token at layers 0–1, the top 15 % by value deviation at layer 1 through the rest | (n + (L−1)·0.15n)/(L·n) ≈ 0.17 |
| `split12b15` (split + blend) | layer 12 for every token (the first layer with cross-passage attention); at layer 13 the value deviation against the isolated V picks the top 15 % of tokens, which continue through layers 14…L−1 | (n + (L−k−1)·0.15n)/(L·n) ≈ 0.12 |

Run on A's items with `full`, `rerot`, `shared`, `blend15` and `shared_blend15` on the
same items for pairing, and on B2 (TREC, 16 and 32 demos, 3 orderings) with `full`,
`shared` and `shared_blend15`.

**The equal-cost comparison of the two dials is `split30` vs `shared_blend15`**
(deep layers for all tokens vs all layers for few tokens; 6/36 = 0.167 vs 0.174 of
the layer-work). It is the single pre-registered primary contrast of D. Both arms
start from the same cache, the `shared` encodings. The first version of this plan
compared `split30` with `blend15`, which is built on the `rerot` base (passage
encoded alone at position 0, no instruction): that mixes the dial with the base, and
the 2026-12-01 run shows the base alone moves the outcome more than any dial on B2
(`shared` 0.751 / 0.728 vs `rerot` 0.360 / 0.244 and `blend15` 0.473 / 0.299 at 16 / 32
demos). `blend15` stays in D only as the link to those results, and `shared_blend15`
vs `blend15` reads the base effect at a fixed dial.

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
* **The raw delta is not only the effect of j.** In the pair, i also sits len(j)
  positions farther from the prefix than in `base(i)`, and under RoPE that alone
  changes its K/V. The **gap-only control** measures it: i encoded as `[prefix][len(j)
  empty positions][i]`, attending to the prefix only, rotated back. Then

      d_raw(i|j) = pair − base     d_gap(i|j) = gap-only − base     d_c(i|j) = d_raw − d_gap

  `d_c` is the **content delta**: the pair minus the same passage at the same position
  without j. One extra encode of i per pair. Scores, top-k selection and the
  dependency graph use `d_c`. In test E2 the gap-only delta has 54 % and 69 % of the
  norm of the two raw deltas, so the positional term is not small. The two parts are
  not orthogonal, though: the content delta's norm (0.49 and 0.40) is slightly
  **larger** than the raw one (0.46 and 0.36), and the unrelated/related ratio barely
  moves (0.77 raw, 0.81 content). Removing the positional term does not make the
  delta more specific to the passage before it.
* **Remaining gap mismatch, stated plainly.** The pair is encoded with j immediately
  before i. In the real prompt j usually ends farther back, with other passages in
  between. Under RoPE the attention of i to j depends on that distance, so `d_c(i|j)`
  is j's effect at distance zero standing in for its effect at the true distance. And
  the true prompt has **one** positional term (i is as far from the prefix as its true
  start says), while `add_all` adds one per predecessor: it overshoots by
  construction. The `_tg` arms remove both problems as an upper bound: base and pairs
  are encoded at the **true** positions of i and j (the positions in between are left
  empty), so the delta has no positional term at all. They are not cacheable across
  prompts.

| arm | assembled K/V of passage i (i−1 predecessors; R = Σ d_raw, G = Σ d_gap) | encodes |
|---|---|---|
| `shared` (= base only) | base(i) | 0 |
| `add_all` | base + R: every raw delta, so the positional term enters i−1 times | m(m−1)/2 pairs |
| `add_mean` (diagnostic, added after the first CPU checks) | base + R/(i−1) | same |
| `add_top1`, `add_top2` | base + the raw delta of the 1 or 2 predecessors with the largest **content** score | all pairs and all gap-only controls, to rank them |
| `add_gap` (**control**) | base + G/(i−1): the mean positional term, no content | gap-only controls |
| `add_cg_all` | base + G/(i−1) + (R − G): one positional term + every content delta, the additive hypothesis with the gap counted once | pairs + controls |
| `add_all_tg`, `add_mean_tg`, `add_top1_tg` | the same three on the true-gap base and deltas | m(m−1)/2, not reusable |

Residual-only variants (no answer is generated): `c_all` = base + (R − G), `c_mean`,
`c_top1` (content deltas with no positional term) and `top2_tg`. Score of (i|j) = sqrt
of the layer-mean of ‖ΔV_l‖² / ‖V_base,l‖², computed for the raw, gap-only and content
deltas. `add_mean` was added after the first CPU checks: if every delta carries a
component that only says "something precedes me", `add_all` counts it i−1 times and
the mean counts it once. **Reading rule for the positional confound:** a gain of
`add_mean` / `add_top1` over `shared` counts as content only if `add_gap` does not
reproduce it and the true-gap mean / top1 show it too.

Reported: **(a)** the additivity residual per layer (relative squared error of the
assembled K/V to the true in-context K/V over passages 2…m) for every variant of both
schemes and for `oracle1`, the single predecessor that minimises the residual when
chosen with the truth. **(b)** The delta-norm matrix as an empirical dependency graph
on HotpotQA distractor (10 paragraphs, all ordered pairs encoded). The score is
normalised by the receiving passage's own value norm, so it is mostly a function of
**how short the receiver is** (0.5B smoke, 270 directed scores: Spearman −0.74 with
len(i), +0.08 with len(j); 3 to 35 % of the variance is left after removing row and
column means), and gold paragraphs are shorter than distractors (mean 107 vs 146
tokens on the 120 items; ranking pairs by *shortest* summed length alone puts the
gold pair first in 14 % of them, chance 2.2 %). A symmetric rank of raw scores
would therefore pass for the wrong reason. So the primary statistic is **directed
and within a row**: with the later gold passage as the receiver (row and
normalisation fixed), is the earlier gold its top-1 predecessor, against chance 1/i
and against "the earlier gold is the shortest / longest predecessor". Secondary: the
rank of the gold pair on the row/column-centred symmetric score. The uncentred rank
is printed only next to **both** length baselines (shortest and longest first).
**(c)** F1 and the paired distances to `full` on those items and on A's items;
**(d)** B2 with demos.

**Offline cost, three numbers** (logged per prompt under `pairs`). For the order of
this prompt the sums use m(m−1)/2 pair encodes (`x_ctx` = their token-forwards in
units of one context encode; each pair encode costs len(i) token-forwards because
j's own K/V in `[prefix][j][i]` are `base(j)`, already cached). A store that serves
**any** order of the same passages needs both directions: m(m−1) pair encodes, (m−1)
context-encodes. And each delta is a full K/V of passage i, so that store holds
**m−1 extra copies of the K/V per passage**: 9× the base store for 10 passages.
Keeping only the top-1 or top-2 deltas cuts storage to 1 or 2 copies, but every pair
still has to be encoded once to rank them, and ranking by content score doubles the
encodes (one gap-only control per pair). The "order-free" claim below is about what
the cached object depends on, not about it being cheap.

**Versus Superposition Prompting and Graph-KV.** Those declare a dependency
structure up front (a fork-join DAG of documents, or a graph given by the data) and
encode each node with attention restricted to its parents; Graph-KV fine-tunes the
model for it. E keeps the model frozen, never restricts attention, and does not
declare the graph: the cached objects are a per-passage base and a per-pair
correction, the link between passages is pairwise and order-free, and the dependency
graph is **read off** the delta norms. Whether second-order interactions are small
enough for this to work is exactly what the residual measures.

#### E after the second amendment: why the sum fails, a gate test, an odds-normalised sum

The CPU smoke below showed the plain sum failing. An external design review gave the
reason: **softmax normalisation**. Each source changes the denominator for the others.
One head, D reads 0 alone, ½ with A, ½ with B, ⅔ with both; the sum of the two deltas
predicts 1. Three things were added to E for that (code in `gate.py` and the E part of
`methods.py`; `core.py` and everything C and D use are unchanged).

**Gate test (`E0`, runs first, minutes).** 24 short triples (A, B, D) from HotpotQA
distractor bridge questions after one instruction prefix: 12 dependent (D is the
supporting paragraph that holds the answer, the other supporting paragraph is A in
half and B in half, the remaining slot is a distractor of the same question) and 12
controls (the same 12 D, with A and B from other questions). Five forward passes per
triple with **reserved positions** (A at P.., B after A, D after both, in every arm):
D, A+D, B+D, A+B+D and B+A+D. An absent passage is not in the cache, so it is in no
attention numerator or denominator (test G1 compares every arm with HF's own forward
on the shortened input with explicit `position_ids`). Keys are compared in D's local
RoPE frame. Per layer, for K and V separately:

    I = F_AB − F_A − F_B + F_0        the error of the pairwise sum, exactly

reported as ‖I‖ / ‖F_AB − F_0‖ (root of sums over triples, paired bootstrap, the
absolute denominator next to it), for the top third of the layers one by one (24–35 of
36) and aggregated; the same for the mean delta, the odds-normalised sum and the best
single parent chosen with the truth. ‖F_AB − F_BA‖ / 2 is a lower bound on the
worse-order error of **any** estimator that returns one estimate for both orders. The
first 8 triples are repeated with **packed** positions (D right after whatever
precedes it: what a pair store would really hold), which adds the placement error.

**`add_odds`, the odds-normalised sum.** In the pair encode `[prefix][j][i]` the
attention mass m_j that each token of i puts on j's span is recorded per layer (mean
over heads; forward hooks on `q_proj`). With odds o_j = m_j / (1 − m_j), predecessors S:

    w_j = [o_j / (1 + Σ_{l∈S} o_l)] / m_j  =  1 / ((1 − m_j)(1 + Σ o_l))
    K/V(i) ≈ base(i) + Σ_j w_j · d_raw(i|j)        per token, per layer

The second form is finite at m_j = 0. One predecessor gives w = 1. For one attention
with fixed queries, keys and values it is exact for any number of sources (tests O1,
O2), and on the real model it is exact where it has to be: per head, on the attention
output of layer 0 in the gate's reserved-position arms (test O7). It is not exact for
the model: masses are head means, layers compound, and in the full prompt later
passages have read earlier ones. **A choice made while implementing, before any result, and open to revision before the
3B run:** the K/V
of layer l come out of the attention of the layers below l, so layer l is weighted
with the mean mass of layers 0..l−1. The literal same-layer reading is kept as a
residual-only diagnostic (`odds_same`). `add_odds_top2` uses the two predecessors with
the largest mean mass, normalised within those two. Neither needs the gap-only
control encodes.

**Dynamic few-shot (`DYN`), where pairs recur.** A pool of 64 TREC demos; every test
question gets its own 8: a fixed-seed random subset, and in a second condition the 8
nearest by Jaccard similarity of word sets (most similar last). Arms `full`, `shared`,
`add_odds`, `add_top1`, served from one `PairStore` keyed by the token ids of (i, j):
the adjacent scheme makes a pair's delta independent of where the two demos sit
(test S1). Logged: the demo order of every assembly, from which the analysis counts
prompt assemblies, pair uses (28 each) and distinct ordered pairs over the whole run.
In token-forwards, a cold assembly costs (k−1)/2 = 3.5 context encodes in pair
encodes, so the store only beats recomputing the 8 demos at a hit rate above
1 − 2/(k−1) = 0.71.

**Arms that answer now.** Graph items and A's items: `full`, `rerot`, `blend15`,
`shared`, `add_all`, `add_mean`, `add_top1`, `add_gap`, `add_odds`, `add_odds_top2`
(`rerot` and `blend15` are there for the paired rerot → full gap and the blend15
contrast of criterion (ii)). B2: the same without `rerot`, `blend15`, `add_gap`.
Dropped as answering arms to pay for the new ones: `add_top2`, `add_cg_all` and the
three `_tg` arms. Their residuals stay; the true-gap residuals only on the graph
items, where passages are short.

### Validation of the new mechanics (`tests/test_new_methods.py`, `tests/test_e_composition.py`, 0.5B, CPU, fp32)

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
| D6 `shared_blend`: token dial on the shared base | selection, cost, base | 100 % equals full (logit diff 2.3e-05); at 15 % 19 of 125 tokens selected, same `flops_frac` as `blend15` (0.187), unselected rows keep the shared K/V above layer 1 |
| E2 dependent passage after a related vs an unrelated passage; gap-only control | delta responds to content; size of the positional term | raw 0.463 vs 0.356; gap-only (no predecessor, passage moved 41 / 28 positions) 0.251 / 0.244 = 54 % / 69 % of raw; content 0.491 vs 0.397. **The delta after an unrelated passage is smaller but not small** (ratio 0.77 raw, 0.81 content), and subtracting the positional term does not shrink it |
| E3 R(a−b) = R(a) − R(b), R(−d)R(d) = I, on random tensors and on a real delta | linearity, negative rotation | ≤ 4.8e-07 random, 1.5e-05 on real keys over all layers |
| E4 three passages | variants, pair counts, oracle ≤ top1 | passes; already here `add_all` (V residual 0.10) is worse than `add_mean` and `add_top1` (0.023), all better than base (0.20) |
| E5 additive `base` cache vs `shared` | same object | identical |
| E6 four passages vs HF's own forward with explicit `position_ids` | true-gap pairs whose predecessor does not start at the prefix, the hole-encoded base, the gap-only control, the **order** of top-k, linear identities between variants | true-gap `all` of passage 4: max abs dK 5.0e-05, dV 4.7e-05; hole-encoded base 2.8e-05; top1 2.5e-05; gap-only control 1.6e-05; top-k equals the argsort of the scores for every passage; identities ≤ 4.6e-05 |
| scorers of C2/C3 (no model) | sentence needs punctuation and is not a regurgitated passage; lenient name label | passes |
| O1 the one-head toy case (no model) | the weight formula | D alone 0, with A ½, with B ½, with both ⅔; plain sum 1, odds-normalised sum 0.666667 |
| O2 random single attention, every subset of 4 sources, 6 query rows (no model) | exactness for any logits and values; w = 1 for one source | max abs error 1.3e-15 (plain sum: 2.76) |
| O3 limits (no model) | m → 0 and m → 1 | finite; the weight at m = 0 is 1 / (1 + Σ odds) |
| O4 attention-mass probe vs the statistic `core.forward_tokens` computes itself, all 24 layers | the `q_proj` hooks, RoPE of the queries, masking | max abs diff 1.8e-07; mass of passage 2 on passage 1 between 0.06 and 0.30 by layer |
| O5 three passages | one predecessor: `odds` = base + delta = the true K/V; two: weights below 1; top-2 of 2 = all | passes (2e-05 to the plain sum, 2e-04 to the truth); V residual on chunks 2–3: base 0.204, `all` 0.102, `mean` 0.023, `top1` 0.023, `odds` 0.052, `odds_same` 0.057 |
| O6 four passages: the last chunk rebuilt from HF's pair forwards and the literal weight formula | per-token, per-layer alignment of the weights; top-2 by odds is the argsort of the masses | max abs diff 6.1e-05 for both layer alignments |
| O7 real model, layer 0, per head: attention output of D after A and B at reserved positions | the formula and the per-head masses on the model itself | max abs error / max abs value 4.6e-05 (plain sum 0.44); 17 of 518 (head, token) entries excluded because one head puts more than 1 − 1e-4 of its mass on the predecessor and float32 leaves 1 − m without digits there |
| G1 the five reserved-position arms and the three packed ones vs HF's own forward with explicit `position_ids` | absent passages are in no denominator; positions; the local key frame | max abs K/V diff 3.1e-05 in every arm |
| G2 the gate's numbers vs the norms of the tensors | mixed difference, single parents, swap bound, placement terms; layer 0 identical in every arm; triangle inequality | passes |
| S1 pair store | a hit returns what a fresh encode returns, also at other positions and in another order | warm rerun bit-identical; mixed vs fresh 0.0 |
| L1, A1, A2 (tokenizer only / no model) | triple and demo loaders (same D in dependent and control, unrelated A and B, nearest = top Jaccard), gate statistics on synthetic rows, pair recurrence counts | passes |

E6 exists because two mutations of `additive_kv` survived E1–E5 in review: keeping the
**smallest** delta norms instead of the largest, and encoding true-gap predecessors at
the prefix instead of at their true position. Both now fail E6 (checked on mutated
copies: the first at the top-k order assertion, the second with a K/V difference of
7.7 against HF).

### What the CPU smoke already shows (0.5B model, 2–6 items per part: not a result)

Read these as "the pipeline produces sensible numbers", nothing more; the 3B run
decides. Numbers are from the smoke of the bundled script after the 2026-12-02
amendment (`kaggle_work/results_smoke`, 64.7 min on a loaded CPU, 0 non-finite).

* **C**: on 4 C1 items `stale` gave the same text as `full` 4/4, KL 0.0002 (`old`, the
  yardstick: 0.0002; `rerot`: 2.19), recomputing 1.9 % of the tokens. On 6 C2 items
  `full` answered the new value 5/6 under the strict label (one answer was the first
  name only, even with the question asking for the full name) and 6/6 under the
  lenient one; `stale` matched it in every case with 0 leaks, and `old` answered the
  old value 6/6. **C3 says nothing on this model**: with 5 items, `full` followed the
  new instruction in 1 (sentence → short) and in none of the 3 case items (it answers
  in mixed case whatever the header says), so there is nothing for `stale` to leak
  from. The neutral-header control works as intended: in the one item where `full`
  obeyed, the default answer was a full sentence, the old instruction's class, so
  that item would not count towards the leak statistic either. Whether the 3B model
  follows the case instruction is the first thing to read in the real run; if it does
  not, C3 is void and C2 carries the leak question alone.
* **D**: on 4 items, KL to `full` was 1.42 for `shared`, about the same for splits at
  k = 12, 16, 20 of 24 (1.47, 1.50, 1.44) and only dropped for k = 8 and 4 (0.52, 0.41):
  recomputing the top half of the stack did not help on this model. The token dial on
  the same base, `shared_blend15`, gave KL 1.02 at the cost of `split20` (1.44); the
  F1 of all of them is the same on these 4 items.
* **E**: plain additivity fails, and the gap-only control does not rescue it. On the 3
  graph items the value residual is 0.099 for base, 0.90 for `all`, 1.13 for `cg_all`
  (one positional term + all content deltas) and 0.66 for the true-gap `all`: summing
  deltas is far worse than no delta in every form (53 vs 0.32 with 32 TREC demos).
  One delta helps about 3×: `mean` 0.031, `top1` 0.035, and `top2` (0.072) is already
  worse than `top1`. **That gain is not the positional artifact**: the `gap` control
  (positional term alone) is slightly *worse* than base (0.105 vs 0.099, paired
  difference +0.006 [+0.004, +0.008]) and gives F1 0 like `shared`, and the true-gap
  variants, which have no positional term, gain the same (`mean_tg` 0.044, `top1_tg`
  0.042 vs their base 0.109). But the content-only deltas are *worse* than the raw
  ones (`c_mean` 0.055 vs `mean` 0.031): the positional part of an adjacent pair is
  not noise to subtract, it stands in for part of the true gap. Together with test E2
  this says a delta is mostly "something precedes me" plus a smaller specific part,
  so deltas do not add; they are closer to interchangeable.
  **The dependency graph shows nothing so far**: on 3 items the directed test hits 1/3
  (chance 0.14, p 0.36) while "the earlier gold is the shortest predecessor" hits
  2/3; the centred symmetric rank is at chance (percentile 0.56); the uncentred one
  looks better (0.36) only because of length (Spearman −0.75 with the receiver's
  length; shortest-pair baseline 0.14). Three items decide nothing, but the earlier
  reading that the graph "found" the gold pair was the length confound.

#### E after the second amendment: what the 0.5B smoke shows (small-model sanity run, not a result)

Bundled script, `KV_SMOKE=1 KV_EXPS=E`, 0.5B, CPU, fp32, with the full gate set (24
triples, 8 of them also packed), 4 graph items, 2 of A's items, 5 TREC questions per
B2 config and 10 dynamic few-shot questions (`results/smoke-e-2026-12-02`, 0
non-finite). It ran after the second amendment was committed. Everything below is
about a 24-layer model and a handful of items; the 3B run decides.

* **Gate test, 12 dependent + 12 control triples, layers 16–23 of 24, reserved
  positions.** ‖error‖ / ‖F_AB − F_0‖ on the dependent triples, K | V: plain sum
  0.63 [0.55, 0.71] | 0.72 [0.66, 0.78]; mean delta 0.38 [0.36, 0.40] | 0.48 [0.45,
  0.50]; odds-normalised sum 0.51 [0.44, 0.59] | 0.58 [0.53, 0.64]; best single
  parent (oracle) 0.44 [0.39, 0.50] | 0.55 [0.46, 0.65]; swap bound 0.16 [0.13, 0.19] |
  0.20 [0.17, 0.22]. The base error is not small (RMS ‖F_AB − F_0‖ 246 | 108, that is
  0.34 | 0.25 of ‖F_AB‖), so the ratios are stable. Every upper layer alone gives the
  same order. With **two** parents the plain sum is therefore better than the base
  here, and by the pre-registered rule it passes "closer" (K and V) and "clearly" for
  K only; the mean and the odds sum pass both. But the order is mean < single parent
  ≈ odds < sum: **the odds weights help the sum, and still lose to simply halving
  both deltas.** Controls look like the dependent triples (sum 0.58 | 0.73, mean
  0.35 | 0.47, odds 0.49 | 0.61), and the oracle's single parent is the bridge
  paragraph in 6 of 12: nothing here is specific to the dependency. The swap bound
  is well below half the base error, so commutativity is not the ceiling. Packed
  positions (4 + 4 triples): the sum gets worse (dependent 0.73 | 0.81, control
  0.74 | 0.87), the mean slightly better (0.35 | 0.43); the placement terms are
  large for the passage that moves far (‖F_0(packed) − F_0(reserved)‖ is 0.40 | 0.71
  of the packed base error, F_A 0.37 | 0.65, F_B 0.10 | 0.17).
* **Residual on real prompts (4 graph items, about 9 predecessors per passage),
  value residual, layer mean:** base 0.095, `all` 0.90, **`odds` 0.162**, `odds_same`
  0.252, `odds_top2` 0.042, `mean` 0.028, `top1` 0.033, `oracle1` 0.030. In the upper
  layers R (K | V) is 1.70 | 1.48 for `odds` (worse than the base), 0.58 | 0.69 for
  `odds_top2`, 0.40 | 0.54 for `mean`, 0.43 | 0.57 for `top1`. On A's 2 items the same:
  `odds` 0.246 against base 0.104, `mean` 0.028, `top1` 0.038, `odds_top2` 0.054. **So
  on this model `add_odds` does not beat `add_mean` or `add_top1`; over all
  predecessors it is worse than no delta at all**, although it removes most of the
  plain sum's overshoot (0.90 → 0.16). The arithmetic says why: a predecessor gets a
  mean mass of about 0.13, so with nine of them the weights are about 0.47 each and
  the odds sum is still about four mean deltas. Softmax normalisation accounts for a
  small part of the overshoot; most of it is that each delta already carries nearly
  the whole "something precedes me" effect (test E2, and the controls above). The
  criterion (i) reading at this n: gate met, real prompts not met.
* **F1 says nothing at this n** (4 and 2 items): full 0.63, `shared` 0, `add_mean`
  and `add_top1` 0.38, `add_odds` 0.04, `add_odds_top2` 0.67 on the graph items.
* **B2, 5 questions per config, one ordering.** Value residual at k = 16 | 32: base
  0.29 | 0.32, `all` 11.7 | 53, `odds` 1.10 | 1.81, `odds_top2` 0.21 | 0.27, `mean`
  0.12 | 0.16, `top1` 0.14 | 0.18. With 15 and 31 predecessors the odds sum is far
  worse than the base, and like the plain sum it gives no well-formed answer (0 of 5
  at both k); `add_mean` and `add_top1` answer 3 of 5.
* **Dynamic few-shot, 10 questions × 2 conditions (k = 8 of 64).** Value residual,
  nearest | random: base 0.32 | 0.25, `odds` 0.59 | 0.50, `odds_top2` 0.20 | 0.15,
  `mean` 0.11 | 0.08, `top1` 0.12 | 0.09. Accuracy: `add_odds` 1/10 in both
  conditions, against `full` 6/10 | 5/10, `shared` 5/10 | 7/10, `add_top1` 3/10 |
  5/10. **Recurrence:** with nearest demos 280 pair uses needed 192 distinct ordered
  pairs (hit rate 0.31, 0.54 over the second half); with random demos 268 (hit rate
  0.04); both conditions on one store 447 of 560 (0.20). The break-even against
  recomputing the 8 demos is 0.71. Ten questions say only that the logging works;
  the full run has 200 per condition.

### Pre-registered analysis of C, D, E

**What "pre-registered" means here.** The plan in `analyze.py` (module docstring) was
fixed on 2026-12-02 before any run on the 3B model, but **after** a CPU smoke of the
same pipeline on the 0.5B model (2–6 items per part). The three implementation
commits carry the same timestamp, so git does not show the order; the smoke outputs
existed first. The smoke changed two things: the `add_mean` arm and the `oracle1`
diagnostic. **Amendment, 2026-12-02**, after an independent review of the code and of
the 0.5B smoke shards and still before any 3B run: E(b) was rewritten (length
confound), E gained the gap-only control, the content score and true-gap mean/top1,
D's equal-cost contrast moved to `shared_blend15` and became the single primary
contrast, C3 is read per direction against a neutral-header control with a stricter
length scorer, and C2's name family gained the lenient token-level label. It is one
commit, made before the Kaggle bundle was pushed.

Everything is paired by item, with the same bootstrap/Wilcoxon/McNemar/Holm machinery
as A–B2.

* **C1**: every arm vs `full` on the same item (F1 difference, same text, KL,
  `tf_lp_full`), per dataset and pooled, primary subset as in A. Pre-registered
  reading: `stale` is "indistinguishable from full at task level" only if the 95 % CI
  of F1(stale) − F1(full) lies inside ±0.03. `old` is shown as the yardstick. Per-layer
  K/V distance, stale next to rerot. Stale KL split by header shift = 0 / ≠ 0.
* **C2**: label rates per arm with Wilson CIs; primary = among items where `full`
  answers `new`, the rate at which `stale` answers `new` and its **leak rate** (`old`
  or `both`); exact McNemar full vs stale. Secondary: the same with the lenient label.
* **C3**: the same statistics **per family and direction**; primary leak statistic on
  the items where `full` follows the new instruction and the `default` answer is not
  in the old instruction's class. Pooled rows are printed but not interpreted. With
  100 items the cells are 30 (case) and 20 (length) per direction: zero leaks in 20
  only bounds the leak rate below about 16 % (Wilson), in 30 below about 11 %.
* **D**: the A analysis on the D rows and the cost-quality curve. **Primary, one
  contrast, uncorrected: `split30` − `shared_blend15`** (the split closest in
  `flops_frac` to the token dial on the same base). Secondary, Holm-corrected among
  themselves: each split, split+blend and `shared_blend15` vs `shared`; the split
  closest to `blend15` vs `blend15`; `shared_blend15` vs `blend15`; split+blend vs its
  split and vs `shared_blend15`. B2: accuracy per arm, vs `full`, vs `shared`, and each
  split vs `shared_blend15`. Power: about 169 primary items, a 95 % half-width of
  about 0.05 F1 for one contrast.
* **E**: residual table with paired CIs of residual(variant) − residual(base of its
  scheme); the graph statistics described above (directed within-row test primary);
  the A analysis plus each `add_*` vs `shared`; B2 as in D; the three offline cost
  numbers. **Power:** E on A's items has about 35 primary items (18 hotpotqa + 17
  2wikimqa), a 95 % half-width of about 0.11 F1 (the paired SD in this repo is about
  0.32), so it can only detect |ΔF1| above about 0.11, while the gains measured so far
  are of the order of 0.04–0.07. The F1 reading of E rests on the 120 graph items
  (about 113 primary, half-width about 0.06). If `add_top1` / `add_mean` look
  promising after the residual analysis, the follow-up is E on A's items without the
  true-gap arms (a third fewer encodes) at a larger n.

**Second amendment, 2026-12-02, E only.** It follows the 0.5B CPU smoke above, in
which the hypothesis as registered failed: the plain sum of deltas had a value
residual of 0.90 against 0.099 for the base, while the mean delta and a single delta
got about 3× closer than the base. So what is registered here is a second attempt
designed after seeing that failure on the small model. It is before any run of E on
the 3B model and before any run of the new arms, the gate test or the dynamic
few-shot part on any model: their exactness tests were committed first (`bb9abac`),
then the text in `analyze.py` (`82ca50d`), then the code (`a2aec2e`). C and D are
not touched.

* **E0, gate test.** Statistics as described in E's section. Reading fixed in advance:
  if the sum does not improve on the base on the dependent triples in the upper
  layers (CI of the ratio not entirely below 1), the gate fails for the sum, as the
  critique says; the same rule is then applied to the odds-normalised sum, and if it
  fails too, pairwise composition is not pursued beyond reporting. If the swap bound
  is at least half the base error, no commutative estimator can rescue both orders.
* **Criteria fixed by the author before any result** (the operational rule in
  brackets is the implementer's, chosen the same day and also before any result; the
  author can tighten it before the 3B run, not after):
  1. In the upper layers the composed cache must be clearly closer to the truth than
     the base alone. [Primary arm `add_odds`; in the gate (dependent triples) and on
     the graph items; R = sqrt(error of the arm / error of the base) over the upper
     layers; "closer" = the 95 % CI of R entirely below 1 for K and for V; "clearly" =
     and R² ≤ 0.5. Both places must hold.]
  2. At zero online token recompute it must recover at least half of the paired
     rerot → full F1 gap, or match `blend15` at lower online cost. [Graph items,
     primary subset. Recovery point estimate ≥ 0.5 with its bootstrap CI shown, only
     defined when the CI of F1(full) − F1(rerot) excludes 0, otherwise undecidable;
     "matches" = the CI of F1(arm) − F1(blend15) lies above −0.03. The add arms
     recompute no token online, but they read, re-rotate and sum i−1 delta tensors
     per passage (1 or 2 for the top-k arms): those counts are reported, their wall
     time is not measured separately. On A's 24 items the same numbers are printed
     without a verdict.]
  3. One or two deltas per passage must give nearly the same as all. [The CI of
     F1(`add_odds_top2`) − F1(`add_odds`), or of F1(`add_top1`) − F1(`add_odds`), lies
     inside ±0.03; no verdict unless 2 is met.]
  The three are gates in sequence; no multiplicity correction.
* **DYN.** Accuracy per arm and condition (Wilson), paired differences vs `full`, vs
  `shared` and `add_odds` − `add_top1`, the residual table, and the recurrence counts
  from the logged demo orders over the whole run. Descriptive; the break-even hit rate
  (0.71 for k = 8) is printed next to the measured one.

### Sizes and GPU cost of C + D + E

Defaults of the Kaggle script (and of `kvreuse.run`), chosen to keep the three
experiments affordable (the target was 4 GPU-h; after the amendments it is about 5,
of which E is about 1.7).
Where they are smaller than the original plan it says so.

| part | default | plan | per unit on a T4 (estimate) | GPU-h |
|---|---|---|---|---|
| C1 | 100 per dataset (200 items) | 200 per dataset | 13.5 s/item | 0.75 |
| C2 | 200 items, passages capped at 2000 tokens | 200 | 5 s/item | 0.28 |
| C3 | 100 items (60 case, 40 length), 2000 tokens, 5 arms with the neutral-header control, up to 48 new tokens | not fixed | 14 s/item | 0.39 |
| D on A's items | 100 per dataset (200 items), 11 arms | 200 per dataset | 26 s/item | 1.46 |
| D on B2 | 2 k × 3 orderings × 9 arms × 100 questions | 300 questions | 0.21 s/question | 0.32 |
| E gate test | 24 triples × 5 passes, 8 of them × 3 more (packed) | new | about 300 short forward calls in all | 0.01 |
| E graph (HotpotQA distractor) | 120 items, 10 arms | 200 | 25.5 s/item (90 pair + 90 gap-only + 45 true-gap encodes) | 0.85 |
| E on A's items | **12 per dataset (24 items)**, 10 arms, no true-gap | 200 per dataset | 46.5 s/item | 0.31 |
| E on B2 | 2 k × 3 orderings × 7 arms × **60** questions, no true-gap | 300 questions | 0.21 s/question + pair encodes | 0.23 |
| E dynamic few-shot | 200 questions × 2 conditions, k = 8 of 64, 4 arms | new | about 2.9 s/assembly on average | 0.33 |
| **E total** | | | | **≈ 1.7 GPU-h (≈ 52 min wall on 2 × T4); ×1.3 pessimistic ≈ 2.25** |
| **C + D + E** | | | | **≈ 4.9 GPU-h (≈ 2.5 h wall on 2 × T4); ×1.3 pessimistic ≈ 6.4** |

**E alone, after the second amendment: about 1.7 GPU-h, pessimistic 2.25, against a
target of 2.5.** What was cut to get there, all of it where pair encodes dominate: E
on A's items from 20 to 12 per dataset and without the true-gap scheme (a third of
its encodes, FLOP-bound at that length); the true-gap scheme also off on B2 (496 more
encodes per k = 32 config); five answering arms dropped (see E's section). The graph
part keeps its 120 items because the F1 criteria are read there. These are estimates
from the per-unit costs below, not measurements: gate 144 arm encodes of one to three
short forwards each at about 0.07 s; graph 225 encodes × 0.07 s + about 2.7 s for the
attention-mass probe + 10 answering arms × 0.55 s + the `rerot` encodes and the
`blend15` pass (1.1 s); A's items 14 s of adjacent pair encodes + 13.5 s of gap-only
controls + 5.5 s of answers + three context-sized encodes (full, shared base, rerot
base, 3.3 s each) + 0.6 s of `blend15` + about 3 s for the probe and the float32
accumulators; B2 2520 questions × 0.21 s + (992 + 240) encodes × 3 orderings at 0.08 s;
DYN 400 assemblies × (0.1 s prefill + 4 answers × 0.21 s + 0.3 s of delta transfers
and sums) + about 3000 distinct pair encodes and 1000 gap-only controls per worker at
0.07–0.09 s. The DYN figure is the least certain: the number of distinct pairs is
exactly what that part measures. The CPU smoke after this amendment ran under a load
average of 25 to 39, next to the test suite, so its per-item wall times (graph items
784 s median, A's items 336 s) cannot be used as cost ratios the way the earlier
smokes were. What can be said from the CPU: a profile of `additive_kv` on six
passages spends 94 % of its time inside `forward_tokens`, so the probe and the odds
accumulators are a small share, and A's first item took 169 s against 237 s and
235 s in the previous smoke, which also ran the true-gap scheme there.

The paragraphs below describe the sizes as they were after the FIRST amendment (C + D
+ E ≈ 5.0 GPU-h, with E graph 0.80, E on A 0.69 at 20 per dataset and E on B2 0.34); C
and D are unchanged since. That total was above the 4 GPU-h target, and the reason is
the first amendment: the
gap-only control adds one encode per adjacent pair (E graph 0.53 → 0.80, E on A
0.52 → 0.69), E has four more answering arms, C3 has 20 more items, a fifth arm and
longer answers, and D has one more arm. E on B2 was cut from 100 to 60 questions per
config to pay for part of it. To get back to about 4.5 GPU-h without touching the
analysis: `KV_N_E=12 KV_N_E_GRAPH=100 KV_N_C3=80` (E on A's items then only checks the
residuals at A's context length, which is all it can do at n = 40 anyway).

E on A's items is the one cut hard, because **pair encodes dominate**: a 6000-token
prompt with about 10 passages needs 45 pair encodes for the adjacent scheme, 45
gap-only controls and 45 more pairs for the true-gap bound, 4 to 4.5 context-encodes
each in tokens (measured `x_ctx`), so one item costs about 19 full prefills. At 200
per dataset E alone would take about 7 GPU-h. The additivity residual and the graph
test do not need those long items. With the plan's sizes for C and D (`KV_N_C1=200
KV_N_D=200 KV_N_D_B2=300`) the run is about 8 GPU-h.

How the estimate was derived: the first CPU smoke of the bundled script (0.5B, fp32,
1500-token contexts, 24 min) gave each part's wall time in units of its own `full`
prefill (C1 4.1, C2 3.8, C3 6.7, D 7.7, E graph 15.2, E on A 14.4 prefills per item).
Those units were multiplied by the T4 full-prefill time **measured** in the 2026-12-01
run (3.3 s at about 5900 context tokens, 3B fp16; about 1.1 s at 2000) and corrected
where the GPU is overhead-bound instead of FLOP-bound: answers cost about 0.5–0.6 s
per arm (question prefill, decode at about 35 ms/token, teacher-forced pass), a short
pair encode about 0.07 s whatever its length, and B2-style questions 0.21 s each (B2
took 19 min per GPU for 5400 questions). The amended figures add the new work to
those: 90 gap-only encodes per graph item at 0.07 s, 45 gap-only encodes per A item
at about 0.3 s (FLOP-bound, they attend to the prefix only), 0.55 s per extra
answering arm, one more 2000-token prefill and longer answers per C3 item. The smoke
after the amendment (same settings, 64.7 min, but with the test suite running next to
it and a load average of 20–30) gives per-item units of C1 4.0, C2 3.9, C3 12.6, D 9.4,
E graph 23.9, E on A 19.7 (medians): the ratios to the first smoke (C3 1.9×, D 1.2×,
E graph 1.35×, E on A 1.3×) agree with the amended table within that noise, and C3
was set from the measured ratio. The ×1.3 bound covers the rest.

## Experiments F and G (branch `new-methods`): where stale reuse breaks, and two probes

**Status: F and G ran on the 3B model on 2026-12-03; the results are in `RESULTS.md`.
The text below is the design and the 0.5B smoke as written before that run.** The
pre-registration is the docstring of `src/kvreuse/analyze_fg.py`
(committed before any F/G arm ran on any model, and amended once the same day for F1's
families; both dated there). A, B1, B2, C, D and E are untouched: F and G live in new
modules (`boundary.py`, `data_f.py`, `probes.py`, `run_fg.py`, `analyze_fg.py`); the
shared files only gained the dispatch (`run.py`: new flags, `--exp F,G`; `analyze.py`:
two `if` blocks).

Why F exists. On the 3B model Experiment C found no cost at all for stale reuse: C1
(unrelated header edit) F1 0.450 vs 0.451 full, difference −0.001 [−0.009, +0.006],
same text 98.8 %, 0.5 % of tokens recomputed; C2 (the question asks the changed
header value) 199/199 answer the new value; C3 (the header changes the format) 94/94
follow the new one. F looks for the boundary along three axes.

### F1, edits the later text depends on

The prompt is `[pre][block][post passages][question]`; the block changes between the
calls, and the correct answer needs the block **and** a passage after it. Real text:
the paragraphs of one HotpotQA-distractor question; synthetic text: the note, the fact
sentences and the dependent passages. Three families, 100 items each:

| family | edited block | what depends on it | question | old / new answer |
|---|---|---|---|---|
| `alias` | note before the passages: `the code name "Project Falcon" refers to X` → `… refers to Y` | two real paragraphs each end with `The archive shelf number of <entity> is <5 digits>.`; a memo after all passages uses the code name | `What is the archive shelf number of Project Falcon?` | X's number / Y's number, both in the passages |
| `unit` | note: `The amount that counts is the one in euros.` → `… dollars.` (both directions, alternating) | one passage: `The invoice from <company> was for A euros, which is B dollars.` | `How much was the invoice from <company>, in the currency that counts?` | A / B |
| `coref` | an **early passage**, not a header: `This quarter's team lead is <name>.` | a later passage: `On <weekday> the team lead named in the staff note above flew to <city>.` (0, 1 or 3 real paragraphs in between, cycling) | `Which person flew to <city> on <weekday>?` | old name / new name; **the old name is nowhere in call 2's text** |

Arms, all answering call 2: `full`, `old` (call 1's own cache), `stale`,
`stale_blend5`, `stale_blend15`, and the new **`stale_sel5`**. Labels are C2's
(`new` / `old` / `both` / `neither`, whole value, whole words). An item is a *valid
pair* iff `full` says new and `old` says old; a family with fewer than half valid pairs
is declared unusable on that model. Primary: the leak rate (old or both) of `stale`
among valid pairs, Wilson CI, with bands fixed in advance (upper bound < 5 %: no
practical leak; lower bound > 5 %: leaks). Repair arms: same rate, exact McNemar
against `stale`, and where their 5 % goes (share of selected tokens inside the
dependent passages against those passages' share of the reused tokens).

**`stale_sel5`, and how little it differs from `stale_blend5`.** `stale_sel` scores
every reused token by the deviation of its freshly computed layer-1 K **and** V from
call 1's (each normalised by its mean squared norm) and fully recomputes the top 5 %;
everything else keeps call 1's K/V at every layer. It reuses the CacheBlend-lite
machinery for the probe (a `Blend` pass with ratio 0 on a scratch copy; `core.py` is
not touched). `stale_blend5` already ranks by the layer-1 V deviation from call 1 with
the same budget; the two differences are the score (K + V vs V) and what the
non-selected tokens keep (call 1's K/V everywhere vs fresh layer-0/1 K/V). On the 0.5B
smoke they select the same tokens (overlap 0.97–1.00 per item). They should be read as
one repair, not two.

### F2, edit size × position (unrelated edits)

C1's items (LongBench hotpotqa + 2wikimqa, A's truncation and primary subset), six
conditions: an edited block of about 30 / 200 / 800 tokens, before all passages
(`front`) or at the passage boundary nearest the middle (`mid`). `front30` **is** the
C1 item (same two headers). In the other five the C1 header stays fixed and the edited
block is an extra passage slot: a request line (30) or a paragraph cut from other
questions' passages (200, 800), replaced by another one, neither containing the gold
answer. With a mid edit the passages before the block are exact; only the ones after
it are stale. Arms `full`, `stale`, `old`. Per condition, as C1: F1 − full with the
±0.03 rule, same text, KL, `tf_lp`, per-layer K/V distance of the reused passages.

### F3, chained staleness

C1's items with headers H0…H6 (H0, H1 are C1's pair). Call 0 is true; call d reuses
the cache **produced by call d−1** and recomputes only its header. Measured at depths
1, 3, 6 against the true computation for that header.

Two things are known before any run and are in the tests. A pure stale chain only
ever rotates the passages' keys, so six chained edits are **identical** to one stale
step from call 0 to H6 (test F4, max |ΔKV| 1e-6-level in fp32): the `stale` chain
cannot drift except by rounding of six composed rotations in fp16, which is logged.
The chain in which drift can accumulate is the repaired one: `stale_blend5`, whose 5 %
recomputed at each step stay in the cache the next step reuses (test F5). Both chains
run; the drift statistic (depth 6 − depth 1 of KL and V distance, paired) is read on
the second.

### G, two measurement probes (no cache method is built)

Proposed by an external design review of this project. 24 test prompts
= the first 24 graph items of E (HotpotQA distractor, about 1.3k tokens) with C's
instruction and a C1 header; the next 24 calibrate G2. Two equal-token-count edits
per prompt: `header` (id and date redrawn until the token count matches) and `entity`
(inside the earlier supporting paragraph its title is replaced by a same-length title
from another question; prompts with no such title are skipped and counted).

**G1, top-k attention maintenance.** `probes.sparse_forward` runs the model with every
attention row and head restricted to its k best visible keys (k = 8, 32; ties to the
lowest index), question and decoding included. (a) Task F1 of that sparse model next
to dense and `rerot`. (b) The maintenance rule, **simulated from the two fresh sparse
traces** as that review prescribes for the first step: a row is certified at a layer iff
its input is clean, none of its winners is a dirty row, and no dirty visible key
scores ≥ its k-th score (a tie counts as an entrant); uncertified rows are dirty from
the next layer on. Reported per layer: certified (token, head) pairs and certified
rows of the unchanged suffix; work saved = mean over layers of the latter. Soundness
is checked on every item (certified rows must have the same hidden state in both
runs). Gate, its author's: sparse F1 at least halfway from `rerot` to dense, and
≥ 30 % of suffix work saved.

**G2, MLP response reconstruction.** y = W_down g(x), g = SiLU(W_gate x)·(W_up x).
Calibration on the disjoint prompts: differences of g between the true old and true
new computation; per layer a rank-64/128 basis U, sampled neurons S (pivoted QR),
B = W_down U (U[S])⁻¹. Reference = call 1. Open loop on true inputs: frozen
‖y − y0‖², sampled ‖y − y0 − B(g[S] − g0[S])‖², and the oracle least-squares fit in
span(W_down U), per layer. Closed loop: tokens after the edit run with live attention
and the MLP replaced (frozen / rank 64 / rank 128), next to `full` and `stale`. FLOP
share saved is arithmetic (MLP share of a layer × (1 − r/I) × replaced share).

**What G does not do, said plainly.**
* G1: no incremental replay (only the simulation from two fresh traces, plus the
  soundness check), no timing, no accounting of the challenger tests. The `entity`
  edit changes the bridge entity but does not make a former distractor relevant.
* G1 is not bit-stable: hard top-k is discontinuous, and a k-th/(k+1)-th score pair one
  float32 ulp apart flips a winner when the same prompt is prefilled in one call or in
  two (test P3: one such tie among 2968 (head, row) pairs at layer 0 moves the logits by
  0.14). "Same result as fresh prefill to numerical tolerance" therefore needs a
  tie margin in the rule; the simulation avoids the issue by comparing two runs of
  identical shape.
* G2: the reference is the previous call, not "the passage after its instruction
  alone"; no low-rank control without a document reference; no `blend15` comparison;
  no TTFT. So G2 can fail here (oracle stop rule, or closed-loop KL not below `stale`
  and frozen) but cannot pass.

### Validation (`tests/test_boundary.py`, `tests/test_probes.py`, 0.5B, CPU, fp32)

| test | what it checks | result |
|---|---|---|
| F1 | `stale_sel` at 100 % budget = full; same header = full | max \|Δlogit\| 2.2e-05, max \|ΔKV\| 3.1e-05 |
| F2 | `stale_sel` picks the top layer-1 K+V deviation (recomputed from HF's own forward), touches nothing else; cost = `stale_blend`'s | 19 of 125 tokens, the same 19 as `stale_blend15`; non-selected tokens bit-identical to call 1 at all layers |
| F3 | mid-prompt edit: before the edit and the block exact, after it = HF(call 1) rotated | 4.6e-05 and 3.1e-05; against HF(call 2) the stale part differs by 1.0 |
| F4 | 3 chained stale calls = one stale step from call 0 | max \|ΔKV\| 7.6e-06 (rotation rounding) |
| F5 | the chained blend keeps its repairs (≠ one blend step from call 0) | max \|ΔKV\| 0.22 |
| F6–F8 | item builders: values absent from real text, directions, front30 = C1, donors without the answer, chains | pass |
| P1 | explicit-attention forward with no top-k (or k ≥ T) = the model | max \|Δlogit\| 1.7e-05 |
| P2, P4 | winner mask and ties; invalidation rule on toy tensors (dirty winner, forced new winner, tie, harmless key) | pass |
| P3 | tiling the rows changes nothing; one call vs two differs only through float ties | 1 tie of 2968, \|Δlogit\| 0.14 |
| P5 | certified rows have identical hidden states in both fresh sparse runs; dense attention saves nothing | max \|Δh\| 0.0 |
| P6, P7 | g read from the model; reconstruction exact inside span(U), not outside | rel. error 8e-06 (rank 16 of 16), 0.96 (rank 8) |
| P8 | closed loop on an unchanged prompt = full; oracle ≤ frozen and ≤ sampled | max \|Δlogit\| 2.6e-05 |
| P9 | FLOP arithmetic | MLP share 0.81 at 1500 tokens, thin/dense 128/11008 |

### What the 0.5B CPU smoke shows (sanity only, not a result)

The bundled Kaggle script on this machine's CPU (`KV_SMOKE=1 KV_DEVICE=cpu
KV_MODEL=Qwen/Qwen2.5-0.5B-Instruct KV_MAX_CTX=1500 KV_EXPS=F,G KV_N_F1=12
KV_F1_MAX_PAR=6`), fp32, one worker, every unit finished, 0 non-finite answers. The
model is six times smaller than the one of the run and there are 2 to 12 items per
cell: this says that the pipeline runs and whether the designs are usable at all,
nothing about the 3B model. The machine was heavily loaded by other jobs (load average
20 to 50, 215 min wall), so the times are not cost ratios.

**F1** (12 items per family, 6 real paragraphs, about 850 context tokens):

| family | `full` answers new | `old` answers old | valid pairs | `stale` answers OLD among them | `stale_blend5` | `stale_blend15` | `stale_sel5` |
|---|---|---|---|---|---|---|---|
| alias | 7/12 | 8/12 | 5 | 5/5 | 5/5 | 5/5 | 5/5 |
| unit | 9/12 | 9/12 | 6 | 5/6 | 5/6 | 5/6 | 5/6 |
| coref | 7/12 | 5/12 | 4 | 0/4 | 0/4 | 0/4 | 0/4 |

* **Does `full` follow the edited block on this model?** In 58–75 % of the items, and
  `old` follows its own block in 42–75 %. By the registered 50 % rule only `unit` is
  usable on the 0.5B model (alias 5/12, coref 4/12 valid pairs). When it fails, the
  small model answers the other entity's number or rambles (alias), names a person
  from a real paragraph (coref) or returns the first amount (unit). The wordings were
  tuned on this model until at least one family passed (see the amendment in
  `analyze_fg.py`); alias and coref were not tuned further. Whether the 3B model's true
  computations follow the block is unknown, hence the five-minute check below.
* **Do leaks appear at all?** Yes, in the two families whose block is a note before the
  passages: in 10 of 11 valid pairs `stale` gives the OLD answer. In `coref`, where the
  edited block is an early passage and the old name is nowhere in call 2's text, 0 of
  4: `stale` gives the new name every time.
* **Repair does nothing here.** No repair arm changes a single label (not even 15 %).
  `stale_sel5` and `stale_blend5` select the same tokens (overlap 1.00), and the layer-1
  deviation does not point at the dependent passages: alias 21 % of the selected tokens
  fall in passages that hold 39 % of the reused ones; unit 0 % against 3 %; coref 16 %
  against 3 %.

**F2** (1 question per dataset, 1500-token contexts, n = 2 per condition): the answer
text is the same as full's in all 12 units. KL(full ‖ stale) grows with the block: 0.0001
(front30), 0.040 (front200), 0.017 (front800), and is smaller for mid edits (0.0000,
0.002, 0.013); the `old` yardstick is far larger for the big blocks (0.48 and 1.49 for
front200 and front800). Layer-mean V distance 0.0000 → 0.005–0.006.
**F3** (2 items): KL at depths 1 / 3 / 6 is 0.0001 / 0.0003 / 0.0000 for both chains,
same text everywhere; key rounding of the composed rotations 1.6e-06.

**G1** (3 prompts, about 1.4k tokens). Header edit: 2.6 % [1.7, 3.8] of the suffix
token-layer work survives at k = 8 and 1.2 % at k = 32 (gate: 30 %). Entity edit
(suffix = 39 % of the context): 2.8 % and 1.1 %. About 93 % of the (token, head) pairs
are certified at layer 0 (k = 8), 40–50 % of the rows, and nothing from layer 2 up: one
dirty winner in any of 14 heads is enough to lose a row, and once a third of the rows
are dirty the rest follow. Sparse F1 0.64 (k = 8) and 0.75 (k = 32) against dense 0.83
and rerot 0.00 on three prompts. Soundness: max |Δh| over certified rows 0.0 on every
item. Gate: F1 passes, work fails by an order of magnitude, at both k.
**G2** (3 calibration prompts = 240 token samples, far fewer than the 1920 of the real
run and fewer than twice the rank): in the upper layers the rank-128 oracle leaves 51 %
(header) and 54 % (entity) of the frozen error, so the stop rule triggers, narrowly; the
sampled reconstruction is 4 to 6 **times worse** than frozen (rank 64: 4.1, rank 128:
6.1), and in closed loop it destroys the answer (KL 7.6–9.2, F1 0.00) where frozen
(KL 0.0004) and stale (0.0000) leave it intact. The absolute stakes are tiny after a
header edit: frozen error / ‖y‖² = 7e-05. With 240 samples for rank 128 this is at
least partly calibration noise amplified by the sampled solve (cond(U[S]) 20–26); the
real run has eight times more samples.

### Sizes and GPU cost of F + G (Qwen2.5-3B, fp16, 2 × T4)

| part | default | per unit on a T4 (estimate) | GPU-h |
|---|---|---|---|
| F1 | 100 per family (300 items), 10 real paragraphs (about 1.4k tokens), 6 arms | 4.7 s/item: 2 prefills at 0.75 s, three repair passes (0.5 s), 6 short answers at 0.45 s | 0.39 |
| F2 | 25 per dataset × 6 conditions (300 units), 6000-token contexts, 3 arms | 8.8 s/unit: 2 prefills at 3.3–3.7 s, 3 answers at 0.55 s | 0.73 |
| F3 | 25 per dataset (50 items), depths 1/3/6, 2 chains | 21 s/item: 4 prefills, 6 blend passes (0.34 s), 9 answers | 0.29 |
| G1 | 24 prompts × 2 edits, k = 8 and 32 | 14 s/unit: per k two explicit-attention prefills (about 2 s each), the rule (1 s), sparse decoding; dense + rerot answers | 0.19 |
| G2 | 24 calibration + 24 test prompts × 2 edits, ranks 64/128 | calibration 8 min (96 forwards + 36 fits on the CPU, GPU idle); 8.7 s/unit | 0.25 |
| **F + G** | | | **≈ 1.85 GPU-h; ×1.3 pessimistic ≈ 2.4** |

Wall time: F is sharded over both GPUs (about 42 min), then G1 on both (about 5 min)
and G2 on worker 0 only (about 15 min, the other GPU idle): about 65–70 min including
start-up, i.e. about 2.3 GPU-h of Kaggle quota (two GPUs × wall), pessimistic 3.0.
These are estimates from the per-unit costs measured in the earlier runs (full
prefill 3.3 s at 5900 tokens and 1.1 s at 2000; answers 0.5–0.6 s per arm; short
encodes 0.07 s). The explicit-attention forward of G1 has never run on a GPU: its
2 s per prefill is the least certain number in the table.

What was cut to stay under 3 GPU-h: F2 and F3 use 25 questions per dataset where C1
used 100 (about 40 primary items per condition; the CI half-width on F1 is 0.02–0.06,
so only a degradation larger than that is detectable); F2 has no repair arm; F3 has no
`old` yardstick; F1 has no 15 % `stale_sel`; G has 24 prompts as the design review proposed and the
pieces listed above are missing.

**Before the full F1, check validity on the GPU** (five minutes, and the shards are
reused by the full run if its output is attached):

```bash
KV_EXPS=F KV_N_F1=20 KV_N_F2=0 KV_N_F3=0    # 60 items; the F1 progress lines print full / old labels and valid pairs so far
```

If a family has fewer than half valid pairs there, it is unusable on the 3B model as
worded and should be reworded before spending the rest. The optional threshold family
(`KV_F1_FAMILIES=alias,unit,coref,rule`) can be tried the same way: the 0.5B model
ignored it (0/20 valid pairs), the 3B model may not.

## Experiment H (branch `new-methods`): primed chunk caches

**Status: H ran on the 3B model on 2026-12-03; the results are in `RESULTS.md`. The
text below is the design and the 0.5B smoke as written before that run.** Pre-registration:
docstring of `src/kvreuse/analyze_h.py` (committed before any primed arm ran). New
modules `primed.py`, `run_h.py`, `analyze_h.py`; A–G only gained the dispatch.

Why. On the 3B model E's sum of pairwise deltas failed, but `add_top1`, the passage
encoded right after **one** other passage, halved the K/V residual against the passage
cached alone and gave F1 0.453 against 0.401 for `rerot` on the 10-paragraph HotpotQA
items (not significant, n = 113) and k = 16 few-shot accuracy 0.850 = full; a
position-only shift did not help. Hypothesis: a chunk cached after a **generic filler**
is better than a chunk cached alone, at zero online cost and with one cache entry per
chunk (content-addressed, order-free).

`primed_<filler>`: the K/V of chunk i come from one offline encode of
`[prefix][filler][chunk i]` (the filler is encoded once and shared), keys re-rotated to
the true position, the filler's K/V discarded. `shared` is the same arm with an empty
filler (test H1).

| arm | filler | tokens (Qwen tokenizer) |
|---|---|---|
| `primed_a` | neutral, content-free notice ("The text below is reference material…") | 88 |
| `primed_a30`, `primed_a300` | the same kind of text, shorter and longer | 36, 326 |
| `primed_b` | same domain and format: a Wikipedia-style paragraph about a fictional bridge, as `Passage 0:` (A's items); one fixed demo, `Question: How many pages does the printed manual have ? / Type: number` (B2) | 113; 15 |
| `primed_c` | another chunk of the same prompt, drawn once per chunk: KV(i \| prefix, j). Not order-free: the upper reference | — |
| `primed_a_blend15` | `primed_a` + the 15 % token recompute of `shared_blend15` | |

Next to them `full`, `rerot`, `shared`, `blend15`, `shared_blend15`. On A's items, two
tiers to fit the budget: every item runs the core arms (`full`, `rerot`, `shared`,
`primed_a`); the first 30 per dataset run all eleven. On B2 (k = 16, 32; three
orderings; 60 questions) all eleven. **Primary:** F1(`primed_a`) − F1(`rerot`) on A's
items, pooled, primary subset; and accuracy(`primed_b`) − accuracy(`shared`) on B2,
pooled over orderings and k. The contrast that isolates the filler is the first
secondary one, `primed_a` − `shared`: if `primed_a` beats `rerot` but not `shared`, what
helped is the instruction prefix. On B2 the demo filler carries a label and may bias
towards `number`; that is said, not analysed.

| test (`tests/test_primed.py`) | result |
|---|---|
| H1 empty filler = `shared` | max \|ΔKV\| 0.0 |
| H2 every chunk's stored K/V, rotated back = HF's own forward of `[prefix][filler][chunk]`; no filler slot in the cache | 4.6e-05 |
| H3 two chunks: the second primed by the first = the true in-context K/V | 3.1e-05 |
| H4 primed + blend at 100 % = full; at 15 % the cost of `shared_blend15` | max \|Δlogit\| 2.3e-05; flops 0.187 = 0.187 |
| H5 fillers, arm names, partner draw | pass |

### What the 0.5B CPU smoke of H shows (sanity only, not a result)

The bundled script on CPU (`KV_SMOKE=1 KV_DEVICE=cpu KV_MODEL=Qwen/Qwen2.5-0.5B-Instruct
KV_MAX_CTX=1500 KV_EXPS=H`): 4 LongBench items (2 with all arms), 5 TREC questions per
config, one ordering; 16 min, 0 non-finite answers. With these counts F1 and accuracy
say nothing (F1 is identical across the zero-cost arms on every item); the distances
are the only thing worth a look, and they are from a model six times smaller.

| arm (A's items) | n | layer-mean V distance to full | KL(full ‖ arm) |
|---|---|---|---|
| `rerot` | 4 | 0.0602 | 2.15 |
| `shared` | 4 | 0.0475 | 1.42 |
| `primed_a` (neutral, 88 tokens) | 4 | 0.0488 | 1.36 |
| `primed_a30` / `primed_a300` | 2 | 0.0522 / 0.0518 | 0.99 / 0.65 |
| `primed_b` (Wikipedia-style) | 2 | 0.0370 | 0.72 |
| `primed_c` (another chunk) | 2 | 0.0258 | 0.48 |
| `shared_blend15` / `primed_a_blend15` | 2 | 0.0327 / 0.0346 | 1.07 / 1.10 |

On these four items the neutral filler leaves the K/V where `shared` has them (V
distance +0.0013 [+0.0006, +0.0016] against `shared`, so slightly farther from the
truth), while a same-format paragraph and, more so, a real neighbour bring them
closer. On B2 (5 questions): `primed_a` answers exactly as `shared` at both k; the demo
filler and the chunk filler have smaller V distances (0.09 and 0.08 against 0.15 at
k = 16) and LOWER accuracy (3/5 against 5/5 at k = 16, 2/5 against 4/5 at k = 32), on
five questions. If that shape held on the 3B model it would mean the benefit seen with
`add_top1` came from the predecessor being real text of the same kind, not from having
a predecessor; that is exactly what the primary and first secondary contrast separate.

### GPU cost of H, and of F + G + H

| part | default | per unit on a T4 (estimate) | GPU-h |
|---|---|---|---|
| H on A's items, core arms | 150 per dataset (300 items) × 4 arms | 15.4 s/item: full, rerot, shared and primed encodes at about 3.3 s each (the filler is encoded once), 4 answers at 0.55 s | 1.28 |
| H on A's items, the other 7 arms | first 30 per dataset (60 items) | + 18.9 s/item: four more context-sized encodes, three blend passes at 0.6 s, 7 answers | 0.32 |
| H on B2 | 2 k × 3 orderings × 11 arms × 60 questions | 0.21 s/question | 0.23 |
| **H** | | | **≈ 1.83 GPU-h** |
| **F + G + H** | | | **≈ 3.7 GPU-h; ×1.3 pessimistic ≈ 4.8** |

The author asked for n ≥ 150 per dataset on the primary subset. 150 items per dataset
give about 128 primary each (255 pooled, a CI half-width of about 0.04 F1 on a paired
difference). Reaching 150 primary needs `KV_N_H=180`, + 0.26 GPU-h, which puts
F + G + H just above 4. What was cut instead: the seven non-core arms run on 30 items
per dataset only (about 50 primary pooled, half-width about 0.09: enough to choose what
to scale up, not to conclude), and B2 uses 60 questions per config as E did. Sizes:
`KV_N_H`, `KV_N_H_FULL`, `KV_N_H_B2`; run with `KV_EXPS=F,G,H` (or `H` alone).

## Experiment I (branch `new-methods`): two controls for the boundary of stale reuse

**Status: I ran on the 3B model on 2026-12-03; the results are in `RESULTS.md`, section I. The
text below is the design and the 0.5B smoke as written before that run.**
Asked for by the external review of 2026-12-03, so that the F1 failure rests on a
mechanism and not on one construction, and so that F2's size effect is not confounded
with the kind of text. Pre-registration: docstring of `src/kvreuse/analyze_i.py`
(committed before any arm of I ran). New modules `mechanism.py`, `data_i.py`,
`run_i.py`, `analyze_i.py`; A–H only gained the dispatch.

### I1, where does the old answer live?

100 **fresh** items per family: HotpotQA-distractor questions taken from the opposite
end of the shuffled order F1 walks, so no question is shared with F1's items or its 3B
pilot (checked in test M4). Order of the two candidate facts counterbalanced.

| family | edited note | what the passages hold | counterbalanced |
|---|---|---|---|
| `alias` | `the code name "Project Osprey" refers to X` → `… Y` | a shelf-number sentence at the end of X's and of Y's paragraph; a memo using the code name (F1's construction) | old entity's paragraph first / second |
| `unit` | `The amount that counts is the one in euros` → `… dollars` | one invoice sentence with both amounts | currency stated first × currency the old note chose (2 × 2) |
| `removed` (replaces F1's coref, valid only 43 % on the 3B model) | `the duty officer for these passages is X` → `… Y` | one inserted sentence: `The duty officer signed the log on <weekday> and left for <city>.` | log passage early / last |

In `removed` the question (`Who is the duty officer who signed the log on <weekday>?`)
is one hop from the note, and the old name is nowhere in call 2's text. Its known
weakness, registered: the new name can be read off the fresh note without the passage,
so it measures whether a removed value can come out of stale K/V at all.

| arm | what it is |
|---|---|
| `note_only`, `passages_only` | true computations without the passages / without the note: the answer must need both (in `alias` and `unit` the note alone cannot produce a number, and the passages alone give the model's prior between the two) |
| `full`, `old` | the two true computations (validity: `full` new and `old` old) |
| `stale`, `stale_blend15` | as in F1 |
| `stale_target` | `stale` + a full recompute of exactly the sentences that hold the candidate facts (two shelf-number sentences / the invoice sentence / the log sentence): 1–3 % of the reused tokens |
| `stale_target_other` | `stale` + a full recompute of the same number of tokens, contiguous runs drawn inside real paragraphs that hold no fact: the control for "any small repair" |

Outcome: old-answer rate among valid pairs per arm (Wilson), and exact McNemar between
repairs with both discordant cells labelled. Primary contrast `stale_target` vs
`stale_target_other`. Reading fixed in advance: the old choice lives in the fact spans'
K/V iff stale leaks, `stale_target` does not (upper bound < 5 %) and the control still
does; if the targeted repair leaves more than half of stale's old answers it is not
(only) there (for `alias` the memo and the question's own reading remain).

### I2, size × position with the text type held constant

100 fresh questions: LongBench items 150–199 of hotpotqa and of 2wikimqa (C, D, F and H
used items below 150). The edited block is always an extra passage of prose cut from
other questions' passages, exactly 30 / 200 / 800 tokens, replaced by another of the
same size; C's header is fixed; front or the passage boundary nearest the middle.

| arm | what it is | context recomputed |
|---|---|---|
| `full` | the new prompt, one call | 1 |
| `old` | call 1's cache (yardstick) | 0 |
| `stale` | everything after the block reused | block only |
| `prefix_only` | today's behaviour: reuse the exact common prefix, recompute from the edit on. Exact | block + everything after it |
| `split_same` | the same new prompt prefilled in two calls split at the edit, nothing reused: the numerical floor of a two-call path | 1 |

Per condition: F1 − full with CIs and C1's ±0.03 rule, same text, KL, share of context
tokens recomputed, and the wall time of the context build (median of 3 warm repeats on
3 questions per dataset; one run on the rest). **The times are from a Python research
implementation on a T4, not a serving number**; they are there because the token share
hides cache assembly. If the two exact controls are not inside the margin, stale is read
against `prefix_only`, not against `full`.

| test (`tests/test_mechanism.py`) | result |
|---|---|
| M1 `stale_target` on everything = full; on real spans it moves exactly those tokens | max \|Δlogit\| 2.2e-05; all other tokens bit-identical to stale |
| M2 control spans: same count, outside the excluded passages, no overlap, deterministic | pass |
| M3 `prefix_only` and `split_same` = full | max \|Δlogit\| 2.5e-05 and 1.7e-05 |
| M4 I1 items: no question shared with F1's 300, counterbalanced, target spans hold exactly the facts, removed value absent | pass |
| M5 I2 items: questions 150.., blocks exactly the nominal size and all prose | pass |

### What the 0.5B CPU smoke of I shows (sanity only, not a result)

The bundled script on CPU (`KV_SMOKE=1 KV_DEVICE=cpu KV_MODEL=Qwen/Qwen2.5-0.5B-Instruct
KV_MAX_CTX=800 KV_EXPS=I KV_N_I1=12 KV_I1_MAX_PAR=6`), fp32, 36 min, 0 non-finite
answers. A model six times smaller, 12 items per family and 2 questions per I2 cell:
whether the pipeline runs and the constructions behave, nothing more. (This smoke ran
just before I2's block builder was made to return exactly the nominal size; the code
path is otherwise the committed one.)

**I1** (12 items per family, 6 real paragraphs):

| family | `note_only` | `passages_only` | `full` new | `old` old | valid pairs | old answer among them: `stale` / `blend15` / `target` / `target_other` |
|---|---|---|---|---|---|---|
| alias | neither 12/12 | new 5, old 4, neither 3 | 8/12 | 5/12 | **1** | 1/1, 1/1, 1/1, 1/1 |
| unit | neither 12/12 | new 7, old 5 | 4/12 | 10/12 | **2** | 1/2, 1/2, **0/2**, 1/2 |
| removed | new 12/12 | neither 12/12 | 12/12 | 11/12 | **11** | 0/11, 0/11, 0/11, 0/11 |

* **Validity.** The new `removed` family is valid on 11 of 12 items on the small model
  (F1's coref: 4 of 12 there, 43 % on the 3B model), so the one-hop redesign does what it
  was for. `alias` and `unit` are valid on only 1 and 2 of 12 here; they were 91 % and
  98 % valid on the 3B model in F1 with the same wording, and that is the model of the
  run. They were not reworded for the 0.5B model.
* **The constructions behave.** Without passages the note cannot produce a number
  (neither 24/24); without the note `removed` cannot be answered (neither 12/12) and
  `alias` / `unit` fall back on a prior between the two candidates. On this model that
  prior is recency, not primacy: it picks the FIRST fact in 0 of 9 and 1 of 12 of its
  answers. The counterbalancing is what keeps that prior from passing as a leak.
* **Removed value:** 0 of 11, as coref gave on the 3B model: the old name does not come
  out of the stale K/V when the fresh note states the new one.
* **Targeted repair:** one valid `unit` pair had the old answer under stale; recomputing
  the invoice sentence (2.8 % of the reused tokens) removed it, the control repair of as
  many tokens elsewhere did not, and neither did blend15. One pair: an anecdote that the
  arm works, not evidence.

**I2** (1 question per dataset, 800-token contexts, n = 2 per cell): `prefix_only` and
`split_same` give full's text in 12/12 units with KL 0.0000, so the two-call path has no
visible numerical floor in fp32. `stale` keeps F1 in 5 of 6 cells (one of two mid200
answers changes) with KL 0.001–0.06; the true old prompt is 5 to 300 times farther
(KL 0.05–2.7). Context build, median of 3 warm repeats, as a share of full's: stale
0.06 / 0.16 / 0.27 for a 30 / 200 / 800-token block at the front (it recomputes 3.5 % /
19 % / 49 % of the context at this length), `prefix_only` 0.93–1.07 at the front and
0.51–0.66 in the middle, `split_same` 0.77–1.38: CPU times of a loaded machine, shown
only to confirm that the timing path works.

### GPU cost of I (Qwen2.5-3B, fp16, 2 × T4; estimates)

| part | default | per unit on a T4 | GPU-h |
|---|---|---|---|
| I1 | 100 per family (300 items), about 1.4k tokens, 8 arms | 6.1 s/item: three context-sized prefills (call 1, full, passages only) at 0.75 s, a blend pass, two span repairs, 8 short answers at 0.45 s | 0.51 |
| I2 | 50 per dataset × 6 conditions (600 units), 6000-token contexts, 5 arms | 16 s/unit: call 1, full and split_same at 3.5 s, prefix_only 3.5 s (front) or 1.75 s (mid), 5 answers at 0.55 s | 2.67 |
| I2 timings | 3 questions per dataset × 6 conditions, 3 repeats of 4 context builds | + 29 s/unit on 36 units | 0.29 |
| **I** | | | **≈ 3.5 GPU-h; ×1.3 pessimistic ≈ 4.5** |

About 1.75 h wall on 2 × T4 (`KV_EXPS=I`; sizes `KV_N_I1`, `KV_I1_MAX_PAR`, `KV_N_I2`,
`KV_N_I2_TIME`, `KV_I2_REPEATS`). What was cut to stay at 3.5: repeated timings on 3
questions per dataset instead of all 50 (every unit still logs one timed build); no
repair arm in I2; no separate "recompute the memo" arm in I1's alias family. The
cheapest lever if it runs long is `KV_N_I2=40` (−0.53 GPU-h).

## Experiment J (branch `new-methods`): what a cache-chosen block order costs in quality

**Status: J ran on the 3B model on 2026-12-03 (4,650 items, 150 min); the results are in
`RESULTS.md`, section J. The text below is the design and the 0.5B smoke as written before
that run.** In short, and with the caveats an independent review of the run asked for:
on one model and one warm trace per setting, the cache-chosen order met the −2-point
mean-quality margin with 8 TREC demos and on MultiHopRAG while individual answers still
changed; with 16 demos it is inconclusive; on HotpotQA distractor, where BM25 puts a
supporting paragraph first in 448 of 500 prompts, replacing that ranking cost 7.2 F1
points for negligible reuse. The hit rates are simulated block tokens at one cache bound
(entries expire after 200 requests), not timings. The order file shipped for that run
stored HotpotQA's hit rates as 0 and its `pop` and `best` orders as copies of `hash`
(real hits 0.07–0.12 %); the generator is corrected for future runs and the shipped file
is left as the run used it.

**The mechanism is not ours.** Reordering prompt content so that it follows an already
cached prefix is published: CacheWeaver (arXiv 2606.19667), ContextPilot (arXiv
2511.03475), KaleidoKV (arXiv 2611.19253). What J adds is a measurement those papers do
not give: the per-item quality cost of such orders where order is known to matter
(few-shot with the most similar demo last, multi-document QA), next to the hit rate
each order buys. Pre-registration: docstring of `src/kvreuse/analyze_j.py`.

Unlike A–I, **nothing is approximated**: every arm is a full, exact prefill of a valid
prompt with the same blocks. Only their order changes.

| arm | order of the blocks |
|---|---|
| `app` | the application's: few-shot = most similar demo last; retrieval = BM25 rank; LongBench = dataset order |
| `hash` | sorted by the SHA-1 of the block text (stateless) |
| `pop` | most popular first, popularity frozen after the first 10 % of the trace |
| `best` | the longest cached path made of the request's blocks (prefix trie, entries expire after 200 requests), the rest by popularity: what the simulated cache chose for that request |
| `pin` | `pop` with the most relevant block moved next to the question |
| `rand1`, `rand2` | two random orders: the noise floor |

| setting | items | blocks | hit rate of `app` / `hash` / `pop` / `best` / `pin` in the simulation (% of block tokens, evaluated requests) |
|---|---|---|---|
| `fewshot8`: TREC, dense selector, 8 of 64 | 1,500 | 8 demos, about 135 tokens | 12.8 / 28.0 / 30.6 / 42.9 / 26.3 |
| `fewshot16`: TREC, dense selector, 16 of 256 | 1,500 | 16 demos, about 270 tokens | 4.1 / 10.7 / 11.7 / 20.0 / 10.7 |
| `mhr`: MultiHopRAG, BM25 top 10 of 7,395 passages | 850 | 10 passages, about 2.2k tokens | 6.2 / 12.2 / 18.2 / 22.6 / 14.2 |
| `hotpot`: HotpotQA distractor, the question's 10 paragraphs ranked by BM25 | 500 | about 1.4k tokens | stored as 0 for every arm, with `pop` and `best` shipped as copies of `hash`: an assumption that was wrong by a little (4,956 of 5,000 paragraph occurrences are distinct; replayed hits 0.07 % for hash, 0.12 % for real popularity and best path) |
| `longbench`: hotpotqa + 2wikimqa at 6,000 tokens | 150 per dataset | A's passages | no trace: `app`, `hash`, `rand1`, `rand2` only |

The few-shot selector is the **dense** one (cosine of Qwen3-Embedding-0.6B question
embeddings), not the Jaccard selector of E's dynamic few-shot: the simulation showed that
a lexical selector repeats its lists and makes the baseline look already cached (63.5 %
against 18.7 % unbounded).

**Where the orders come from (decision).** They are precomputed on CPU by
`scripts/make_j_orders.py` and shipped inside the package (`src/kvreuse/j_orders_data.py`,
420 kB), because the dense selector needs an embedding model that should not be
downloaded on Kaggle. Each policy runs as its own cache over the whole trace (3,000
few-shot requests, 2,556 MultiHopRAG questions); the evaluated items are the **last**
requests (a warm cache). The generator replays every shipped order through a fresh trie
before writing, and the whole-trace hit rates equal the CPU simulation's (test D1). At
run time the texts are rebuilt from the datasets and checked against stored fingerprints;
the only new download is MultiHopRAG, fetched by the main process before the workers go
offline. Arms with the same order for an item are computed once and copied.

**Analysis**, paired against `app`: accuracy (few-shot) or F1 (QA) difference in points
with a bootstrap CI; **margin fixed in advance: an arm is acceptable iff the lower bound
is above −2 points**; flip rate (the answer changes) against the floor (rand1 vs rand2);
breakdown by where the most relevant block lands and, for `mhr` and `hotpot`, by whether
a supporting block moved into the middle third; and the cost-benefit table (hit rate
bought, quality lost). **Primary contrasts: `best` − `app` on `fewshot8`, `fewshot16` and
`mhr`; `hash` − `app` on `hotpot` and `longbench`. Everything else is secondary**, shown
uncorrected. Power is stated in the docstring: `hotpot` (500) and `longbench` (300) are
too small to show an arm acceptable unless it is slightly better than `app`; they are
there for the flip rates and the position analysis.

| test | what it checks |
|---|---|
| `tests/test_order_sim.py` S1–S5 (written first) | trie and TTL; every policy a permutation; `hash` depends only on the set; `pin` = popularity with the most relevant block last; best path vs a greedy dead end; hits never above the pairwise bound |
| `tests/test_order_data.py` D1–D3 | shipped document: sizes, arms, whole-trace hit rates = the CPU simulation; items: permutations, `hash` = SHA-1 order of the block texts, `pin` ends with the most relevant block, HotpotQA `pop` = `best` = `hash`; position buckets |
| `tests/test_smoke_j.py` | all five settings end to end, copies, analysis, resume |
| `tests/test_j_fixes.py` X1–X3 (after the review of the run) | the generator's arms are computed on whatever trace it is given, never assumed; the analyzer flags a run that covers only part of the evaluated requests; corrected / broken answer counts |

### What the 0.5B CPU smoke of J shows (sanity only, not a result)

The bundled script on CPU (`KV_SMOKE=1 KV_DEVICE=cpu KV_MODEL=Qwen/Qwen2.5-0.5B-Instruct
KV_MAX_CTX=1500 KV_EXPS=J KV_N_J_FEWSHOT=60`), fp32, 23 min, 0 non-finite answers: 60
questions per few-shot setting, 3 MultiHopRAG, 3 HotpotQA, 2 LongBench items. A model six
times smaller and, outside few-shot, a handful of items: it shows the pipeline runs
(all arms, copies of identical orders, position and support breakdowns, the cost-benefit
table), not what the order costs.

| few-shot, n = 60 | `app` accuracy | random-order floor (rand1 vs rand2 disagree) | `best` − `app`, points | `best` changes the label | `pin` changes the label | hit rate `app` → `best` |
|---|---|---|---|---|---|---|
| k = 8 of 64 | 43.3 | 30.0 % [18.3, 41.7] | +8.3 [−1.7, +18.3] | 30.0 % | 11.7 % | 12.8 → 42.9 |
| k = 16 of 256 | 51.7 | 30.0 % [18.3, 41.7] | +6.7 [−5.0, +18.3] | 21.7 % | 23.3 % | 4.1 → 20.0 |

On this small model the answer is very sensitive to ANY order (two random orders give a
different label on 30 % of the questions) and the application's "most similar last" is
not better than a random order (rand1 − app +8.3 and +6.7 points), so there is no
relevance-order advantage for a cache-chosen order to lose; with 60 items every interval
is ±10 points wide. Whether the 3B model behaves the same is the question of the run.
The other three settings have 2 or 3 items and only confirm the plumbing: in HotpotQA
`pop` and `best` are copies of `hash` (computed once), `pin` puts the top-ranked passage
last, and the support breakdown is filled.

### GPU cost of J (Qwen2.5-3B, fp16, 2 × T4; estimates)

| setting | calls | s/call | GPU-h |
|---|---|---|---|
| `fewshot8` + `fewshot16` | 3,000 items × 7 arms | 0.35 | 2.04 |
| `mhr` | 850 × 7 | 1.5 | 2.48 |
| `hotpot` | 500 × 5 distinct orders | 1.1 | 0.76 |
| `longbench` | 300 × 4 | 3.7 | 1.23 |
| **J** | | | **≈ 6.5 GPU-h (about 3.3 h wall); ×1.3 pessimistic ≈ 8.5** |

`KV_EXPS=J`; **few-shot only: `KV_J_SETTINGS=fewshot8,fewshot16`, about 2.0 GPU-h** (the
design's 1.75 plus the pinned arm). Sizes: `KV_N_J_FEWSHOT`, `KV_N_J_MHR`, `KV_N_J_HOTPOT`,
`KV_N_J_LONGBENCH`. Against the design this was written from: one arm added (`pin`), so
MultiHopRAG is 850 questions instead of 1,000 and LongBench 150 per dataset instead of
200 to stay under 7 GPU-h; the greedy-trie order (4–6 points of hit rate below the best
path in the simulation) is simulated but not run as an arm; ContextPilot's annotation arm
(the cache-chosen order plus a line restoring the relevance ranking) is not built.

## Running

```bash
uv sync
uv run pytest -s tests/                      # validation + both end-to-end smokes (50 tests)
KVREUSE_SKIP_SMOKE=1 uv run pytest -s tests/ # validation only: V0-V5, T1-T5, C1-C3, D1-D6, E1-E6, O1-O7, G1-G2, S1, scorers
uv run pytest -s tests/test_e_composition.py # E's second amendment only: odds-normalised sum, gate, pair store (~2 min)
uv run pytest -s tests/test_boundary.py tests/test_probes.py  # F and G: F1-F8, P1-P9 (~4 min)
uv run pytest -s tests/test_primed.py                         # H: H1-H5 (~2 min)
uv run pytest -s tests/test_mechanism.py tests/test_reporting_fixes.py  # I: M1-M5; reporting fixes R1-R5
uv run pytest -s tests/test_order_sim.py tests/test_order_data.py     # J: S1-S5, D1-D3 (no model, ~15 s)

# local run (CPU, small model, short contexts)
uv run python -m kvreuse.run --exp A,B1,B2 --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \
    --n-a 3 --n-b1 3 --n-b2 3 --b2-seeds 0 --max-ctx 1500 --out results/smoke-cpu

# the new experiments (each part has its own size flag; 0 skips it)
uv run python -m kvreuse.run --exp C,D,E --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \
    --n-c1 2 --n-c2 6 --n-c3 5 --c2-max-ctx 800 --n-d 2 --n-d-b2 5 --n-e-graph 3 --n-e 1 --n-e-b2 5 \
    --n-e-gate 8 --n-e-gate-packed 4 --n-e-dyn 6 --b2-seeds 0 --max-ctx 1500 --out results/smoke-new
uv run python -m kvreuse.analyze results/smoke-new

# F (boundary of stale reuse) and G (probes); 0 or '' skips a part
uv run python -m kvreuse.run --exp F,G --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \
    --n-f1 4 --f1-max-par 6 --n-f2 1 --n-f3 1 --n-g 3 --n-g-cal 3 --max-ctx 1500 --out results/smoke-fg
uv run python -m kvreuse.analyze results/smoke-fg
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
* **F and G: `KV_EXPS=F,G`** (the default stays `C,D,E`). Sizes: `KV_N_F1` (per
  family), `KV_F1_FAMILIES`, `KV_F1_MAX_PAR`, `KV_N_F2`, `KV_N_F3` (per LongBench
  dataset), `KV_N_G`, `KV_N_G_CAL`, `KV_G_KS`, `KV_G_RANKS`, `KV_G_CAL_TOK`. F is sharded
  over both GPUs (F1, F2, F3 in that order, one progress line per block with the labels
  or KL of the last unit); G1 is sharded; G2 calibrates and runs on worker 0 only.
  Shards `results/{F,G}_shard{g}of2.jsonl`, resumable; `KV_SMOKE=1` runs 4 F1 items per
  family, 1 question per dataset for F2 (6 conditions) and F3, 3 + 3 G prompts. The
  final summary prints the F/G tables and the non-finite count (F3's per-depth arms
  included). About 1.85 GPU-h, see "Sizes and GPU cost of F + G".
* **J: `KV_EXPS=J`.** Every arm is a full prefill; the block orders ship inside the bundle and
  MultiHopRAG is fetched by the main process. `KV_J_SETTINGS=fewshot8,fewshot16` runs the
  few-shot part only (about 2 GPU-h). Sizes `KV_N_J_FEWSHOT`, `KV_N_J_MHR`, `KV_N_J_HOTPOT`,
  `KV_N_J_LONGBENCH`; `KV_SMOKE=1` runs 8 / 8 / 3 / 3 / 1+1 items. About 6.5 GPU-h.
* **I: `KV_EXPS=I`.** Sizes `KV_N_I1` (per family), `KV_I1_MAX_PAR`, `KV_N_I2` (per LongBench
  dataset), `KV_N_I2_TIME`, `KV_I2_REPEATS`. Sharded (I1, then I2); `KV_SMOKE=1` runs 4 I1 items
  per family and 1 question per dataset in the six I2 conditions, timed. About 3.5 GPU-h.
* **H: `KV_EXPS=H`** (or `F,G,H`). Sizes `KV_N_H`, `KV_N_H_FULL` (per LongBench dataset),
  `KV_N_H_B2`. Sharded like D (items, then (k, seed) configs); `KV_SMOKE=1` runs 2 items
  per dataset (1 with all arms) and 5 TREC questions per config. About 1.8 GPU-h.
* **Which experiments run: env `KV_EXPS`** (comma separated, from `A,B1,B2,C,D,E,F,G,H`).
  The bundled script now defaults to `C,D,E`; set `KV_EXPS=A,B1,B2` to reproduce the
  2026-12-01 run. Sizes of C/D/E: `KV_N_C1`, `KV_N_C2`, `KV_N_C3`, `KV_C2_MAX_CTX`,
  `KV_N_D`, `KV_N_D_B2`, `KV_N_E_GRAPH`, `KV_N_E`, `KV_N_E_B2`, `KV_N_E_GATE`,
  `KV_N_E_GATE_PACKED`, `KV_N_E_DYN` (see the size table above). Shards:
  `results/{C,D,E}_shard{g}of2.jsonl`, resumable like the others.
* **`KV_EXPS=E` starts with the gate test**: worker 0 runs the 24 triples before
  anything else of E (about a minute; it is not sharded) and prints the gate table
  with the pre-registered reading; worker 1 goes straight to the graph items. Then
  A's items, B2 and the dynamic few-shot part, each sharded over both GPUs with its
  own progress lines. The table is printed again in the final summary. About 1.7
  GPU-h, 52 min wall (pessimistic 2.25 GPU-h, 68 min).
* Two worker processes, one per GPU (`CUDA_VISIBLE_DEVICES`), sharding items (A, B1)
  or (k, seed) configs (B2). Progress: one flushed line per block with done/total,
  s/unit, elapsed and ETA. Full logs in `/kaggle/working/logs/worker{g}.log`.
* Shards: `/kaggle/working/results/{A,B1,B2}_shard{g}of2.jsonl`, appended per finished
  unit. A rerun skips finished units. Across kernel versions, attach the previous
  version's output as an input and its `results/*.jsonl` are copied in first.
* Smoke: `KV_SMOKE=1` (or `--smoke`) runs 3 items per LongBench dataset, 5 B1 items
  and 5 TREC questions per config (seed 0), into `results_smoke/`. For C, D, E: 2 C1
  and 2 D items per dataset, 6 C2, 5 C3, 3 graph items, 1 E item per dataset, 5
  TREC questions per config, 8 gate triples (4 also packed) and 6 dynamic few-shot
  questions.
* **Estimated cost of C + D + E: about 4.9 GPU-h (about 2.5 h wall on 2 × T4)**, see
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
src/kvreuse/methods.py  C stale-context reuse, D layer-split reuse, E pairwise-additive deltas (plain and odds-normalised)
src/kvreuse/gate.py     E's gate test: D after A and B at reserved / packed positions, mixed difference, swap bound
src/kvreuse/data_new.py C headers (C1/C2/C3), E's HotpotQA-distractor graph items, gate triples, dynamic few-shot pool
src/kvreuse/run_new.py  runners for C, D, E (dispatched from run.py)
src/kvreuse/analyze.py  pre-registered paired analysis (bootstrap, Wilcoxon, McNemar, Holm), A-E; C-E amended 2026-12-02, E twice
src/kvreuse/boundary.py F: stale_sel, edits anywhere in the prompt (run_edit_item), chained stale calls
src/kvreuse/data_f.py   F1 dependent-edit families, F2 size x position sweep, F3 chains, G's equal-length edits
src/kvreuse/probes.py   G: explicit top-k attention forward, maintenance simulation, MLP reconstruction (basis, open and closed loop)
src/kvreuse/run_fg.py   runners for F, G (dispatched from run.py)
src/kvreuse/analyze_fg.py  pre-registration (docstring, with its dated amendment) and analysis of F, G
src/kvreuse/primed.py   H: chunk caches primed by a filler (prepare_primed, fillers, partner draw)
src/kvreuse/run_h.py    runner for H (reuses run_new's QA and few-shot part runners)
src/kvreuse/analyze_h.py   pre-registration (docstring) and analysis of H
src/kvreuse/mechanism.py   I: stale_target and its control, prefix_only, split_same, repeated timing
src/kvreuse/data_i.py   I1 fresh mechanism items (alias, unit, removed), I2 prose blocks on LongBench items 150-199
src/kvreuse/run_i.py    runner for I
src/kvreuse/analyze_i.py   pre-registration (docstring) and analysis of I
src/kvreuse/order_sim.py   J: prefix-trie simulation and ordering policies (CPU, token counts)
src/kvreuse/j_orders_data.py  J: GENERATED block orders and simulated hit rates (scripts/make_j_orders.py)
src/kvreuse/data_j.py   J: items rebuilt from the datasets in every arm's order
src/kvreuse/run_j.py    runner for J (full prefill per order)
src/kvreuse/analyze_j.py   pre-registration (docstring) and analysis of J
tests/                  V0-V5 + T1-T5 validation, C/D/E exactness tests (test_new_methods, test_e_composition), F/G/H/I exactness tests (test_boundary, test_probes, test_primed, test_mechanism), reporting-fix tests, scorer tests, five end-to-end smokes
kaggle/                 build.py, run_template.py, kv-beyond-prefix/{run.py,kernel-metadata.json}
RESULTS.md              results on the 3B model: A, B1, B2 (2026-12-01), C, D, E (2026-12-02), F, G, H, I, J (2026-12-03)
```
