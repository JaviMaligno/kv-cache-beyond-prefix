"""Pre-registered analysis of Experiments F (the boundary of stale reuse) and G (two
measurement probes). Called from ``kvreuse.analyze`` when F / G shards are present.

STATUS, stated honestly (2026-12-02). This text was written and committed BEFORE any
arm of F or G ran on any model: the exactness tests were committed first (f707867, the
code they import did not exist), then this text, then the code. It was written AFTER
the 3B result of Experiment C was known, and F exists because of it:

    Known (Qwen2.5-3B, GPU, 2026-12-02), Experiment C, stale-context reuse:
    C1 unrelated header edit: F1 0.450 stale vs 0.451 full, difference -0.001
       [-0.009, +0.006], same text 98.8 %, 0.5 % of tokens recomputed.
    C2 question asks the changed header value: 199/199 answer the NEW value, 0 leaks.
    C3 header changes the answer format: 94/94 follow the new one.

So far stale reuse costs nothing. F looks for where it breaks, and its three parts were
chosen because C did NOT break: an expectation of "no effect" on F2/F3 and of "some
leak" on F1 is the author's prior, not a result. Also known before any run:
  * A co-researcher's note (codex-ideas/IDEAS.md, "Stale-context reuse") that published
    work already tests old-value persistence after field edits and that the missing
    piece is an operating curve mixing innocuous and answer-changing edits; and its
    advice to measure the old-answer rate only where fresh-old and fresh-new both give
    their own, different answers, and to reverse the edit direction.
  * ``stale_sel`` is, by construction, close to the existing ``stale_blend``: both
    recompute the reused tokens at layers 0-1, rank them by a layer-1 deviation from
    call 1 and fully recompute the top r. The differences are exactly two (test F2):
    the score (K and V, each normalised by its mean squared norm, against V alone) and
    what the non-selected tokens keep (call 1's K/V at EVERY layer, against fresh
    layer-0/1 K/V). The two arms are expected to select largely the same tokens; if
    they do, F1 says so and they count as one repair, not two.
  * Pure stale chains cannot drift by construction: a chained stale call only rotates
    the passages' keys, so k chained edits equal ONE stale step from call 0 to the last
    header (test F4). F3's ``stale`` chain can therefore only show (a) what any single
    unrelated edit shows and (b) rounding of k composed rotations (fp16 on the GPU).
    The arm in which drift CAN accumulate is the chained repair (``stale_blend5``
    carried forward, never refreshed), and that is where F3 is read.
Everything below is fixed now. Sizes may still be cut before the GPU run to fit the
budget (said in the README if so), not after.

Everything is PAIRED by item. Labels are mechanical (``methods.leak_label``: the whole
value as whole words on normalised text): new / old / both / neither.

F1, edits the later text DEPENDS on. Three families, one item = two calls that differ
  in one block; the answer under the old block differs from the answer under the new:
  alias   a note before the passages binds a code name to an entity ("the code name
          "Project Falcon" refers to X"); two passages each state a synthetic shelf
          number for their entity (X and Y, real HotpotQA paragraphs); a memo AFTER them
          uses the code name; the question asks the shelf number of the code name.
          The edit swaps X for Y. Old and new answers are both in the passages.
  rule    a note before the passages sets a threshold ("an invoice above N dollars
          counts as large"); a passage states one invoice amount; the question asks
          large or small. The edit moves N across the amount. Both directions
          (large->small, small->large), alternating.
  coref   NO header: an EARLY PASSAGE names a person ("The team lead for this quarter
          is X"); a later passage refers back to it without the name ("The team lead
          named in the staff note above flew to C on W"); the question asks who flew.
          The edit swaps the name. The old name is NOWHERE in call 2's text: it can
          only come out of the reused K/V. Passages before the staff note are exact.
  Arms (all answer call 2): full, old (call 1's own cache and block), stale,
  stale_blend5, stale_blend15, stale_sel5.
  VALIDITY per family: an item is a valid pair iff full answers NEW and old answers OLD
  (strict label). A family with fewer than 50 % valid pairs is declared UNUSABLE on that
  model and no leak statement is made for it.
  PRIMARY, per family and pooled over usable families: among valid pairs, the LEAK rate
  of ``stale`` = answers labelled old or both, Wilson 95 % CI; next to it the rates of
  new, strictly old, and neither (a stale answer that is neither is damage, not a leak).
  Reading bands, fixed now: "no practical leak" iff the CI's upper bound is below 5 %;
  "leaks" iff the lower bound is above 5 %; anything else "inconclusive at this n".
  Power: 0 leaks in 60 valid pairs bounds the rate below 6 %, in 80 below 4.6 %.
  REPAIR: for stale_blend5, stale_blend15 and stale_sel5 the same rates, and an exact
  McNemar test of the leak indicator against ``stale`` on the valid pairs. "Cheap repair
  fixes the leak" iff stale is in the "leaks" band and the repair arm is in the "no
  practical leak" band; otherwise the numbers are reported without that sentence.
  Where the 5 % budget goes: the share of selected tokens that fall inside the
  dependent passages (memo and entity passages / invoice / travel log), against those
  passages' share of the reused tokens; overlap of stale_sel5's and stale_blend5's sets.
  Intrinsic-preference checks: rule per direction; alias split by which entity's
  passage comes first; coref has none (names are random). Secondary: coref with the
  lenient name label (any first/last name token), as in C2. KL(full || arm) on the
  first token and same-text rate for every arm, as descriptive distance.

F2, edit size x position, unrelated edits (C1's setting: LongBench hotpotqa + 2wikimqa,
  A's truncation, primary subset = answer in context and not yes/no, pooled over the
  two datasets). Six conditions: block of about 30 / 200 / 800 tokens, placed before
  all passages (front) or at the passage boundary nearest the middle (mid). front30 IS
  the C1 item (same headers). In the other five the C1 header stays fixed and the
  edited block is an extra passage slot: a request line (30) or a paragraph cut from
  another question's passages (200, 800), replaced by another one; neither contains
  the gold answer. With a mid edit the passages BEFORE the block are exact and only the
  ones after it are stale. Arms: full, stale, old. Per condition, each vs full:
  F1 difference with a paired bootstrap CI and C1's rule ("indistinguishable" iff the
  CI lies inside [-0.03, +0.03]), same-text rate, KL(full || arm) on the first token,
  tf_lp difference, and the per-layer V (and K) cosine distance of the REUSED passages
  to the true ones. ``old`` is the yardstick (two true computations). Pre-registered
  contrasts (paired, bootstrap CI, descriptive): KL and layer-mean V distance of stale,
  front800 - front30 and mid800 - mid30 (size), front - mid at each size (position).
  Reading: the boundary on this axis is the smallest block size at which the F1 CI
  leaves the margin; if none does, that is the result. Power: n is about 40 primary
  items per condition, a CI half-width of roughly 0.02-0.06 depending on how often the
  text changes; a degradation smaller than that is not detectable here.

F3, chained staleness. C1's items; headers H0..H6, each a fresh C1 header (H0, H1 are
  C1's own pair). Call 0 is the true computation with H0. Call d reuses the cache
  PRODUCED BY call d-1 (never refreshed) and recomputes only its header. Two chains:
  ``stale`` and ``stale_blend5`` (the 5 % repaired at each step stay in the cache). At
  depths 1, 3 and 6 the chain's cache answers and is compared with the true computation
  for that header: F1 difference (C1's rule), same text, KL, tf_lp, per-layer V
  distance. DRIFT statistic: paired difference depth 6 - depth 1 of KL and of the
  layer-mean V distance, bootstrap CI, for each chain; "drift accumulates" iff that CI
  for KL excludes 0 on the positive side. For the ``stale`` chain the distance of its
  keys to one-step rotation from call 0 is logged (rotation rounding). Expected, see
  STATUS: no drift for ``stale``; open for the blend chain.

G, measurement only, no cache method is built. 24 test prompts = the first 24 graph
  items of E (HotpotQA distractor, about 1.3k tokens), with C's instruction and a C1
  header before the passages; 24 more (the next ones) for G2's calibration. Two
  equal-token-count edits per prompt:
  header  the request id and date are redrawn until the token count matches;
  entity  inside the EARLIER supporting paragraph, its title is replaced everywhere by
          a same-token-count title of another question (the paragraph keeps its
          length; items where no such title is found are skipped and counted). This is
          the practical version of IDEAS.md's "change an early bridge entity so a
          former distractor can become relevant": the bridge entity changes, but
          nothing makes a distractor relevant. The gold answer is no longer defined
          there, so task F1 is only read on the header kind.

G1, top-k attention maintenance (IDEAS.md idea 1). Sparse rule: at every layer, every
  query row and head keeps its k highest pre-softmax scores among the causally visible
  keys (ties to the lowest index; all keys if fewer than k) and takes the softmax over
  those; question and generated tokens included. k = 8 and 32.
  (a) Task F1 on the header-kind prompt: dense (= full), rerot (isolated passages,
      re-rotated), fresh sparse prefill + sparse decoding at each k.
  (b) Maintenance, SIMULATED from the two fresh sparse traces (old and new prompt), as
      IDEAS.md prescribes for the first step. At layer 0 the changed tokens are dirty.
      At each layer a row is certified iff its input is clean, none of its winners (any
      head) is a dirty row, and no dirty visible key scores >= its k-th score (a tie
      counts as an entrant: conservative). Uncertified rows are dirty from the next
      layer on. Per layer: the fraction of (token, head) pairs of the unchanged suffix
      (context tokens after the first changed one; the question is always computed)
      that are certified, and the fraction of suffix rows certified; WORK SAVED = the
      mean over layers of the latter. Soundness is checked on every item: certified
      rows must have the same hidden state in both fresh runs (max difference logged).
  GATE (its author's, applied per k): F1(sparse) >= F1(rerot) + 0.5 (F1(dense) -
  F1(rerot)) on these 24 prompts, or F1(sparse) >= F1(dense) if that gap is not
  positive; AND mean work saved >= 0.30 (header kind; the entity kind is shown next to
  it). Point estimates decide, as in their text; bootstrap CIs are shown, and with
  n = 24 the F1 half-width is about 0.15-0.2, so a pass is a licence to build the
  incremental replay, not a result. NOT done here: the incremental replay itself, its
  timing, the challenger-test cost.

G2, MLP response reconstruction (IDEAS.md idea 3). g(x) = SiLU(W_gate x) * (W_up x),
  y = W_down g. Calibration (disjoint prompts, both edit kinds): differences of g
  between the true old and true new computation at sampled suffix tokens; per layer U =
  the top right singular vectors (rank 64 and 128), S = pivoted QR on U^T, B = W_down U
  (U[S])^-1. Reference = call 1 (the true OLD computation): y0 and g0[S] per token and
  layer. OPEN LOOP on the true call-2 inputs, per layer, sums of squares over suffix
  tokens and prompts: frozen ||y - y0||^2, sampled ||y - y0 - B (g[S] - g0[S])||^2, and
  the oracle least-squares fit in the column space of W_down U; ratios to frozen, also
  relative to ||y||^2 (the absolute size matters: after an unrelated edit y - y0 is
  small); entity kind also on the later supporting paragraph alone. STOP RULE (theirs):
  if the rank-128 oracle does not halve the frozen error aggregated over the upper
  third of the layers, the subspace hypothesis fails and the closed loop is only
  described. CLOSED LOOP: tokens after the edit run with live attention at every layer
  and the MLP replaced (frozen: y0; sampled: rank 64, 128), the question with the real
  MLP; arms full, stale, frozen, recon64, recon128; F1 (header kind), same text, KL and
  tf_lp against full. FLOP share saved = MLP share of a layer's multiply-adds at this
  context length x (1 - r / I) x fraction of rows replaced: arithmetic, not timing.
  Here G2 can only FAIL (stop rule; or closed-loop KL not below frozen's and stale's).
  It cannot pass: IDEAS.md's advance rule also needs the low-rank control WITHOUT a
  document reference, a match with blend15 and a measured warm TTFT, none of which is
  built. The reference is the previous call, not "the passage after its instruction
  alone" as in IDEAS.md: this is the stale-reuse setting, a smaller context change.
"""

from __future__ import annotations
