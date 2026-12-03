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
  PRIMARY: accuracy(primed_b) - accuracy(shared). SECONDARY (Holm): every other
  primed arm - shared, primed_a_blend15 - shared_blend15, primed_c - primed_b. K/V
  distance per arm.
"""

from __future__ import annotations
