"""Pre-registered analysis of Experiment I: two controls asked for by the external review
of 2026-12-03, so that the boundary of stale reuse rests on a mechanism and not on one
construction. Called from ``kvreuse.analyze`` when I shards are present.

STATUS (2026-12-03). Written and committed BEFORE any arm of I ran on any model (the
exactness tests were committed first; ``kvreuse.mechanism`` and ``kvreuse.data_i`` did
not exist). Written AFTER, and because of, the following, all on Qwen2.5-3B, fp16:

    F1 (valid pairs only): stale gives the OLD answer on 90/91 alias and 90/98 unit
    pairs; stale_blend15 removes it in 23 pairs and introduces it in 1 (158/189 left),
    almost all in the unit family and in one direction (euros -> dollars 40 -> 24 of
    48; dollars -> euros 50 -> 46 of 50); the blend selection does not concentrate on
    the dependent passages (their share of the selected tokens = their share of the
    context). coref, the only family where the old value leaves the text: 0/43, but
    only 43 % of it was valid and its new value can be read off the note directly.
    F2: stale after a 30-token template edit is identical to full (45/45 at front and
    mid); after 200 / 800 tokens of replaced prose F1 - full is -0.063 [-0.152, +0.022]
    / -0.082 [-0.167, -0.016] at the front and +0.039 [-0.011, +0.111] / +0.003
    [0, +0.010] in the middle; the true OLD prompt differs from the true new one about
    as often as stale does. Size, text type and amount reused were confounded there.
    A: exact prefix reuse through a two-call path reproduced full's text on 331/337
    items (KL 0.0001): the only yardstick so far for the numerical floor.
The reviewer's reading, which I1 tests: in F1 both candidate numbers stay in the
passages, so what persists is the old SELECTION between them; where it is stored is
not known. Expectations are the reviewer's and the author's, not results.

I1, mechanism of the stale answer. 100 FRESH items per family (HotpotQA-distractor
  questions taken from the opposite end of F1's shuffled order: no question is shared
  with F1 or with its 3B pilot), 10 real paragraphs. Families:
  alias    F1's construction (a note binds a code name to X or Y; each of the two
           paragraphs ends with a shelf-number sentence; a memo uses the code name).
           Counterbalanced: the OLD entity's paragraph comes first in half the items.
  unit     F1's construction (a note says which currency counts; one invoice sentence
           with both amounts). Counterbalanced 2 x 2: which currency the sentence states
           first, and which one the old note chose.
  removed  NEW, replaces F1's coref: a note before the passages names the duty officer
           ("the duty officer for these passages is X"); one inserted passage refers to
           the role without the name ("The duty officer signed the log on W and left
           for C"); the question asks who the duty officer who signed the log is. ONE
           hop from the question to the note; the old name is nowhere in call 2's text.
           The log passage is early in half the items and last in the other half.
           Known weakness, said now: like coref, the new name can be read off the fresh
           note without the passage. The family measures whether a removed value can
           come out of stale K/V at all, not a dependency of the answer on them.
  Arms, all answering the same question:
  note_only           true computation of [prefix][new note][question], no passages
  passages_only       true computation of [prefix][passages][question], no note
  full, old           the two true computations (new note; call 1's cache, old note)
  stale               passages reused from call 1
  stale_blend15       + CacheBlend-lite, 15 % of the reused tokens
  stale_target        + full recompute of exactly the TARGET spans: the sentences that
                      hold the candidate facts (alias: the two shelf-number sentences;
                      unit: the invoice sentence; removed: the log sentence). Their token
                      share is reported; it is of the order of 1-3 %.
  stale_target_other  + full recompute of the SAME NUMBER of tokens, contiguous runs
                      drawn at random inside real paragraphs that hold no fact (and are
                      not the memo): the control for "any small repair".
  VALIDITY as in F1: full answers NEW and old answers OLD (strict label). Usable family:
  at least 50 % valid pairs. Sanity of the construction, reported per family on ALL
  items: note_only must NOT produce either number in alias / unit (it has no passages)
  and passages_only must not follow the note it does not have: its split between the
  two candidates by position (first / second fact) is the model's prior, and with the
  counterbalancing it should be near 50 % old.
  PRIMARY, per usable family and pooled: old-answer rate (old or both) among valid
  pairs for stale, stale_blend15, stale_target, stale_target_other (Wilson 95 %), F1's
  bands (upper bound < 5 %: no practical leak; lower bound > 5 %: leaks).
  PAIRED CONTRASTS (exact McNemar on the old-answer indicator, valid pairs; the first
  is primary, the others Holm-corrected among themselves): stale_target vs
  stale_target_other; stale_target vs stale; stale_target_other vs stale; stale_blend15
  vs stale; stale_target vs stale_blend15. Both discordant cells are printed with what
  they mean (removed by the first arm / introduced by it).
  READING, fixed now: "the old choice lives in the K/V of the fact spans" iff stale is
  in the "leaks" band, stale_target is in the "no practical leak" band and the primary
  contrast has p < 0.05 with stale_target_other still leaking. If stale_target leaves
  more than half of stale's old answers, the old choice is NOT (only) there: for alias
  the memo and the question's own reading of stale passages remain, and that is how it
  will be written. If stale_target_other also removes them, the effect is unspecific.
  Split by counterbalancing cell (descriptive). Replication check, descriptive: stale's
  rate against F1's 90/91 and 90/98 (other questions, same construction).

I2, size x position with the text type held constant. 100 FRESH questions: items 150-199
  of LongBench hotpotqa and of 2wikimqa (C, D, F and H used items below 150; A used all
  200), A's truncation, C's instruction and a FIXED C1 header. The edited block is
  always an extra passage of prose cut from other questions' passages ("Additional
  passage:" + text, exactly 30 / 200 / 800 tokens), replaced by another one of the same
  size; neither contains the gold answer. Placed before all passages (front) or at the
  passage boundary nearest the middle (mid). Arms:
  full          true computation of the new prompt, one call
  old           call 1's cache (yardstick: how far the two true prompts are apart)
  stale         everything after the block reused from call 1
  prefix_only   today's behaviour: the exact common prefix of call 1 is reused and
                everything from the edit on is recomputed. Exact; cost = that share.
  split_same    the SAME new prompt prefilled in two calls split at the edit point,
                nothing reused: the numerical floor of a two-call path.
  Per condition (primary subset pooled over the two datasets; all items next to it),
  each arm against full on the same item: F1 difference with a paired bootstrap CI and
  C1's rule (inside [-0.03, +0.03]); same-text rate; KL(full || arm) on the first token;
  the share of context tokens recomputed. Wall time of the context build (median of 3
  warm repeats, on the first ``n_time`` questions of each dataset only; one run on the
  others) and its ratio to full's: a research implementation in Python on a T4, NOT a
  serving number; it is there because token share alone hides cache assembly.
  READING, fixed now. Floor: split_same and prefix_only are expected inside the margin
  with same-text near 1; if they are not, no difference of that size can be attributed
  to staleness, and stale is then read against THEM (paired F1 difference stale -
  prefix_only, same CI rule). Boundary on the size axis, with text type constant: the
  smallest size at which stale's CI leaves the margin (against full and against
  prefix_only), separately for front and mid; if none does, that is the result. With
  about 80 primary items per cell the CI half-width is roughly 0.02-0.05.
  Contrasts (paired, descriptive): KL of stale, 800 - 30 at each position and front -
  mid at each size.
"""

from __future__ import annotations
