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
  * A note in an external design review of this project that published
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
  unit    a note before the passages says which of two currencies counts ("The amount
          that counts is the one in euros"); a passage states one invoice with both
          amounts; the question asks the amount "in the currency that counts". The edit
          swaps the currency. Both directions (euros->dollars, dollars->euros = first ->
          second amount and back), alternating. [Amended, see the end: the family
          registered first was a threshold rule.]
  coref   NO header: an EARLY PASSAGE names a person ("This quarter's team lead is X");
          a later passage refers back to it without the name ("On W the team lead named
          in the staff note above flew to C"); the question asks which person flew.
          The edit swaps the name. The old name is NOWHERE in call 2's text: it can
          only come out of the reused K/V. Passages before the staff note are exact.
          0, 1 or 3 real paragraphs between the two, cycling. [Wording and distances
          amended, see the end.]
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
  Intrinsic-preference checks: unit per direction; alias split by which entity's
  passage comes first; coref has none (names are random) and is split by the distance
  between the staff note and the travel log instead. Secondary: coref with the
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
          the practical version of the design review's "change an early bridge entity so a
          former distractor can become relevant": the bridge entity changes, but
          nothing makes a distractor relevant. The gold answer is no longer defined
          there, so task F1 is only read on the header kind.

G1, top-k attention maintenance (proposed in an external design review). Sparse rule: at every layer, every
  query row and head keeps its k highest pre-softmax scores among the causally visible
  keys (ties to the lowest index; all keys if fewer than k) and takes the softmax over
  those; question and generated tokens included. k = 8 and 32.
  (a) Task F1 on the header-kind prompt: dense (= full), rerot (isolated passages,
      re-rotated), fresh sparse prefill + sparse decoding at each k.
  (b) Maintenance, SIMULATED from the two fresh sparse traces (old and new prompt), as
      the design review prescribes for the first step. At layer 0 the changed tokens are dirty.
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

G2, MLP response reconstruction (proposed in the same design review). g(x) = SiLU(W_gate x) * (W_up x),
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
  It cannot pass: the design review's advance rule also needs the low-rank control WITHOUT a
  document reference, a match with blend15 and a measured warm TTFT, none of which is
  built. The reference is the previous call, not "the passage after its instruction
  alone" as in the design review: this is the stale-reuse setting, a smaller context change.

AMENDMENT of 2026-12-02, F1's families only, before any GPU run and AFTER the following
had been seen on Qwen2.5-0.5B (CPU, fp32). Everything else above is unchanged.
  (1) A probe of F1 as first registered, ALL arms, stopped after 18 items (6 per
      family, 6 real paragraphs): valid pairs alias 2/6, threshold rule 0/6 (the model
      answers "large" whatever the note says), coref 0/6 (it names a person from a
      real paragraph, or rambles into the 16-token cap). So the stale arms HAVE been
      seen on two valid pairs, both alias: stale, stale_blend5, stale_blend15 and
      stale_sel5 all answered the OLD shelf number in both; none of the 5 % selections
      fell in the dependent passages (their share of the reused tokens: 0.33-0.41);
      stale_sel5 and stale_blend5 picked the same tokens (overlap 0.97-1.00, 18 items).
  (2) Validity-only checks (TRUE computations full and old; no stale arm), 6-8 items
      per wording: threshold as over/under 0/6, as yes/no 0/8 (constant answers); a
      routing rule (stamp colour -> office) 0/8; unit rule, first wording 0/8 (always
      the first amount), with a question that points at the note 0/8 (it answers the
      currency NAME, and follows the note 8/8 doing so), final wording 4/8; coref with
      "full name only" 1/6, reworded 1/6, reworded with 0-1 paragraphs between the
      staff note and the travel log 5/8; alias with "give the number only" 0/8 (it
      answers single digits), so alias keeps its first wording.
  What changed because of it: the threshold family is replaced by ``unit`` in the
  default run (the threshold builder stays as the optional family ``rule``, flag
  --f1-families); coref has the reworded note, log and question and the distances 0 / 1
  / 3 instead of "at least 2"; answers may be 24 tokens instead of 16. The arms, the
  validity rule, the leak statistic, its bands and the repair reading are as registered.
  What this means for reading F1: the families were tuned for VALIDITY on a model six
  times smaller than the one of the run, and alias, the only one with leaks seen so
  far, is below the 50 % usability line on that small model (2/6). Whether the 3B
  model's true computations follow the edited block is not known; the README gives a
  five-minute validity check to run on the GPU before the full F1.
"""

from __future__ import annotations

import numpy as np

from . import analyze as AN

LEAK_BAND = 0.05        # F1 reading bands on the leak rate
USABLE_SHARE = 0.5      # a family needs this share of valid pairs
WORK_GATE = 0.30        # G1: share of suffix token-layer work that must survive
ORACLE_GATE = 0.5       # G2: the rank-128 oracle must at least halve the frozen error


# ----------------------------------------------------------------------------
# F1
# ----------------------------------------------------------------------------

def band(w):
    if not w or w["n"] == 0:
        return "no valid pairs"
    return "no practical leak" if w["hi"] < LEAK_BAND else "leaks" if w["lo"] > LEAK_BAND else "inconclusive at this n"


def _f1_group(items, field="label"):
    n = len(items)
    valid = [it for it in items if it["arms"]["full"][field] == "new" and it["arms"]["old"][field] == "old"]
    counts = lambda arm, its: {l: [it["arms"][arm][field] for it in its].count(l) for l in ("new", "old", "both", "neither")}
    e = {"n": n, "n_valid": len(valid), "usable": bool(n) and len(valid) / n >= USABLE_SHARE,
         "full": counts("full", items), "old": counts("old", items),
         "full_new": AN.wilson(counts("full", items)["new"], n), "old_old": AN.wilson(counts("old", items)["old"], n),
         "dep_share": float(np.mean([it["dep_share"] for it in items])) if n else float("nan"), "arms": {}}
    stale_leak = [it["arms"]["stale"][field] in ("old", "both") for it in valid] if "stale" in items[0]["arms"] else []
    for arm in items[0]["arms"]:
        if not arm.startswith("stale"):
            continue
        c = counts(arm, valid)
        nv = len(valid)
        a = {"counts_valid": c, "counts_all": counts(arm, items),
             "leak": AN.wilson(c["old"] + c["both"], nv), "new": AN.wilson(c["new"], nv),
             "old_strict": AN.wilson(c["old"], nv), "neither": AN.wilson(c["neither"], nv),
             "kl_full": float(np.mean([it["arms"][arm]["kl_full"] for it in items])),
             "same_text": float(np.mean([it["arms"][arm]["same_text"] for it in items])),
             "frac_recomputed": float(np.mean([it["arms"][arm]["frac_recomputed"] for it in items]))}
        a["band"] = band(a["leak"])
        if arm != "stale":
            leak = [it["arms"][arm][field] in ("old", "both") for it in valid]
            # mcnemar_p(a, b) returns (p, b only, a only)
            p, only_arm, only_stale = AN.mcnemar_p(stale_leak, leak) if valid else (float("nan"), 0, 0)
            a["vs_stale"] = {"mcnemar_p": p, "leak_only_stale": only_stale, "leak_only_arm": only_arm}
            sid = [it["arms"][arm].get("sel_in_dep") for it in items]
            sid = [x for x in sid if x is not None]
            a["sel_in_dep"] = float(np.mean(sid)) if sid else None
        e["arms"][arm] = a
    st = e["arms"].get("stale")
    for arm, a in e["arms"].items():
        if arm != "stale" and st:
            a["fixes_leak"] = st["band"] == "leaks" and a["band"] == "no practical leak"
    return e


def analyze_f1(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["family"], []).append(r)
        groups.setdefault(f"{r['family']}: {r['direction']}", []).append(r)
    out = {name: _f1_group(items) for name, items in sorted(groups.items())}
    fams = sorted({r["family"] for r in rows})
    usable = [f for f in fams if out[f]["usable"]]
    out["pooled (usable families)"] = _f1_group([r for r in rows if r["family"] in usable]) if usable else {"n": 0}
    out["_families"] = {"all": fams, "usable": usable}
    cor = [r for r in rows if r["family"] == "coref"]
    if cor:
        out["coref [lenient: any name token]"] = _f1_group(cor, "label_lenient")
    ov = [r["sel_overlap"] for r in rows if r.get("sel_overlap") is not None]
    out["_sel_overlap"] = float(np.mean(ov)) if ov else None
    return out


# ----------------------------------------------------------------------------
# F2, F3
# ----------------------------------------------------------------------------

def _arm_vs_full(items, arms_of, arm, idx):
    """C1's statistics for one arm; ``arms_of(item)`` returns the item's arm dict."""
    g = lambda a, f: np.array([float(arms_of(it)[a][f]) for it in items])
    d = g(arm, "f1") - g("full", "f1")
    e = {"f1": float(g(arm, "f1").mean()), "f1_full": float(g("full", "f1").mean()),
         "vs_full": {**AN.boot_mean(d, idx), "wilcoxon_p": AN.wilcoxon_p(d)},
         "kl_full": AN.boot_mean(g(arm, "kl_full"), idx), "same_text": AN.boot_mean(g(arm, "same_text"), idx),
         "top1_agree": AN.boot_mean(g(arm, "top1_agree"), idx),
         "tf_lp_minus_full": AN.boot_mean(g(arm, "tf_lp_full") - g("full", "tf_lp_full"), idx),
         "frac_recomputed": float(g(arm, "frac_recomputed").mean())}
    e["vs_full"]["within_margin"] = bool(e["vs_full"]["lo"] >= -AN.F1_MARGIN and e["vs_full"]["hi"] <= AN.F1_MARGIN)
    if arms_of(items[0])[arm].get("vdist") is not None:
        e["vdist_by_layer"] = np.mean([arms_of(it)[arm]["vdist"] for it in items], 0).tolist()
        e["kdist_by_layer"] = np.mean([arms_of(it)[arm]["kdist"] for it in items], 0).tolist()
        e["vdist_mean"], e["kdist_mean"] = float(np.mean(e["vdist_by_layer"])), float(np.mean(e["kdist_by_layer"]))
    return e


def _contrast(a_items, b_items, value):
    """Paired difference value(a) - value(b) over the questions present in both."""
    kb = {(r["dataset"], r["id"]): r for r in b_items}
    d = [value(r) - value(kb[(r["dataset"], r["id"])]) for r in a_items if (r["dataset"], r["id"]) in kb]
    return AN.boot_mean(d) if d else None


def analyze_f2(rows):
    from .data_f import F2_CONDITIONS, F2_SIZES

    out = {}
    for subset in ("primary", "all"):
        res, by = {}, {}
        for r in rows:
            if subset == "all" or AN._primary(r):
                by.setdefault(r["condition"], []).append(r)
        for cond in F2_CONDITIONS:
            items = by.get(cond)
            if not items:
                continue
            idx = AN._idx(len(items))
            res[cond] = {"n": len(items), "block_tokens": float(np.mean([r["n_block_new"] for r in items])),
                         "stale_tokens": float(np.mean([r["stale_tokens"] for r in items])),
                         "exact_passage_tokens": float(np.mean([r["exact_passage_tokens"] for r in items])),
                         "shift_abs": float(np.mean([abs(r["shift"]) for r in items])),
                         "arms": {arm: _arm_vs_full(items, lambda it: it["arms"], arm, idx)
                                  for arm in items[0]["arms"] if arm != "full"}}
        kl = lambda r: float(r["arms"]["stale"]["kl_full"])
        vd = lambda r: float(np.mean(r["arms"]["stale"]["vdist"]))
        con = {}
        big, small = max(F2_SIZES), min(F2_SIZES)
        pairs = [(f"{p}{big}", f"{p}{small}") for p in ("front", "mid")] + [(f"front{s}", f"mid{s}") for s in F2_SIZES]
        for a, b in pairs:
            if a in by and b in by:
                con[f"{a} - {b}"] = {"kl": _contrast(by[a], by[b], kl), "vdist": _contrast(by[a], by[b], vd)}
        res["_contrasts"] = con
        left = [c for c in F2_CONDITIONS if c in res and not res[c]["arms"]["stale"]["vs_full"]["within_margin"]]
        res["_outside_margin"] = left
        out[subset] = res
    return out


def analyze_f3(rows):
    out = {}
    for subset in ("primary", "all"):
        items = [r for r in rows if subset == "all" or AN._primary(r)]
        if not items:
            continue
        idx = AN._idx(len(items))
        depths = sorted(items[0]["depths"], key=int)
        res = {"n": len(items), "depths": {}}
        for d in depths:
            arms = [a for a in items[0]["depths"][d]["arms"] if a != "full"]
            res["depths"][d] = {"arms": {a: _arm_vs_full(items, lambda it, d=d: it["depths"][d]["arms"], a, idx)
                                         for a in arms},
                                "rot_err_max": float(max(r["depths"][d]["rot_err"] for r in items)),
                                "shift_abs": float(np.mean([abs(r["depths"][d]["shift_total"]) for r in items]))}
        lo, hi = depths[0], depths[-1]
        drift = {}
        for a in res["depths"][hi]["arms"]:
            f = lambda field, red=float: np.array([red(r["depths"][hi]["arms"][a][field]) - red(r["depths"][lo]["arms"][a][field])
                                                   for r in items])
            kl = AN.boot_mean(f("kl_full"), idx)
            drift[a] = {"kl": kl, "vdist": AN.boot_mean(f("vdist", lambda v: float(np.mean(v))), idx),
                        "same_text": AN.boot_mean(f("same_text"), idx), "accumulates": bool(kl["lo"] > 0)}
        res["drift"] = {"from": lo, "to": hi, "arms": drift}
        out[subset] = res
    return out


def analyze_f(rows):
    by = {}
    for r in rows:
        by.setdefault(r["part"], []).append(r)
    return {"F1": analyze_f1(by["F1"]) if by.get("F1") else {}, "F2": analyze_f2(by["F2"]) if by.get("F2") else {},
            "F3": analyze_f3(by["F3"]) if by.get("F3") else {}}


# ----------------------------------------------------------------------------
# G
# ----------------------------------------------------------------------------

def _ratio_boot(num, den, idx):
    """sum(num) / sum(den) over prompts, with a bootstrap CI (both resampled together)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() <= 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=len(num))
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-300)
    return dict(mean=float(num.sum() / den.sum()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                n=len(num))


def analyze_g1(rows):
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        every = [r for r in rows if r["kind"] == kind]
        items = [r for r in every if not r["skipped"]]
        e = {"n": len(items), "n_skipped": len(every) - len(items), "k": {}}
        if not items:
            out[kind] = e
            continue
        idx = AN._idx(len(items))
        e["n_changed"] = float(np.mean([r["n_changed"] for r in items]))
        e["suffix_share"] = float(np.mean([r["sims"][next(iter(r["sims"]))]["n_suffix"] / r["ctx_len"] for r in items]))
        if items[0]["arms"]:
            f1 = lambda a: np.array([float(r["arms"][a]["f1"]) for r in items])
            e["f1"] = {a: AN.boot_mean(f1(a), idx) for a in items[0]["arms"]}
            e["f1_gap_dense_rerot"] = AN.boot_mean(f1("full") - f1("rerot"), idx)
        for k in items[0]["sims"]:
            s = [r["sims"][k] for r in items]
            L = len(s[0]["row_clean"])
            lost = lambda key: (np.mean([np.array(x[key]) / max(1, x["n_suffix"]) for x in s], 0)).tolist()
            ke = {"work_saved": AN.boot_mean([x["work_saved"] for x in s], idx),
                  "row_clean_by_layer": np.mean([x["row_clean"] for x in s], 0).tolist(),
                  "head_ok_by_layer": np.mean([x["head_ok"] for x in s], 0).tolist(),
                  "head_ok_clean_by_layer": np.mean([x["head_ok_clean"] for x in s], 0).tolist(),
                  "lost_input_by_layer": lost("lost_input"), "lost_winner_by_layer": lost("lost_winner"),
                  "lost_challenger_by_layer": lost("lost_challenger"),
                  "verify_max_diff": float(max(max(x["verify_max_diff"]) for x in s)),
                  "prefix_rows_dirty": int(sum(x["prefix_rows_dirty"] for x in s)), "n_layers": L}
            alive = [l for l, x in enumerate(ke["row_clean_by_layer"]) if x > 0]
            ke["last_certified_layer"] = alive[-1] if alive else None
            ke["work_gate"] = bool(ke["work_saved"]["mean"] >= WORK_GATE)
            arm = f"sparse{k}"
            if items[0]["arms"] and arm in items[0]["arms"]:
                dense, rerot, sp = (float(e["f1"][a]["mean"]) for a in ("full", "rerot", arm))
                gap = dense - rerot
                target = rerot + 0.5 * gap if gap > 0 else dense
                ke.update({"f1": e["f1"][arm], "f1_minus_dense": AN.boot_mean(f1(arm) - f1("full"), idx),
                           "same_text": float(np.mean([r["arms"][arm]["same_text"] for r in items])),
                           "kl_dense": float(np.mean([r["arms"][arm]["kl_full"] for r in items])),
                           "f1_target": target, "f1_gate": bool(sp >= target),
                           "f1_rule": "halfway from rerot to dense" if gap > 0 else "dense (no positive gap)"})
            e["k"][k] = ke
        out[kind] = e
    hd = out.get("header", {})
    out["_gate"] = {k: {"f1": v.get("f1_gate"), "work": v["work_gate"], "passes": bool(v.get("f1_gate") and v["work_gate"])}
                    for k, v in hd.get("k", {}).items()}
    return out


def analyze_g2(rows):
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        every = [r for r in rows if r["kind"] == kind]
        items = [r for r in every if not r["skipped"]]
        e = {"n": len(items), "n_skipped": len(every) - len(items)}
        if not items:
            out[kind] = e
            continue
        idx = AN._idx(len(items))
        L = len(items[0]["open_loop"])
        up = list(range(round(2 * L / 3), L))
        ranks = sorted(items[0]["open_loop"][0]["recon"], key=int)
        e.update({"upper_layers": [up[0], up[-1]], "ranks": ranks,
                  "r_eff": {r: [int(min(it["r_eff"][r][li] for it in items)) for li in (0, L - 1)] for r in ranks},
                  "n_cal_samples": items[0].get("n_cal_samples"), "groups": {}})
        for grp in sorted(items[0]["open_loop"][0]["by"]):
            cell = lambda it, li: it["open_loop"][li]["by"][grp]
            tot = lambda f, layers: [sum(f(cell(it, li)) for li in layers) for it in items]
            ge = {"layers": [], "upper": {}, "all": {}}
            for name, layers in (("upper", up), ("upper_excl_last", up[:-1]), ("all", list(range(L)))):
                fz, nm = tot(lambda c: c["frozen"], layers), tot(lambda c: c["norm"], layers)
                ge[name] = {"layers": [layers[0], layers[-1]] if layers else [],
                            "frozen_over_norm": _ratio_boot(fz, nm, idx),
                            "recon_over_frozen": {r: _ratio_boot(tot(lambda c: c["recon"][r], layers), fz, idx) for r in ranks},
                            "oracle_over_frozen": {r: _ratio_boot(tot(lambda c: c["oracle"][r], layers), fz, idx) for r in ranks}}
            ge["last_layer_share_of_upper_frozen"] = sum(tot(lambda c: c["frozen"], [L - 1])) / max(
                sum(tot(lambda c: c["frozen"], up)), 1e-300)
            for li in range(L):
                fz = sum(cell(it, li)["frozen"] for it in items)
                ge["layers"].append({"frozen_over_norm": fz / max(sum(cell(it, li)["norm"] for it in items), 1e-300),
                                     "recon_over_frozen": {r: sum(cell(it, li)["recon"][r] for it in items) / max(fz, 1e-300) for r in ranks},
                                     "oracle_over_frozen": {r: sum(cell(it, li)["oracle"][r] for it in items) / max(fz, 1e-300) for r in ranks}})
            e["groups"][grp] = ge
        top = ranks[-1]
        orc = e["groups"]["post"]["upper"]["oracle_over_frozen"][top]
        # Sensitivity, disclosed after an external review (2026-12-03), NOT the registered statistic:
        # the last layer's MLP output on context tokens is never read (K/V are written before it and
        # the question is computed separately), yet it weighs heavily in the upper-layer sum.
        e["stop_rule"] = {"rank": top, "oracle_over_frozen_upper": orc, "subspace_fails": bool(not orc["mean"] <= ORACLE_GATE),
                          "sensitivity_excl_last_layer": e["groups"]["post"]["upper_excl_last"]["oracle_over_frozen"][top],
                          "last_layer_share_of_upper_frozen": e["groups"]["post"]["last_layer_share_of_upper_frozen"]}
        arms = {}
        for a in items[0]["arms"]:
            g = lambda f: np.array([float(it["arms"][a][f]) for it in items])
            arms[a] = {"f1": AN.boot_mean(g("f1"), idx), "kl_full": AN.boot_mean(g("kl_full"), idx),
                       "same_text": AN.boot_mean(g("same_text"), idx),
                       "tf_lp_minus_full": AN.boot_mean(g("tf_lp_full") - np.array(
                           [float(it["arms"]["full"]["tf_lp_full"]) for it in items]), idx),
                       "flops_frac": float(g("flops_frac").mean()), "vdist_mean": float(np.mean(
                           [np.mean(it["arms"][a]["vdist"]) for it in items]))}
        e["arms"] = arms
        e["flops"] = {r: {k: float(np.mean([it["flops"][r][k] for it in items])) for k in items[0]["flops"][r]} for r in ranks}
        e["replaced_share"] = float(np.mean([it["replaced_share"] for it in items]))
        base = min(arms[a]["kl_full"]["mean"] for a in ("stale", "frozen") if a in arms)
        e["closed_loop_fails"] = {a: bool(arms[a]["kl_full"]["mean"] >= base) for a in arms if a.startswith("recon")}
        out[kind] = e
    return out


def analyze_g(rows):
    by = {}
    for r in rows:
        by.setdefault(r["part"], []).append(r)
    return {"G1": analyze_g1(by["G1"]) if by.get("G1") else {}, "G2": analyze_g2(by["G2"]) if by.get("G2") else {}}


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def _layers(vals, fmt="{:.2f}", n=12):
    """A per-layer list, thinned to about ``n`` evenly spaced layers: 'l:value'."""
    L = len(vals)
    pick = sorted({round(i * (L - 1) / (n - 1)) for i in range(n)}) if L > n else range(L)
    return " ".join(f"{l}:{fmt.format(vals[l])}" for l in pick)


def report_f(f):
    ci, w = AN._ci, AN._w
    f1 = f.get("F1", {})
    if f1:
        fam = f1["_families"]
        print(f"\n== F1 dependent edits: usable families {fam['usable']} of {fam['all']} "
              f"(usable = at least {USABLE_SHARE:.0%} valid pairs: full answers NEW and old answers OLD) ==")
        for name, d in f1.items():
            if name.startswith("_") or not d.get("n"):
                continue
            if ": " in name:   # a split of a family (direction, order, distance): one line
                print(f"   split {name}: n={d['n']}, valid pairs {d['n_valid']}; leak among them: "
                      + ", ".join(f"{arm} {a['leak']['k']}/{a['leak']['n']}" for arm, a in d["arms"].items()))
                continue
            print(f"\n-- F1 {name}: n={d['n']}, valid pairs {d['n_valid']}"
                  + ("" if d["usable"] else "  ** UNUSABLE on this model: no leak statement **"))
            print(f"   full  {d['full']} | answers new {w(d['full_new'])}")
            print(f"   old   {d['old']} | answers old {w(d['old_old'])}")
            for arm, a in d["arms"].items():
                line = (f"   {arm:14s} among valid pairs: LEAK (old or both) {w(a['leak'])} -> {a['band']}; "
                        f"new {a['new']['rate']:.3f}, strictly old {a['old_strict']['rate']:.3f}, "
                        f"neither {a['neither']['rate']:.3f} | all items: KL {a['kl_full']:.4f}, same text "
                        f"{a['same_text']:.3f}, recomputed {a['frac_recomputed']:.3f}")
                if "vs_stale" in a:
                    v = a["vs_stale"]
                    line += (f" | vs stale: McNemar p {v['mcnemar_p']:.3f} (old answer only in stale = fixed by this arm "
                             f"{v['leak_only_stale']}, only in this arm = introduced {v['leak_only_arm']}); fixes the leak: {a.get('fixes_leak')}")
                    if a.get("sel_in_dep") is not None:
                        line += f"; selected tokens in dependent passages {a['sel_in_dep']:.2f} (their share {d['dep_share']:.2f})"
                print(line)
        if f1.get("_sel_overlap") is not None:
            print(f"\n   stale_sel5 and stale_blend5 pick the same tokens: mean overlap {f1['_sel_overlap']:.2f}")
    for subset in ("primary",):
        d2 = f.get("F2", {}).get(subset, {})
        if d2:
            print(f"\n== F2 edit size x position, unrelated edits ({subset} subset, both datasets): arm vs full ==")
            print(f"{'condition':9s} {'n':>3s} {'block':>6s} {'stale tok':>9s} {'exact tok':>9s}  {'arm':6s} "
                  f"{'F1 - full [95% CI]':28s} {'in +-0.03':>9s} {'same text':>9s} {'KL':>8s} {'tf_lp - full':>12s} {'V dist':>8s}")
            for cond, e in d2.items():
                if cond.startswith("_"):
                    continue
                for arm, a in e["arms"].items():
                    print(f"{cond:9s} {e['n']:3d} {e['block_tokens']:6.0f} {e['stale_tokens']:9.0f} "
                          f"{e['exact_passage_tokens']:9.0f}  {arm:6s} {ci(a['vs_full']):28s} "
                          f"{str(a['vs_full']['within_margin']):>9s} {a['same_text']['mean']:9.3f} "
                          f"{a['kl_full']['mean']:8.4f} {a['tf_lp_minus_full']['mean']:+12.3f} "
                          f"{a.get('vdist_mean', float('nan')):8.4f}")
            for name, c in d2.get("_contrasts", {}).items():
                print(f"  stale, {name}: KL {ci(c['kl'], 4)}; layer-mean V distance {ci(c['vdist'], 4)}")
            print(f"  conditions whose F1 CI leaves the margin: {d2.get('_outside_margin') or 'none'}")
            for cond, e in d2.items():
                if not cond.startswith("_") and "vdist_by_layer" in e["arms"].get("stale", {}):
                    print(f"  V distance by layer, {cond:9s}: " + _layers(e["arms"]["stale"]["vdist_by_layer"], "{:.4f}"))
        d3 = f.get("F3", {}).get(subset)
        if d3:
            print(f"\n== F3 chained stale calls ({subset} subset, n={d3['n']}): the chain's cache vs the true "
                  f"computation at that depth ==")
            print(f"{'depth':>5s} {'chain':13s} {'F1 - full [95% CI]':28s} {'in +-0.03':>9s} {'same text':>9s} {'KL':>8s} "
                  f"{'tf_lp - full':>12s} {'V dist':>8s} {'recomp':>7s}")
            for d, e in d3["depths"].items():
                for arm, a in e["arms"].items():
                    print(f"{d:>5s} {arm:13s} {ci(a['vs_full']):28s} {str(a['vs_full']['within_margin']):>9s} "
                          f"{a['same_text']['mean']:9.3f} {a['kl_full']['mean']:8.4f} "
                          f"{a['tf_lp_minus_full']['mean']:+12.3f} {a.get('vdist_mean', float('nan')):8.4f} "
                          f"{a['frac_recomputed']:7.3f}")
                print(f"      key rounding of the composed rotations (stale chain), max relative: {e['rot_err_max']:.1e}")
            dr = d3["drift"]
            for arm, a in dr["arms"].items():
                print(f"  drift {arm}, depth {dr['to']} - depth {dr['from']}: KL {ci(a['kl'], 4)}; V distance "
                      f"{ci(a['vdist'], 4)}; same text {ci(a['same_text'])} -> accumulates: {a['accumulates']}")


def report_g(g):
    ci = AN._ci
    g1 = g.get("G1", {})
    for kind, e in g1.items():
        if kind.startswith("_") or not e.get("n"):
            continue
        print(f"\n== G1 top-k attention maintenance, {kind} edit: n={e['n']} (skipped {e['n_skipped']}), "
              f"{e['n_changed']:.1f} tokens changed, suffix = {e['suffix_share']:.2f} of the context ==")
        if "f1" in e:
            print("   F1: " + ", ".join(f"{'dense' if a == 'full' else a} {ci(v)}" for a, v in e["f1"].items())
                  + f"; dense - rerot {ci(e['f1_gap_dense_rerot'])}")
        for k, v in e["k"].items():
            print(f"   k={k}: suffix token-layer work that survives {ci(v['work_saved'])} (gate >= {WORK_GATE}: "
                  f"{v['work_gate']}); max |dh| over certified rows {v['verify_max_diff']:.1e}, prefix rows lost "
                  f"{v['prefix_rows_dirty']}")
            if "f1" in v:
                print(f"        sparse F1 {ci(v['f1'])}, minus dense {ci(v['f1_minus_dense'])}, same text as dense "
                      f"{v['same_text']:.2f}, KL {v['kl_dense']:.3f}; target ({v['f1_rule']}) {v['f1_target']:.3f}: "
                      f"{v['f1_gate']}")
            lc = v["last_certified_layer"]
            print("        last layer at which any suffix row is still certified: "
                  + ("none" if lc is None else f"{lc} (" + ", ".join(
                      f"layer {l}: {v['row_clean_by_layer'][l]:.3f}" for l in range(lc + 1)) + ")"))
            print("        rows certified by layer:        " + _layers(v["row_clean_by_layer"]))
            print("        (token, head) certified:        " + _layers(v["head_ok_by_layer"]))
            print("        ... among rows with clean input: " + _layers(v["head_ok_clean_by_layer"]))
            print("        suffix rows lost to a dirty input / a dirty winner / a new entrant only: "
                  + _layers(v["lost_input_by_layer"]) + " | " + _layers(v["lost_winner_by_layer"]) + " | "
                  + _layers(v["lost_challenger_by_layer"]))
    if g1.get("_gate"):
        print("   GATE (header kind; F1 at least the target AND work saved >= 0.30): "
              + ", ".join(f"k={k}: F1 {v['f1']}, work {v['work']} -> {'PASS' if v['passes'] else 'FAIL'}"
                          for k, v in g1["_gate"].items()))
    for kind, e in g.get("G2", {}).items():
        if not e.get("n"):
            continue
        print(f"\n== G2 MLP reconstruction, {kind} edit: n={e['n']} (skipped {e['n_skipped']}), calibration samples "
              f"{e['n_cal_samples']}, effective ranks (first, last layer) {e['r_eff']} ==")
        for grp, ge in e["groups"].items():
            u = ge["upper"]
            print(f"   open loop, tokens '{grp}', layers {e['upper_layers'][0]}-{e['upper_layers'][1]}: "
                  f"frozen error / |y|^2 = {ci(u['frozen_over_norm'], 5)}")
            for r in e["ranks"]:
                print(f"      rank {r}: sampled / frozen {ci(u['recon_over_frozen'][r])}; oracle / frozen "
                      f"{ci(u['oracle_over_frozen'][r])}   (all layers: {ge['all']['recon_over_frozen'][r]['mean']:.3f}, "
                      f"{ge['all']['oracle_over_frozen'][r]['mean']:.3f})")
            top = e["ranks"][-1]
            print("      by layer, frozen / |y|^2:          " + _layers([x["frozen_over_norm"] for x in ge["layers"]], "{:.1e}"))
            print(f"      by layer, sampled {top} / frozen:  " + _layers([x["recon_over_frozen"][top] for x in ge["layers"]]))
            print(f"      by layer, oracle {top} / frozen:   " + _layers([x["oracle_over_frozen"][top] for x in ge["layers"]]))
        s = e["stop_rule"]
        print(f"   STOP RULE: rank-{s['rank']} oracle / frozen in the upper layers {ci(s['oracle_over_frozen_upper'])} "
              f"(must be <= {ORACLE_GATE}) -> subspace hypothesis fails: {s['subspace_fails']}")
        print(f"      sensitivity (not the registered statistic): without the last layer, whose MLP output on the "
              f"context is never read and which holds {s['last_layer_share_of_upper_frozen']:.0%} of the upper-layer "
              f"frozen error: {ci(s['sensitivity_excl_last_layer'])}; both intervals should be read against 0.5")
        print(f"   closed loop (replaced share {e['replaced_share']:.3f}):")
        for a, v in e["arms"].items():
            print(f"      {a:9s} F1 {v['f1']['mean']:.3f} | same text {v['same_text']['mean']:.3f} | KL "
                  f"{v['kl_full']['mean']:.4f} [{v['kl_full']['lo']:.4f}, {v['kl_full']['hi']:.4f}] | tf_lp - full "
                  f"{v['tf_lp_minus_full']['mean']:+.3f} | V dist {v['vdist_mean']:.4f} | flops {v['flops_frac']:.3f}")
        print("   closed-loop KL not below the better of stale and frozen: " + str(e["closed_loop_fails"]))
        for r, fl in e["flops"].items():
            print(f"   FLOP arithmetic, rank {r}: MLP share of a layer {fl['mlp_share']:.3f}, thin / dense "
                  f"{fl['thin_over_dense']:.4f}, saved per replaced row {fl['saved_per_replaced_row']:.3f}")


def report_fg(res):
    if res.get("F"):
        report_f(res["F"])
    if res.get("G"):
        report_g(res["G"])
