"""Pre-registered analysis of Experiment J: what it costs in answer quality to let the
cache choose the order of blocks that have no order of their own. Called from
``kvreuse.analyze`` when J shards are present.

NOT OUR MECHANISM. Reordering prompt content so that it follows an already cached prefix
is published: CacheWeaver (arXiv 2606.19667: a client-side trie of served document orders
and a greedy walk), ContextPilot (arXiv 2511.03475: alignment of context blocks to cached
prefixes, with an annotation that restores the relevance order) and KaleidoKV (arXiv
2611.19253: the offline-batch optimum). What this experiment adds is a measurement: the
per-item quality cost of such orders, on few-shot prompts selected by similarity ("most
similar last") and on multi-document QA, next to the hit rate each order buys.

STATUS (2026-12-03). Written and committed BEFORE any arm of J ran on any model. The
tests of the CPU simulation were committed first. Known when this was written:
  * A CPU simulation of the hit rates (token counts only, no model; 3,000 requests per
    trace, cache entries expiring 200 requests after their last use): on TREC few-shot
    with a dense selector, k = 8 of 64, the application's order hits 12.8 % of the
    reorderable tokens, a content-hash sort 28.3 %, frozen popularity 31.1 % and the
    best cached path 43.3 %; k = 16 of 256: 4.0 / 10.8 / 11.7 / 20.2 %; MultiHopRAG,
    BM25 top 10: 5.9 / 11.1 / 16.5 / 21.4 %. With the repo's Jaccard selector the
    baseline looks far better (it repeats its lists), which is why J uses the dense one.
  * An external design review's note: on a small replay, a popularity order moved the
    most relevant demo away from the question in 154 of 160 prompts, and pinning it
    kept most of the reuse; its proposed rejection threshold is a paired loss
    convincingly above 2 points.
  * From the literature as summarised to the author (not re-derived here): published
    average accuracy changes from reordering are 0 to 3 %; none reports per-item flips
    or few-shot with the most similar demo last.
  * Nothing on quality from this repo: no arm of J has run. Experiments A-I measure
    cache APPROXIMATIONS; J has none.

DESIGN. Every arm is a FULL, EXACT prefill of a valid prompt: no K/V is reused or
approximated anywhere. Per item the SET of blocks is fixed and only its order changes:
  app     the application's order: few-shot = k nearest demos, most similar LAST (next to
          the question); retrieval = BM25 rank, best first; LongBench = dataset order
  hash    sort by the SHA-1 of the block text (stateless, the same for any request)
  pop     most popular first, popularity counted on the first 10 % of the trace, frozen
  best    the longest cached path made of the request's blocks (prefix trie of what was
          served before, entries expiring after 200 requests), the rest by popularity:
          the order the simulation's cache actually chose for THAT request
  pin     ``pop`` with the most relevant block moved next to the question (last)
  rand1, rand2   two independent random orders: the noise floor
The orders and their hit rates are computed on CPU by ``scripts/make_j_orders.py`` and
shipped inside the package (``j_orders_data.py``); each policy runs as its own cache
world over the whole trace, and the GPU items are the LAST requests of the trace (a warm
cache). Arms whose order is identical for an item are computed once and copied.
Settings:
  fewshot8, fewshot16   TREC coarse, dynamic few-shot, DENSE selector (cosine of
          Qwen3-Embedding-0.6B question embeddings), k = 8 of a pool of 64 and k = 16 of
          256; B2's prompt, decoding and strict scorer. 1,500 questions each.
  mhr     MultiHopRAG, BM25 top 10 of 7,395 passages of 150 words, its questions; LongBench
          QA prompt, EM / F1 against its answer. 850 questions.
  hotpot  HotpotQA distractor, the question's own 10 paragraphs, application order =
          BM25 rank among them. 500 questions (E's graph items). The paragraph sets of
          different questions do not overlap, so no order buys any hit there: pop and best
          fall back to their tie-break, the hash order, and are copies of ``hash``. The
          setting is there for the position analysis, with gold supporting paragraphs.
  longbench  hotpotqa + 2wikimqa at 6,000 tokens (A's items), 150 per dataset. No
          relevance order and no trace: app (dataset order), hash, rand1, rand2 only.

ANALYSIS, everything paired against ``app`` on the same item. Outcome: strict accuracy
(few-shot), F1 and EM (QA; the QA tables use ALL items, and the primary subset of A
where it is defined, next to it).
  * arm - app, in points, paired bootstrap 95 % CI (10,000 resamples).
    MARGIN, fixed now: an arm is ACCEPTABLE iff the lower bound of that CI is above -2
    points (few-shot: accuracy; QA: F1). Not acceptable is not the same as harmful: an
    interval that crosses -2 from above is reported as "not shown acceptable at this n".
  * PRIMARY contrasts, one per setting, uncorrected: best - app on fewshot8, fewshot16
    and mhr (the settings where an order buys hits); hash - app on hotpot and longbench
    (where the only thing to measure is order sensitivity). EVERYTHING ELSE IS
    SECONDARY and is shown with its CI and no correction: with five secondary arms per
    setting one interval below the margin is not evidence by itself.
  * Flip rate: share of items whose answer TEXT differs from ``app``'s (few-shot: whose
    parsed label differs), with a bootstrap CI, next to the FLOOR = the flip rate between
    rand1 and rand2, and the paired difference flip(arm vs app) - flip(rand1 vs rand2).
    Reading: the order is "free" iff the primary arm is acceptable AND its flip rate is
    not above the floor (CI of the difference includes 0 or is below it).
  * Where the most relevant block lands: outcome difference to app by position bucket of
    that block in the arm's order (first third / middle / last third of the blocks; in
    few-shot "last" is where the application puts it, in retrieval "first").
  * Multi-hop sets (hotpot: the two gold paragraphs; mhr: retrieved passages from an
    evidence article): outcome difference to app split by whether a supporting block
    that app had in an outer third sits in the middle third in the arm's order.
  * COST-BENEFIT table per setting: per arm, the hit rate of that order in the simulation
    (share of reorderable tokens served from the prefix trie, on the evaluated requests,
    and on the whole trace next to it), its gain over app, and the quality difference
    with its CI and verdict. The hit rate is a simulated token share at one cache bound
    (ttl200), not a latency.
  * Power, stated: 1,500 paired few-shot items with about 10 % discordant pairs give a CI
    half-width of about 1.6 points; 850 QA items about 2.2 points of F1; 500 about 3;
    300 LongBench items about 4. So hotpot and longbench cannot show an arm acceptable
    unless it is slightly BETTER than app; they are there for the flip rates and the
    position analysis, and that is how they will be read.
"""

from __future__ import annotations

import numpy as np

from . import analyze as AN

MARGIN_J = 0.02          # an arm is acceptable iff the CI of (arm - app) lies above -2 points
BUCKETS = ("first third", "middle", "last third")


def _bucket(pos, n):
    return 0 if 3 * pos < n else 2 if 3 * pos >= 2 * n else 1


HOTPOT_NOTE = ("hit rates of the orders shipped for the 2026-12-03 run were stored as 0 and pop/best as copies of "
               "hash; a replay of those orders gives 0.07 % (hash); see scripts/make_j_orders.py")


def hit_scope(setting, n_run):
    """The hit rates shipped with the orders are aggregates over ALL the evaluated requests
    of a setting. A run that covers only part of them (KV_N_J_*, a smoke, a crash) is
    compared here with a hit rate of another population: say so. None where no hit rate
    is simulated."""
    from .data_j import orders

    d = orders()[setting]
    if not d.get("hit"):
        return None
    n = len(d["items"])
    return {"n_shipped": n, "n_run": int(n_run), "partial": int(n_run) != n}


def _setting(items, setting, hit):
    from .data_j import J_ARMS, J_PRIMARY

    fewshot = setting.startswith("fewshot")
    score = "correct" if fewshot else "f1"
    answer = "label" if fewshot else "pred"
    idx = AN._idx(len(items))
    g = lambda a, f: np.array([float(it["arms"][a][f]) for it in items])
    diff_ans = lambda a, b: np.array([float(it["arms"][a][answer] != it["arms"][b][answer]) for it in items])
    arms = [a for a in J_ARMS if a in items[0]["arms"]]
    floor = diff_ans("rand1", "rand2")
    out = {"n": len(items), "score": "accuracy (strict)" if fewshot else "F1", "primary": J_PRIMARY[setting],
           "app": {"score": float(g("app", score).mean()), **({} if fewshot else {"em": float(g("app", "em").mean())})},
           "flip_floor": AN.boot_mean(floor, idx), "arms": {},
           "blocks": float(np.mean([it["n_blocks"] for it in items])),
           "block_tokens": float(np.mean([it["block_tokens"] for it in items]))}
    for arm in arms:
        if arm == "app":
            continue
        d = g(arm, score) - g("app", score)
        fl = diff_ans(arm, "app")
        e = {"score": float(g(arm, score).mean()), "vs_app": AN.boot_mean(d, idx),
             "flip": AN.boot_mean(fl, idx), "flip_minus_floor": AN.boot_mean(fl - floor, idx),
             "kl_app": float(g(arm, "kl_app").mean()),
             "copied": float(np.mean([it["arms"][arm]["same_order_as"] is not None for it in items])),
             "same_order_as_app": float(np.mean([it["orders"][arm] == it["orders"]["app"] for it in items]))}
        # individual answers behind the mean: scored better / worse than with app; answer differs at all
        e["corrected"], e["broken"], e["changed"] = int((d > 0).sum()), int((d < 0).sum()), int(fl.sum())
        e["acceptable"] = bool(e["vs_app"]["lo"] > -MARGIN_J)
        e["flip_above_floor"] = bool(e["flip_minus_floor"]["lo"] > 0)
        if not fewshot:
            e["em_vs_app"] = AN.boot_mean(g(arm, "em") - g("app", "em"), idx)
        if hit:
            e["hit"] = hit[arm]["eval"]
            e["hit_trace"] = hit[arm]["trace"]
            e["hit_gain"] = hit[arm]["eval"] - hit["app"]["eval"]
        if "pos_top" in items[0]["arms"][arm]:
            by = {}
            for b in range(3):
                sel = [i for i, it in enumerate(items) if _bucket(it["arms"][arm]["pos_top"], it["n_blocks"]) == b]
                by[BUCKETS[b]] = {"n": len(sel), **({"vs_app": AN.boot_mean(d[sel]), "flip": float(fl[sel].mean())} if sel else {})}
            e["by_top_position"] = by
        if "moved_mid" in items[0]["arms"][arm]:
            mv = np.array([bool(it["arms"][arm]["moved_mid"]) for it in items])
            e["by_support_moved_to_middle"] = {
                name: {"n": int(m.sum()), **({"vs_app": AN.boot_mean(d[m]), "flip": float(fl[m].mean())} if m.any() else {})}
                for name, m in (("moved", mv), ("not moved", ~mv))}
        out["arms"][arm] = e
    p = out["arms"][out["primary"]]
    out["verdict"] = {"arm": out["primary"], "acceptable": p["acceptable"], "flip_above_floor": p["flip_above_floor"],
                      "free": bool(p["acceptable"] and not p["flip_above_floor"])}
    if hit:
        out["app"]["hit"] = hit["app"]["eval"]
        out["app"]["hit_trace"] = hit["app"]["trace"]
        out["hit_scope"] = {**hit_scope(setting, len(items)), "note": HOTPOT_NOTE if setting == "hotpot" else None}
    return out


def analyze_j(rows):
    from .data_j import J_SETTINGS, orders

    doc = orders()
    out = {}
    for setting in J_SETTINGS:
        items = [r for r in rows if r["part"] == setting]
        if not items:
            continue
        out[setting] = _setting(items, setting, doc[setting]["hit"])
        if setting == "longbench":
            prim = [r for r in items if AN._primary(r)]
            if prim:
                out["longbench (A's primary subset)"] = _setting(prim, setting, None)
    return out


def report_j(res):
    j = res.get("J")
    if not j:
        return
    ci = lambda e: "n/a" if not e or e.get("n", 1) == 0 else f"{100 * e['mean']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}]"
    print("\n== J: quality cost of a cache-chosen block order. Every arm is a full, exact prefill; only the order of "
          "the blocks changes. The mechanism is published (CacheWeaver, ContextPilot, KaleidoKV); this measures it. ==")
    for name, d in j.items():
        a0 = d["app"]
        print(f"\n-- J {name}: n={d['n']}, {d['blocks']:.0f} blocks = {d['block_tokens']:.0f} tokens; {d['score']} with the "
              f"application's order {100 * a0['score']:.1f}" + (f", EM {100 * a0['em']:.1f}" if "em" in a0 else "")
              + (f"; its hit rate in the simulation {100 * a0['hit']:.1f} % of the block tokens" if "hit" in a0 else ""))
        hs = d.get("hit_scope")
        if hs and hs["partial"]:
            print(f"   WARNING: the hit rates below are the shipped aggregates over all {hs['n_shipped']} evaluated "
                  f"requests of this setting; this run has {hs['n_run']} of them, so they describe another population")
        if hs and hs.get("note"):
            print(f"   NOTE: {hs['note']}")
        print(f"   noise floor: two random orders disagree on the answer in {ci(d['flip_floor'])} % of the items")
        print(f"   {'arm':6s} {'hit %':>6s} {'gain':>6s}  {'points vs app [95% CI]':26s} {'above -2':>8s}  "
              f"{'answer changes % [95% CI]':26s} {'minus floor':24s} {'KL':>6s} {'copies':>6s}")
        for arm, e in d["arms"].items():
            tag = "  PRIMARY" if arm == d["primary"] else ""
            print(f"   {arm:6s} " + (f"{100 * e['hit']:6.1f} {100 * e['hit_gain']:+6.1f}" if "hit" in e else f"{'':6s} {'':6s}")
                  + f"  {ci(e['vs_app']):26s} {str(e['acceptable']):>8s}  {ci(e['flip']):26s} {ci(e['flip_minus_floor']):24s} "
                  f"{e['kl_app']:6.3f} {e['copied']:6.2f}{tag}")
        print("   individual answers against app (scored better / scored worse / answer differs): " + ", ".join(
            f"{arm} {e['corrected']} / {e['broken']} / {e['changed']}" for arm, e in d["arms"].items()))
        for arm, e in d["arms"].items():
            if "by_top_position" in e and arm in (d["primary"], "pop", "pin", "rand1"):
                print(f"   {arm}: by where the most relevant block lands: " + "; ".join(
                    f"{b} n={v['n']}" + (f" {ci(v['vs_app'])} pts, changes {100 * v['flip']:.0f} %" if v["n"] else "")
                    for b, v in e["by_top_position"].items()))
            if "by_support_moved_to_middle" in e and arm in (d["primary"], "pop", "rand1"):
                print(f"   {arm}: a supporting block moved into the middle third: " + "; ".join(
                    f"{b} n={v['n']}" + (f" {ci(v['vs_app'])} pts, changes {100 * v['flip']:.0f} %" if v["n"] else "")
                    for b, v in e["by_support_moved_to_middle"].items()))
        v = d["verdict"]
        print(f"   PRIMARY {v['arm']} - app: acceptable (CI above -2 points): {v['acceptable']}; answer changes above the "
              f"random-order floor: {v['flip_above_floor']}; the order is free (registered rule): {v['free']}")
        print("   reading note (added after an independent review): 'not above the floor' is an interval that includes "
              "0, not evidence that as few answers change; the floor also compares two shuffles, not app")
