"""Runners for Experiments C, D, E (dispatched from ``kvreuse.run``).

Shards: ``<out>/{C,D,E}_shard<g>of<n>.jsonl``, one line per finished unit, resumable.
Each line has ``exp`` (C/D/E) and ``part``:

C   C1 unrelated header edit, C2 leak test, C3 instruction edit (unit = one item)
D   A  = A's LongBench items, B2 = TREC few-shot (unit = (k, seed, arm))
E   GATE = the gate test (four + one forward passes per triple; runs FIRST, shard 0
    only, and prints its table), G = HotpotQA distractor (dependency graph + F1),
    A = A's items, B2 = TREC few-shot, DYN = dynamic few-shot (unit = one assembly)
"""

from __future__ import annotations

import time

import json

from . import arms as A
from . import gate as G
from . import methods as M
from .core import encode_chunk, kv_cos_distance
from .data import load_b2, load_longbench
from .data_new import load_c1, load_c2, load_c3, load_dyn, load_gate, load_graph
from .metrics import best_em, best_f1, parse_trec
from .prompts import TREC_LABELS, Parts
from .run import Progress, _append, _done_keys, _free, _shard

C_ARMS = {"C1": ["full", "stale", "stale_blend5", "rerot", "old"],
          "C2": ["full", "stale", "stale_blend5", "old"],
          "C3": ["full", "stale", "stale_blend5", "old", "default"]}
C3_MAX_NEW = 48   # a full-sentence answer must fit, or it cannot end in punctuation
# E, second amendment of 2026-12-02. Adjacent scheme: all / mean / top1 (raw deltas; top-1 by
# CONTENT score), gap (control: positional term only), odds / odds_top2 (odds-normalised sum).
# rerot and blend15 are there for the paired rerot -> full gap and the equal-quality contrast.
# Residual-only variants (top2, c_*, cg_all, odds_same, oracle1, true-gap) do not answer.
E_ARMS = ["full", "rerot", "blend15", "shared", "add_all", "add_mean", "add_top1", "add_gap", "add_odds",
          "add_odds_top2"]
E_ARMS_B2 = ["full", "shared", "add_all", "add_mean", "add_top1", "add_odds", "add_odds_top2"]
E_ARMS_DYN = ["full", "shared", "add_odds", "add_top1"]
E_ADJ_CACHES = ("all", "mean", "top1", "gap", "odds", "odds_top2")
DYN_CONDITIONS = ("random", "nearest")

def d_arms(n_layers: int, qa: bool = True):
    ks = M.split_layers(n_layers)
    k12 = max(1, round(n_layers / 3))
    return (["full", "rerot", "shared", "blend15", "shared_blend15"] if qa
            else ["full", "shared", "shared_blend15"]) + [f"split{k}" for k in ks] + [f"split{k12}b15"]


# ----------------------------------------------------------------------------
# C
# ----------------------------------------------------------------------------

def run_c(mw, args, path, tag):
    tok = mw.tokenizer
    units = []
    if args.n_c1 > 0:
        units += [("C1", it) for it in load_c1(tok, n_per=args.n_c1, max_ctx=args.max_ctx)]
    if args.n_c2 > 0:
        units += [("C2", it) for it in load_c2(tok, n=args.n_c2, max_ctx=args.c2_max_ctx)]
    if args.n_c3 > 0:
        units += [("C3", it) for it in load_c3(tok, n=args.n_c3, max_ctx=args.c2_max_ctx)]
    units = _shard(units, args.shard, args.nshards)
    key = lambda part, it: f"{part}/{it['meta']['dataset']}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [(p, it) for p, it in units if key(p, it) not in done]
    prog = Progress(f"C {tag}", len(units), len(units) - len(todo))
    for part, it in todo:
        m = it["meta"]
        t0 = time.time()
        res, info = M.run_stale_item(mw, it["prefix"], it["h_old"], it["h_new"], it["chunks"], it["suffix"],
                                     arms=C_ARMS[part], h_default=it.get("h_default"),
                                     max_new=max(args.max_new, C3_MAX_NEW) if part == "C3" else args.max_new)
        for rec in res.values():
            if part == "C1":
                rec["f1"] = best_f1(rec["pred"], m["answers"])
                rec["em"] = best_em(rec["pred"], m["answers"])
            elif part == "C2":
                rec["label"] = M.leak_label(rec["pred"], m["value_new"], m["value_old"])
                rec["label_lenient"] = M.leak_label_lenient(rec["pred"], m["value_new"], m["value_old"],
                                                            m["family"])
                if m["family"] == "name":
                    rec["name_tokens"] = M.name_tokens(rec["pred"], m["value_new"], m["value_old"])
            else:
                rec["format"] = M.format_class(rec["pred"], m["family"])
                rec["label"] = M.follows(rec["pred"], m["family"], m["class_new"], m["class_old"])
                rec["n_words"] = len(rec["pred"].split())
                rec["f1"] = best_f1(rec["pred"], m["answers"])
        _append(path, {"key": key(part, it), "exp": "C", "part": part, **m, **info,
                       "prefix_tokens": len(it["prefix"]), "chunk_tokens": [len(c) for c in it["chunks"]],
                       "suffix_tokens": len(it["suffix"]), "wall_s": time.time() - t0, "arms": res})
        _free(mw)
        s, f = res["stale"], res["full"]
        last = (f"F1 full {f['f1']:.2f} stale {s['f1']:.2f}" if part == "C1"
                else f"full={f['label']} stale={s['label']}")
        prog.tick(extra=f"| {part} ctx {info['passage_tokens']} tok shift {info['shift']:+d}, {last}, "
                        f"KL {s['kl_full']:.4f} same_text {int(s['same_text'])}")


# ----------------------------------------------------------------------------
# Builders for D and E: build(arm, full_ctx) -> Ctx, finish() -> per-prompt extras
# ----------------------------------------------------------------------------

def d_builder(mw, parts):
    enc = A.Encodings(mw, parts)
    state = {}

    def build(arm, full_ctx):
        sp, sb = M.parse_split(arm), M.parse_shared_blend(arm)
        if sp is None and sb is None and arm != "shared":
            return A.prepare_context(mw, parts, enc, arm)
        if "store" not in state:  # one offline pass: shared K/V + hidden states at every k
            state["store"] = M.SplitStore(mw, parts, enc, M.split_layers(mw.n_layers))
        if sb is not None:
            return M.prepare_shared_blend(mw, parts, enc, sb)
        if sp is None:
            return A.prepare_context(mw, parts, enc, arm)
        return M.prepare_split(mw, parts, enc, state["store"], sp[0], blend_ratio=sp[1])

    return build, lambda: {"offline_s": dict(enc.t)}


def e_builder(mw, parts, matrix=False, tg=False):
    """``tg``: also run the true-gap scheme (residuals only: an upper bound that removes
    the positional mismatch; one more encode per pair, so only where passages are short)."""
    enc = A.Encodings(mw, parts)
    state = {}

    def build(arm, full_ctx):
        if not arm.startswith("add_"):
            return A.prepare_context(mw, parts, enc, arm)
        if "adj" not in state:
            state["adj"] = M.additive_kv(mw, parts, enc, true_cache=full_ctx.cache, gap="adj", matrix=matrix,
                                         variants=E_ADJ_CACHES)
            state["tg"] = (M.additive_kv(mw, parts, enc, true_cache=full_ctx.cache, gap="true", variants=())
                           if tg else None)
        # The online work of an add_* arm (reading, re-rotating and summing the deltas) happens
        # inside additive_kv together with the offline pair encodes and is NOT timed: its
        # context time is unknown, not zero (it was logged as 0.0 until 2026-12-03).
        return A.Ctx(state["adj"].caches.pop(arm[4:]), float("nan"), 0, 0.0, [])

    def finish():
        if "adj" not in state:
            return {"offline_s": dict(enc.t)}
        adj, tg_ = state["adj"], state["tg"]
        m = len(parts.chunks)
        n_ctx = parts.ctx_end - len(parts.prefix)
        resid = {k: v for k, v in adj.resid.items()}
        used = sum(i * len(c) for i, c in enumerate(parts.chunks))
        out = {"offline_s": dict(enc.t),
               # scores = CONTENT delta norm (pair minus gap-only control), row i | col j
               "scores": A._r(adj.scores), "scores_raw": A._r(adj.scores_raw), "scores_gap": A._r(adj.scores_gap),
               "top": adj.top,
               # mass = attention mass of i's tokens on j in the pair encode (what the odds use)
               "mass": A._r(adj.mass), "top_odds": adj.top_odds, "mass_head": A._r(adj.mass_head, 4)}
        pairs = {"n_adj": adj.n_pairs, "tokens_adj": adj.pair_tokens, "n_gap": adj.n_gap,
                 "tokens_gap": adj.gap_tokens, "t_adj": adj.t_pairs, "n_tg": 0, "tokens_tg": 0, "t_tg": 0.0,
                 "ctx_tokens": n_ctx, "matrix": matrix,
                 # (1) pairs THIS order uses (j < i); x_ctx = their token-forwards in
                 # units of one context encode. The gap-only controls double both.
                 "n_used": m * (m - 1) // 2, "tokens_used": used, "x_ctx": used / max(1, n_ctx),
                 # (2) a store that serves ANY order of these passages: both directions
                 "n_order_free": m * (m - 1), "x_ctx_order_free": float(m - 1),
                 # (3) storage of that store, in copies of the base K/V per passage: one
                 # delta per other passage (top-k: k deltas kept, but every pair is
                 # still encoded once to rank them)
                 "storage_copies_all": m - 1, "storage_copies_top1": min(1, m - 1),
                 "storage_copies_top2": min(2, m - 1),
                 # (4) ONLINE work of the add_* arms, which recompute no token: delta tensors
                 # (each the size of the passage's K/V) read, re-rotated and summed per prompt
                 "online_delta_loads_all": m * (m - 1) // 2, "online_delta_loads_top1": max(0, m - 1),
                 "online_delta_loads_top2": max(0, 2 * m - 3)}
        if tg_ is not None:
            resid.update({f"{k}_tg": v for k, v in tg_.resid.items()})
            out.update({"scores_tg": A._r(tg_.scores), "top_tg": tg_.top})
            pairs.update({"n_tg": tg_.n_pairs, "tokens_tg": tg_.pair_tokens + tg_.base_tokens, "t_tg": tg_.t_pairs})
        return {**out, "resid": A._r(resid), "pairs": pairs}

    return build, finish


# ----------------------------------------------------------------------------
# E: gate test and dynamic few-shot
# ----------------------------------------------------------------------------

def _rows(path, part):
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("part") == part:
                    out.append(r)
    except FileNotFoundError:
        pass
    return out


def run_gate(mw, args, path, tag):
    """The gate test: tiny, so it is NOT sharded: shard 0 runs every triple before
    anything else of E and prints the table (the other workers go straight on)."""
    if args.shard != 0:
        return
    triples = load_gate(mw.tokenizer, n=args.n_e_gate)
    done = _done_keys(path)
    prog = Progress(f"E/GATE {tag}", len(triples), sum(t["key"] in done for t in triples), unit="triple", every_n=4)
    sysc, up = None, G.upper_layers(mw.n_layers)
    for idx, t in enumerate(triples):
        if t["key"] in done:
            continue
        t0 = time.time()
        if sysc is None:
            sysc = encode_chunk(mw, t["prefix"])
        res = G.gate_triple(mw, sysc, t["A"], t["B"], t["D"], packed=idx < args.n_e_gate_packed)
        _append(path, {"key": t["key"], "exp": "E", "part": "GATE", "kind": t["kind"], "id": t["id"],
                       "index": idx, "bridge_slot": t["bridge_slot"], "titles": t["titles"],
                       "question": t["question"], "answer": t["answer"], "prefix_tokens": len(t["prefix"]),
                       "n_tokens": {x: len(t[x]) for x in "ABD"}, "upper_layers": up,
                       "wall_s": time.time() - t0, **A._r(res, 6)})
        _free(mw)
        v = res["fixed"]["v"]
        r = lambda k: (sum(v[k][l] for l in up) / max(sum(v["base"][l] for l in up), 1e-30)) ** 0.5
        prog.tick(extra=f"| {t['kind']} D {len(t['D'])} tok, V layers {up[0]}-{up[-1]}: ||err|| / ||F_AB - F_0|| "
                        f"sum {r('sum'):.2f} mean {r('mean'):.2f} odds {r('odds'):.2f} swap bound {r('swap'):.2f}")
    from .analyze import gate_stats, report_gate
    try:
        report_gate(gate_stats(_rows(path, "GATE")))
    except Exception as e:  # the table must never stop the run
        print(f"[E/GATE {tag}] table failed: {e!r}", flush=True)


def run_dyn(mw, args, path, tag):
    """Dynamic few-shot: every test question gets its own k demos out of a pool, so
    the same ordered PAIR of demos recurs across prompt assemblies. One unit = one
    (condition, question). The pair store and the base encodings live for the whole
    run of this worker; a resumed run starts with an empty store (the answers are the
    same, only ``n_new_pairs`` of the first units differs; the recurrence statistics
    come from the logged demo orders, not from the store)."""
    pool, prefix, tests = load_dyn(mw.tokenizer, n_pool=args.e_dyn_pool, n_test=args.n_e_dyn, k=args.e_dyn_k)
    tests = _shard(tests, args.shard, args.nshards)
    units = [(c, t) for t in tests for c in DYN_CONDITIONS]
    key = lambda c, t: f"DYN/{c}/{t['i']}"
    done = _done_keys(path)
    todo = [(c, t) for c, t in units if key(c, t) not in done]
    prog = Progress(f"E/DYN {tag}", len(units), len(units) - len(todo), unit="prompt", every_n=20)
    labels = list(TREC_LABELS.values())
    memo, store = {}, M.PairStore()
    ok = {c: {a: 0 for a in E_ARMS_DYN} for c in DYN_CONDITIONS}
    seen = {c: 0 for c in DYN_CONDITIONS}
    for cond, t in todo:
        t0 = time.time()
        ids = t[cond]
        parts = Parts(prefix=prefix, chunks=[pool[j]["tokens"] for j in ids], suffix=t["suffix"])
        E = parts.ctx_end
        spans = [(s, s + len(x)) for s, x in zip(parts.starts, parts.chunks)]
        enc = A.Encodings(mw, parts, memo=memo)
        full = A.prepare_context(mw, parts, enc, "full")
        add = M.additive_kv(mw, parts, enc, true_cache=full.cache, store=store, variants=("top1", "odds"))
        res, ref = {}, None
        for arm in E_ARMS_DYN:
            cache = (full.cache if arm == "full" else A.prepare_context(mw, parts, enc, arm).cache
                     if arm == "shared" else add.caches[arm[4:]])
            a = A.answer(mw, cache, E, t["suffix"], spans, max_new=args.b2_max_new, ref=ref, stop_newline=True,
                         keep_logits=(arm == "full"))
            if arm == "full":
                ref = a.pop("_ref")
            pr = parse_trec(a["pred"], labels)
            res[arm] = {"raw": a["pred"], "pred": pr["strict"], "pred_lenient": pr["lenient"],
                        "well_formed": pr["well_formed"], "correct": pr["strict"] == t["label"],
                        "correct_lenient": pr["lenient"] == t["label"], "n_gen": a["n_gen"],
                        "nonfinite": a["nonfinite"], "kl_full": A._r(a["kl_full"]), "top1_agree": a["top1_agree"],
                        "same_text": a["same_text"], "tf_lp_full": A._r(a["tf_lp_full"])}
            ok[cond][arm] += res[arm]["correct"]
        seen[cond] += 1
        k = len(ids)
        _append(path, {"key": key(cond, t), "exp": "E", "part": "DYN", "cond": cond, "i": t["i"],
                       "label": t["label"], "demos": ids, "k": k, "n_pool": len(pool),
                       "ctx_tokens": E - len(prefix), "chunk_tokens": [len(c) for c in parts.chunks],
                       "pair_uses": k * (k - 1) // 2, "n_new_pairs": add.n_pairs, "n_pair_hits": add.n_pair_hits,
                       "n_new_gap": add.n_gap, "n_gap_hits": add.n_gap_hits, "store_pairs": len(store),
                       "t_pairs": add.t_pairs, "resid": A._r(add.resid), "top": add.top, "top_odds": add.top_odds,
                       "wall_s": time.time() - t0, "arms": res})
        add_new, add_hits = add.n_pairs, add.n_pair_hits
        del full, add
        _free(mw)
        prog.tick(extra=f"| {cond}: acc so far " + " ".join(f"{a} {ok[cond][a] / max(1, seen[cond]):.2f}"
                                                            for a in E_ARMS_DYN)
                        + f" | store {len(store)} pairs; last assembly: {add_new} new, {add_hits} from the store")


# ----------------------------------------------------------------------------
# Generic parts: QA items (like A) and TREC few-shot units (like B2)
# ----------------------------------------------------------------------------

def _qa_part(mw, args, path, tag, exp, part, items, arms, builder):
    items = _shard(items, args.shard, args.nshards)
    key = lambda p: f"{part}/{p.meta['dataset']}/{p.meta['id']}"
    done = _done_keys(path)
    todo = [p for p in items if key(p) not in done]
    prog = Progress(f"{exp}/{part} {tag}", len(items), len(items) - len(todo))
    show = [a for a in arms if a not in ("full", "rerot", "blend15", "shared_blend15")][:3]
    for parts in todo:
        m = parts.meta
        t0 = time.time()
        build, finish = builder(mw, parts)
        res, _ = M.run_arms(mw, parts, arms, build, max_new=args.max_new)
        for rec in res.values():
            rec["f1"] = best_f1(rec["pred"], m["answers"])
            rec["em"] = best_em(rec["pred"], m["answers"])
        _append(path, {"key": key(parts), "exp": exp, "part": part, **m, "prefix_tokens": len(parts.prefix),
                       "chunk_tokens": [len(c) for c in parts.chunks], "suffix_tokens": len(parts.suffix),
                       **finish(), "wall_s": time.time() - t0, "arms": res})
        del build, finish
        _free(mw)
        prog.tick(extra=f"| last ctx {m['ctx_tokens']} tok, F1 full {res['full']['f1']:.2f} "
                        + " ".join(f"{a} {res[a]['f1']:.2f}" for a in show))


def _b2_part(mw, args, path, tag, exp, arms, builder, n_test):
    """Same protocol as ``run.run_b2`` (context cache built once per (k, seed, arm),
    newline stop, strict/lenient scoring, ``full`` always recomputed as the paired
    reference), with a custom context builder. Test items are the FIRST ``n_test`` of
    B2's 300, so item indices pair with the B2 results."""
    configs, tests = load_b2(mw.tokenizer, n_test=300, ks=args.b2_k, seeds=args.b2_seeds)
    tests = tests[:n_test]
    configs = _shard(configs, args.shard, args.nshards)
    done = _done_keys(path)
    ukey = lambda c, arm: f"B2/k{c['k']}_s{c['seed']}_{arm}"
    units = [(c, arm) for c in configs for arm in arms]
    todo_units = [(c, arm) for c, arm in units if ukey(c, arm) not in done]
    prog = Progress(f"{exp}/B2 {tag}", len(units) * len(tests), (len(units) - len(todo_units)) * len(tests),
                    unit="question", every_n=50)
    labels = list(TREC_LABELS.values())
    by_cfg = {}
    for c, arm in todo_units:
        by_cfg.setdefault((c["k"], c["seed"]), (c, []))[1].append(arm)
    for (k, seed), (c, todo) in by_cfg.items():
        parts = c["parts"]
        E, P = parts.ctx_end, len(parts.prefix)
        spans = [(s, s + len(x)) for s, x in zip(parts.starts, parts.chunks)]
        build, finish = builder(mw, parts)
        full_ctx = build("full", None)
        refs = {}
        for arm in ["full"] + [a for a in arms if a != "full"]:
            if arm not in todo and arm != "full":
                continue
            ctx = full_ctx if arm == "full" else build(arm, full_ctx)
            kd, vd = kv_cos_distance(ctx.cache, full_ctx.cache, P, E)
            recs, tq = [], 0.0
            n_strict = n_len = n_wf = n_nonfinite = 0
            for t in tests:
                a = A.answer(mw, ctx.cache, E, t["suffix"], spans, max_new=args.b2_max_new,
                             pos_offset=ctx.q_pos_offset, ref=refs.get(t["i"]), stop_newline=True,
                             keep_logits=(arm == "full"))
                if arm == "full":
                    refs[t["i"]] = a.pop("_ref")
                pr = parse_trec(a["pred"], labels)
                ok_s, ok_l = pr["strict"] == t["label"], pr["lenient"] == t["label"]
                n_strict += ok_s
                n_len += ok_l
                n_wf += pr["well_formed"]
                n_nonfinite += a["nonfinite"]
                tq += a["t_q"]
                recs.append({"i": t["i"], "label": t["label"], "raw": a["pred"], "pred": pr["strict"],
                             "pred_lenient": pr["lenient"], "well_formed": pr["well_formed"],
                             "correct": ok_s, "correct_lenient": ok_l, "n_gen": a["n_gen"],
                             "nonfinite": a["nonfinite"], "kl_full": A._r(a["kl_full"]),
                             "lp_full_top1": A._r(a["lp_full_top1"]), "top1_agree": a["top1_agree"],
                             "same_text": a["same_text"], "tf_lp_full": A._r(a["tf_lp_full"])})
                if arm in todo:
                    prog.tick(extra=f"| k={k} seed={seed} {arm}")
            if arm not in todo:  # full recomputed only as the reference on resume
                continue
            n = len(tests)
            rec = {"key": ukey(c, arm), "exp": exp, "part": "B2", "k": k, "seed": seed, "arm": arm,
                   "accuracy": n_strict / n, "accuracy_lenient": n_len / n, "well_formed_rate": n_wf / n,
                   "n_nonfinite": n_nonfinite, "n": n, "ctx_tokens": E - P, "prefix_tokens": P,
                   "frac_recomputed": ctx.n_recomputed / (E - P), "flops_frac": ctx.flops_frac,
                   "t_ctx": ctx.t_ctx, "t_q_mean": tq / n, "kdist": A._r(kd), "vdist": A._r(vd),
                   **finish(), "items": recs}
            _append(path, rec)
            print(f"[{exp}/B2 {tag}] k={k} seed={seed} {arm}: accuracy strict {rec['accuracy']:.3f} "
                  f"lenient {rec['accuracy_lenient']:.3f} well-formed {rec['well_formed_rate']:.2f} "
                  f"flops {rec['flops_frac']:.2f}", flush=True)
            if arm != "full":
                del ctx
            _free(mw)
        del full_ctx, build, finish, refs
        _free(mw)


# ----------------------------------------------------------------------------

def run_d(mw, args, path, tag):
    if args.n_d > 0:
        items = load_longbench(mw.tokenizer, n_per=args.n_d, max_ctx_tokens=args.max_ctx)
        _qa_part(mw, args, path, tag, "D", "A", items, d_arms(mw.n_layers), d_builder)
    if args.n_d_b2 > 0:
        _b2_part(mw, args, path, tag, "D", d_arms(mw.n_layers, qa=False), d_builder, args.n_d_b2)


def run_e(mw, args, path, tag):
    if args.n_e_gate > 0:
        run_gate(mw, args, path, tag)
    if args.n_e_graph > 0:
        items = load_graph(mw.tokenizer, n=args.n_e_graph)
        _qa_part(mw, args, path, tag, "E", "G", items, E_ARMS,
                 lambda mw_, parts: e_builder(mw_, parts, matrix=True, tg=True))
    if args.n_e > 0:
        items = load_longbench(mw.tokenizer, n_per=args.n_e, max_ctx_tokens=args.max_ctx)
        _qa_part(mw, args, path, tag, "E", "A", items, E_ARMS, e_builder)
    if args.n_e_b2 > 0:
        _b2_part(mw, args, path, tag, "E", E_ARMS_B2, e_builder, args.n_e_b2)
    if args.n_e_dyn > 0:
        run_dyn(mw, args, path, tag)
