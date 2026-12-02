"""Runners for Experiments F and G (dispatched from ``kvreuse.run``).

Shards: ``<out>/{F,G}_shard<g>of<n>.jsonl``, one line per finished unit, resumable.
Each line has ``exp`` (F/G) and ``part``:

F   F1 dependent edits (unit = one item: alias / rule / coref), F2 size x position
    sweep (unit = one item in one condition), F3 chained edits (unit = one item, all
    depths and both chains)
G   G1 top-k maintenance (unit = one prompt and edit kind, both k), sharded;
    G2 MLP reconstruction (unit = one prompt and edit kind): NOT sharded, shard 0 does
    the calibration (kept in memory; a resumed run fits it again) and every unit.
"""

from __future__ import annotations

import random
import time

import torch

from . import arms as A
from . import boundary as B
from . import methods as M
from . import probes as G
from .core import kv_cos_distance, ref_compare
from .data_f import F3_DEPTHS, G_KINDS, load_f1, load_f2, load_f3, load_g
from .metrics import best_em, best_f1
from .prompts import Parts
from .run import Progress, _append, _done_keys, _free, _shard

G1_ARMS = ["full", "rerot"]
G2_MODES = ("frozen",)   # + one closed-loop arm per rank


# ----------------------------------------------------------------------------
# F
# ----------------------------------------------------------------------------

def run_f1(mw, args, path, tag):
    items = _shard(load_f1(mw.tokenizer, n_per_family=args.n_f1, max_par=args.f1_max_par,
                           families=args.f1_families.split(",")), args.shard, args.nshards)
    key = lambda it: f"F1/{it['meta']['family']}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [it for it in items if key(it) not in done]
    prog = Progress(f"F1 {tag}", len(items), len(items) - len(todo))
    leaks = {a: 0 for a in B.F1_ARMS if a.startswith("stale")}
    n_valid = 0
    for it in todo:
        m = it["meta"]
        t0 = time.time()
        res, info = B.run_edit_item(mw, it["pre"], it["b_old"], it["b_new"], it["post"], it["suffix"],
                                    arms=B.F1_ARMS, max_new=args.f1_max_new, dep_spans=m["dep_spans"])
        for rec in res.values():
            rec["label"] = M.leak_label(rec["pred"], m["value_new"], m["value_old"])
            if m["family"] == "coref":
                rec["label_lenient"] = M.leak_label_lenient(rec["pred"], m["value_new"], m["value_old"], "name")
                rec["name_tokens"] = M.name_tokens(rec["pred"], m["value_new"], m["value_old"])
        a, b = res["stale_sel5"].get("sel_offsets") or [], res["stale_blend5"].get("sel_offsets") or []
        valid = res["full"]["label"] == "new" and res["old"]["label"] == "old"
        n_valid += valid
        for arm in leaks:
            leaks[arm] += valid and res[arm]["label"] in ("old", "both")
        _append(path, {"key": key(it), "exp": "F", "part": "F1", **m, **info, "valid_pair": valid,
                       "sel_overlap": len(set(a) & set(b)) / max(1, len(a)),
                       "prefix_tokens": len(it["prefix"]), "chunk_tokens": [len(c) for c in it["post"]],
                       "suffix_tokens": len(it["suffix"]), "wall_s": time.time() - t0, "arms": res})
        _free(mw)
        prog.tick(extra=f"| {m['family']} ctx {m['ctx_tokens']} tok: full={res['full']['label']} "
                        f"old={res['old']['label']} stale={res['stale']['label']} sel5={res['stale_sel5']['label']} "
                        f"| valid pairs so far {n_valid}, leaks " + " ".join(f"{k} {v}" for k, v in leaks.items()))


def run_f2(mw, args, path, tag):
    items = _shard(load_f2(mw.tokenizer, n_per=args.n_f2, max_ctx=args.max_ctx), args.shard, args.nshards)
    key = lambda it: f"F2/{it['meta']['condition']}/{it['meta']['dataset']}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [it for it in items if key(it) not in done]
    prog = Progress(f"F2 {tag}", len(items), len(items) - len(todo))
    for it in todo:
        m = it["meta"]
        t0 = time.time()
        res, info = B.run_edit_item(mw, it["pre"], it["b_old"], it["b_new"], it["post"], it["suffix"],
                                    arms=B.F2_ARMS, max_new=args.max_new)
        for rec in res.values():
            rec["f1"] = best_f1(rec["pred"], m["answers"])
            rec["em"] = best_em(rec["pred"], m["answers"])
        _append(path, {"key": key(it), "exp": "F", "part": "F2", **m, **info, "prefix_tokens": len(it["prefix"]),
                       "chunk_tokens": [len(c) for c in it["post"]], "suffix_tokens": len(it["suffix"]),
                       "wall_s": time.time() - t0, "arms": res})
        _free(mw)
        s = res["stale"]
        prog.tick(extra=f"| {m['condition']}: block {info['n_block_new']} tok, stale {info['stale_tokens']} tok, "
                        f"exact before {m['exact_passage_tokens']}; F1 full {res['full']['f1']:.2f} stale {s['f1']:.2f}, "
                        f"KL {s['kl_full']:.4f} (old {res['old']['kl_full']:.4f}) same_text {int(s['same_text'])}")


def run_f3(mw, args, path, tag):
    items = _shard(load_f3(mw.tokenizer, n_per=args.n_f3, max_ctx=args.max_ctx), args.shard, args.nshards)
    key = lambda it: f"F3/{it['meta']['dataset']}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [it for it in items if key(it) not in done]
    prog = Progress(f"F3 {tag}", len(items), len(items) - len(todo))
    for it in todo:
        m, prefix, hs, chunks, suffix = it["meta"], it["prefix"], it["headers"], it["chunks"], it["suffix"]
        t0 = time.time()
        P0, n_pass = len(prefix), sum(len(c) for c in chunks)
        call0 = M.stale_call1(mw, prefix, hs[0], chunks)
        gens = {name: B.stale_chain(mw, prefix, hs, chunks, call0, blend_ratio=r) for name, r in B.F3_CHAINS.items()}
        depths = {}
        for d in range(1, max(F3_DEPTHS) + 1):
            ctxs = {name: next(g)[1] for name, g in gens.items()}
            if d not in F3_DEPTHS:
                continue
            parts = Parts(prefix=list(prefix) + list(hs[d]), chunks=chunks, suffix=suffix)
            E, Pn = parts.ctx_end, P0 + len(hs[d])
            spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
            full = A.prepare_context(mw, parts, A.Encodings(mw, parts), "full")
            fa = A.answer(mw, full.cache, E, suffix, spans, max_new=args.max_new, keep_logits=True)
            ref = fa.pop("_ref")
            res = {"full": fa}
            for name, ctx in ctxs.items():
                kd, vd = kv_cos_distance(ctx.cache, full.cache, Pn, E)
                a = A.answer(mw, ctx.cache, E, suffix, spans, max_new=args.max_new, ref=ref)
                res[name] = {**a, "n_recomputed": ctx.n_recomputed, "frac_recomputed": ctx.n_recomputed / (E - P0),
                             "flops_frac": ctx.flops_frac, "kdist": A._r(kd), "vdist": A._r(vd)}
                if ctx.selected:
                    res[name]["n_selected"] = len(ctx.selected)
            for rec in res.values():
                rec["f1"] = best_f1(rec["pred"], m["answers"])
                rec["em"] = best_em(rec["pred"], m["answers"])
            depths[str(d)] = {"arms": res, "shift_total": len(hs[d]) - len(hs[0]),
                              "rot_err": B.chain_rot_err(mw, prefix, hs, d, chunks, call0, ctxs["stale"].cache)}
            del full
        _append(path, {"key": key(it), "exp": "F", "part": "F3", **m, "prefix_tokens": P0,
                       "header_tokens": [len(h) for h in hs], "passage_tokens": n_pass,
                       "chunk_tokens": [len(c) for c in chunks], "wall_s": time.time() - t0, "depths": depths})
        del call0, gens, ctxs
        _free(mw)
        prog.tick(extra="| KL stale / blend5 at depth " + ", ".join(
            f"{d}: {depths[str(d)]['arms']['stale']['kl_full']:.4f} / {depths[str(d)]['arms']['stale_blend5']['kl_full']:.4f}"
            for d in F3_DEPTHS) + f" | rot err at 6: {depths[str(max(F3_DEPTHS))]['rot_err']:.1e}")


def run_f(mw, args, path, tag):
    if args.n_f1 > 0:
        run_f1(mw, args, path, tag)
    if args.n_f2 > 0:
        run_f2(mw, args, path, tag)
    if args.n_f3 > 0:
        run_f3(mw, args, path, tag)


# ----------------------------------------------------------------------------
# G
# ----------------------------------------------------------------------------

def _edit_ids(e):
    return list(e["pre"]) + list(e["b_old"]) + list(e["post"]), list(e["pre"]) + list(e["b_new"]) + list(e["post"])


def run_g1(mw, args, path, tag, tests):
    units = _shard([(it, kind) for it in tests for kind in G_KINDS], args.shard, args.nshards)
    key = lambda it, kind: f"G1/{kind}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [u for u in units if key(*u) not in done]
    prog = Progress(f"G1 {tag}", len(units), len(units) - len(todo), unit="prompt", every_n=2)
    for it, kind in todo:
        m, e = it["meta"], it["edits"][kind]
        t0 = time.time()
        rec = {"key": key(it, kind), "exp": "G", "part": "G1", "kind": kind, **m, "skipped": e is None}
        if e is None:
            _append(path, rec)
            prog.tick(extra=f"| {kind}: no equal-length edit found, skipped")
            continue
        old, new = _edit_ids(e)
        arms, ref = {}, None
        if kind == "header":   # the gold answer is only defined when the passages are untouched
            parts = Parts(prefix=list(it["prefix"]) + list(e["b_new"]), chunks=it["chunks"], suffix=it["suffix"])
            enc = A.Encodings(mw, parts)
            arms, ref = M.run_arms(mw, parts, G1_ARMS, lambda arm, fc: A.prepare_context(mw, parts, enc, arm),
                                   max_new=args.max_new)
        sims = {}
        for k in args.g_ks:
            sim = G.maintenance_sim(mw, old, new, k, return_cache=True)
            cache = sim.pop("_cache")
            if kind == "header":
                a = G.sparse_generate(mw, cache, it["suffix"], k, max_new=args.max_new)
                first = a.pop("first_logits")
                a.pop("tokens")
                arms[f"sparse{k}"] = {"arm": f"sparse{k}", **a, **ref_compare(first, ref["logp"]),
                                      "same_text": a["pred"] == ref["pred"]}
            sims[str(k)] = A._r(sim, 6)
            del cache
            _free(mw)
        for a in arms.values():
            a["f1"] = best_f1(a["pred"], m["answers"])
            a["em"] = best_em(a["pred"], m["answers"])
        rec.update({"n_changed": e["n_changed"], "first_changed": e["first"], "ctx_len": len(new),
                    "title_old": e.get("title_old"), "title_new": e.get("title_new"), "sims": sims, "arms": arms,
                    "wall_s": time.time() - t0})
        _append(path, rec)
        prog.tick(extra=f"| {kind}, {e['n_changed']} tokens changed at {e['first']}/{len(new)}: work saved "
                        + ", ".join(f"k={k} {sims[str(k)]['work_saved']:.3f}" for k in args.g_ks)
                        + (" | F1 dense {:.2f} rerot {:.2f} ".format(arms["full"]["f1"], arms["rerot"]["f1"])
                           + " ".join(f"k={k} {arms[f'sparse{k}']['f1']:.2f}" for k in args.g_ks) if arms else "")
                        + f" | max|dh| certified {max(max(s['verify_max_diff']) for s in sims.values()):.1e}")


def g2_calibrate(mw, args, cal, tag):
    """Per layer, differences of g between the true old and true new computation at up
    to ``g_cal_tok`` sampled tokens after the edit, over the calibration prompts and both
    edit kinds; then one basis per layer and rank."""
    t0 = time.time()
    dG = [[] for _ in range(mw.n_layers)]
    n = 0
    for it in cal:
        for kind in G_KINDS:
            e = it["edits"][kind]
            if e is None:
                continue
            old, new = _edit_ids(e)
            rng = random.Random(f"g2-cal-{it['meta']['id']}-{kind}")
            rows = sorted(rng.sample(range(e["first"], len(new)), min(args.g_cal_tok, len(new) - e["first"])))
            for li, d in enumerate(G.collect_dg(mw, old, new, rows)):
                dG[li].append(d)
            n += len(rows)
            _free(mw)
    print(f"[G2 {tag}] calibration: {n} token samples from {len(cal)} prompts in {time.time() - t0:.0f}s; "
          f"fitting {mw.n_layers} layers", flush=True)
    bases = G.fit_all(mw, [torch.cat(x) for x in dG], ranks=tuple(args.g_ranks))
    b = bases[-1]
    print(f"[G2 {tag}] bases ready in {time.time() - t0:.0f}s; last layer: " + ", ".join(
        f"rank {r}: r_eff {v.r_eff}, energy {v.energy:.3f}, cond(U[S]) {v.cond:.1f}" for r, v in b.items()), flush=True)
    return bases, n


def run_g2(mw, args, path, tag, tests, cal):
    if args.shard != 0:
        return
    units = [(it, kind) for it in tests for kind in G_KINDS]
    key = lambda it, kind: f"G2/{kind}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [u for u in units if key(*u) not in done]
    prog = Progress(f"G2 {tag}", len(units), len(units) - len(todo), unit="prompt", every_n=2)
    if not todo:
        return
    bases, n_cal = g2_calibrate(mw, args, cal, tag)
    up = range(round(2 * mw.n_layers / 3), mw.n_layers)
    for it, kind in todo:
        m, e = it["meta"], it["edits"][kind]
        t0 = time.time()
        rec = {"key": key(it, kind), "exp": "G", "part": "G2", "kind": kind, **m, "skipped": e is None}
        if e is None:
            _append(path, rec)
            prog.tick(extra=f"| {kind}: skipped")
            continue
        old, new = _edit_ids(e)
        first, nb, T = e["first"], len(e["b_new"]), len(new)
        rows = torch.arange(first, T)
        use = rows >= first + nb                      # the edited block itself goes through the real MLP
        groups = {"post": use}
        if kind == "entity":
            a, b = e["dep_span"]
            dep = torch.zeros(T - first, dtype=torch.bool)
            dep[nb + a: nb + b] = True
            groups["dep"] = dep
        ref = G.mlp_reference(mw, old, rows, bases)
        ol = G.mlp_open_loop(mw, new, rows, ref, bases, groups=groups)
        parts = Parts(prefix=list(e["pre"]) + list(e["b_new"]), chunks=[list(e["post"])], suffix=it["suffix"])
        enc = A.Encodings(mw, parts)
        state = {}

        def build(arm, full_ctx):
            if arm == "full":
                return A.prepare_context(mw, parts, enc, arm)
            if arm == "stale":
                if "old" not in state:
                    state["old"] = M.stale_call1(mw, e["pre"], e["b_old"], [e["post"]])
                return M.prepare_stale(mw, e["pre"], nb, e["b_new"], [e["post"]], state.pop("old"))
            mode = "frozen" if arm == "frozen" else int(arm[5:])
            return G.prepare_mlp_arm(mw, new, first, ref, bases, mode, use=use)

        arm_names = ["full", "stale", "frozen"] + [f"recon{r}" for r in args.g_ranks]
        arms, _ = M.run_arms(mw, parts, arm_names, build, max_new=args.max_new, dist_span=(first + nb, T))
        for a in arms.values():
            a["f1"] = best_f1(a["pred"], m["answers"])
            a["em"] = best_em(a["pred"], m["answers"])
        rec.update({"n_changed": e["n_changed"], "first_changed": first, "ctx_len": T, "n_block": nb,
                    "replaced_share": float(use.float().mean()), "n_cal_samples": n_cal,
                    "r_eff": {str(r): [bases[li][r].r_eff for li in range(mw.n_layers)] for r in args.g_ranks},
                    "energy": {str(r): A._r([bases[li][r].energy for li in range(mw.n_layers)]) for r in args.g_ranks},
                    "cond": {str(r): A._r([bases[li][r].cond for li in range(mw.n_layers)]) for r in args.g_ranks},
                    "flops": {str(r): G.model_flop_share(mw, T, bases[0][r].r_eff) for r in args.g_ranks},
                    "open_loop": A._r(_str_keys(ol), 6), "arms": arms, "wall_s": time.time() - t0})
        _append(path, rec)
        del ref, state
        _free(mw)
        agg = lambda f: sum(f(ol[li]["by"]["post"]) for li in up)
        fz = max(agg(lambda x: x["frozen"]), 1e-30)
        prog.tick(extra=f"| {kind}: upper layers, error / frozen: " + ", ".join(
            f"rank {r} sampled {agg(lambda x: x['recon'][r]) / fz:.2f} oracle {agg(lambda x: x['oracle'][r]) / fz:.2f}"
            for r in args.g_ranks) + f"; frozen / |y|^2 {fz / max(agg(lambda x: x['norm']), 1e-30):.1e} | KL "
            + " ".join(f"{a} {arms[a]['kl_full']:.4f}" for a in arm_names[1:]))


def _str_keys(x):
    if isinstance(x, dict):
        return {str(k): _str_keys(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_str_keys(v) for v in x]
    return x


def run_g(mw, args, path, tag):
    if args.n_g <= 0:
        return
    items = load_g(mw.tokenizer, n=args.n_g, n_cal=args.n_g_cal)
    tests, cal = [it for it in items if it["role"] == "test"], [it for it in items if it["role"] == "cal"]
    if args.g_ks:
        run_g1(mw, args, path, tag, tests)
    if args.g_ranks and cal:
        run_g2(mw, args, path, tag, tests, cal)
