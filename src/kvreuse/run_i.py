"""Runner for Experiment I (dispatched from ``kvreuse.run``).

Shards ``<out>/I_shard<g>of<n>.jsonl``, resumable; ``part`` is I1 (unit = one item, all
eight arms) or I2 (unit = one question in one of the six conditions, five arms; the
first ``--n-i2-time`` questions of each dataset also carry repeated timings).
"""

from __future__ import annotations

import time

from . import arms as A
from . import mechanism as X
from . import methods as M
from .data_i import load_i1, load_i2
from .metrics import best_em, best_f1
from .prompts import Parts
from .run import Progress, _append, _done_keys, _free, _shard

I2_TIMED = ["full", "stale", "prefix_only", "split_same"]


def run_i1(mw, args, path, tag):
    items = _shard(load_i1(mw.tokenizer, n_per_family=args.n_i1, max_par=args.i1_max_par), args.shard, args.nshards)
    key = lambda it: f"I1/{it['meta']['family']}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [it for it in items if key(it) not in done]
    prog = Progress(f"I1 {tag}", len(items), len(items) - len(todo))
    n_valid, olds = 0, {a: 0 for a in X.I1_ARMS if a.startswith("stale")}
    for it in todo:
        m = it["meta"]
        t0 = time.time()
        lens = [len(c) for c in it["post"]]
        control = X.other_spans(lens, set(range(len(lens))) - set(m["other_pool"]), m["target_tokens"], m["id"])
        res, info = X.run_mechanism_item(mw, it["pre"], it["b_old"], it["b_new"], it["post"], it["suffix"],
                                         m["target_spans"], control, max_new=args.f1_max_new)
        for rec in res.values():
            rec["label"] = M.leak_label(rec["pred"], m["value_new"], m["value_old"])
            if m["family"] == "removed":
                rec["label_lenient"] = M.leak_label_lenient(rec["pred"], m["value_new"], m["value_old"], "name")
        valid = res["full"]["label"] == "new" and res["old"]["label"] == "old"
        n_valid += valid
        for arm in olds:
            olds[arm] += valid and res[arm]["label"] in ("old", "both")
        _append(path, {"key": key(it), "exp": "I", "part": "I1", **m, **info, "valid_pair": valid,
                       "control_spans": control, "prefix_tokens": len(it["prefix"]), "chunk_tokens": lens,
                       "suffix_tokens": len(it["suffix"]), "wall_s": time.time() - t0, "arms": res})
        _free(mw)
        prog.tick(extra=f"| {m['family']} ({m['order']}): " + " ".join(
            f"{a}={res[a]['label']}" for a in ("note_only", "passages_only", "full", "old", "stale", "stale_target",
                                               "stale_target_other"))
            + f" | target {info['target_share']:.3f} of the reused tokens | valid so far {n_valid}, old answers "
            + " ".join(f"{k[6:] or 'stale'} {v}" for k, v in olds.items()))


def run_i2(mw, args, path, tag):
    items = _shard(load_i2(mw.tokenizer, n_per=args.n_i2, max_ctx=args.max_ctx, n_time=args.n_i2_time),
                   args.shard, args.nshards)
    key = lambda it: f"I2/{it['meta']['condition']}/{it['meta']['dataset']}/{it['meta']['id']}"
    done = _done_keys(path)
    todo = [it for it in items if key(it) not in done]
    prog = Progress(f"I2 {tag}", len(items), len(items) - len(todo))
    for it in todo:
        m, pre, b_old, b_new, post, suffix = it["meta"], it["pre"], it["b_old"], it["b_new"], it["post"], it["suffix"]
        t0 = time.time()
        P, nb, n_post = len(pre), len(b_new), sum(len(c) for c in post)
        old = M.stale_call1(mw, pre, b_old, post)
        parts = Parts(prefix=list(pre) + list(b_new), chunks=post, suffix=suffix)
        enc = A.Encodings(mw, parts)

        def build(arm, full_ctx=None):
            if arm == "full":
                return A.prepare_context(mw, parts, enc, arm)
            if arm == "stale":
                return M.prepare_stale(mw, pre, len(b_old), b_new, post, old)
            if arm == "prefix_only":
                return X.prepare_prefix_only(mw, pre, b_new, post, old)
            return X.prepare_split_same(mw, pre, b_new, post)

        res, ref = M.run_arms(mw, parts, I2_TIMED, build, max_new=args.max_new, dist_span=(P + nb, parts.ctx_end))
        s0 = P + len(b_old)
        spans, st = [], s0
        for c in post:
            spans.append((st, st + len(c)))
            st += len(c)
        ans = A.answer(mw, old, s0 + n_post, suffix, spans, max_new=args.max_new, ref=ref)
        res["old"] = {"arm": "old", **ans, "t_ctx": 0.0, "kdist": res["stale"]["kdist"], "vdist": res["stale"]["vdist"]}
        total = m["ctx_tokens_total"]
        share = {"full": 1.0, "split_same": 1.0, "old": 0.0, "stale": nb / total, "prefix_only": (nb + n_post) / total}
        for arm, rec in res.items():
            rec["recomp_ctx_share"] = share[arm]
            rec["f1"] = best_f1(rec["pred"], m["answers"])
            rec["em"] = best_em(rec["pred"], m["answers"])
            for k in ("frac_recomputed", "flops_frac", "n_recomputed", "t_rel", "t_online"):
                rec.pop(k, None)             # run_arms' cost fields use another denominator: not kept
        if m["timed"] and args.i2_repeats > 0:
            for arm in I2_TIMED:
                t = X.timed(lambda: build(arm), repeats=args.i2_repeats)
                res[arm]["t_ctx_runs"], res[arm]["t_ctx_median"] = t["runs"], t["median"]
                _free(mw)
        _append(path, {"key": key(it), "exp": "I", "part": "I2", **m, "n_block_old": len(b_old), "n_block_new": nb,
                       "shift": nb - len(b_old), "stale_tokens": n_post, "prefix_tokens": len(it["prefix"]),
                       "suffix_tokens": len(suffix), "wall_s": time.time() - t0, "arms": res})
        del old, build
        _free(mw)
        s = res["stale"]
        prog.tick(extra=f"| {m['condition']}: stale {n_post} tok, exact {m['exact_passage_tokens']}; F1 full "
                        f"{res['full']['f1']:.2f} stale {s['f1']:.2f} prefix_only {res['prefix_only']['f1']:.2f}; KL stale "
                        f"{s['kl_full']:.4f} old {res['old']['kl_full']:.4f} prefix_only {res['prefix_only']['kl_full']:.5f} "
                        f"split_same {res['split_same']['kl_full']:.5f}; t_ctx full {res['full']['t_ctx']:.2f}s stale "
                        f"{s['t_ctx']:.2f}s prefix_only {res['prefix_only']['t_ctx']:.2f}s"
                        + (" [timed]" if m["timed"] else ""))


def run_i(mw, args, path, tag):
    if args.n_i1 > 0:
        run_i1(mw, args, path, tag)
    if args.n_i2 > 0:
        run_i2(mw, args, path, tag)
