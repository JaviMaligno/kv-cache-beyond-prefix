"""Runner for Experiment J (dispatched from ``kvreuse.run``): every arm is a FULL prefill
of the same blocks in another order; nothing is reused or approximated.

Shards ``<out>/J_shard<g>of<n>.jsonl``, resumable; ``part`` = the setting (fewshot8,
fewshot16, mhr, hotpot, longbench), one line per item with every arm. Arms whose order is
identical for an item are computed once and copied (``same_order_as``).
"""

from __future__ import annotations

import time

from . import arms as A
from .data_j import J_ARMS, J_PRIMARY, J_SETTINGS, load_j
from .metrics import best_em, best_f1, parse_trec
from .prompts import TREC_LABELS, Parts
from .run import Progress, _append, _done_keys, _free, _shard


def bucket(pos: int, n: int) -> int:
    """Third of the block list a position falls in: 0 first, 1 middle, 2 last."""
    return 0 if 3 * pos < n else 2 if 3 * pos >= 2 * n else 1


def run_order_item(mw, it, max_new: int, fewshot: bool):
    """All arms of one item. Returns {arm: record}; ``app`` is the reference of the paired
    measures (same_text, KL on the first token)."""
    labels = list(TREC_LABELS.values())
    n = len(it["blocks"])
    done, out, ref = {}, {}, None
    for arm in [a for a in J_ARMS if a in it["orders"]]:
        perm = it["orders"][arm]
        key = tuple(perm)
        if key in done:
            rec = {**out[done[key]], "same_order_as": done[key]}
        else:
            parts = Parts(prefix=it["prefix"], chunks=[it["blocks"][j] for j in perm], suffix=it["suffix"])
            ctx = A.prepare_context(mw, parts, A.Encodings(mw, parts), "full")
            spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
            ans = A.answer(mw, ctx.cache, parts.ctx_end, parts.suffix, spans, max_new=max_new, ref=ref,
                           stop_newline=fewshot, keep_logits=(arm == "app"))
            if arm == "app":
                ref = ans.pop("_ref")
            ans.pop("attn", None)
            rec = {"pred": ans["pred"], "n_gen": ans["n_gen"], "nonfinite": ans["nonfinite"],
                   "kl_app": A._r(ans["kl_full"]), "same_text": ans["same_text"], "top1_agree": ans["top1_agree"],
                   "t_ctx": ctx.t_ctx, "same_order_as": None}
            if fewshot:
                pr = parse_trec(ans["pred"], labels)
                rec.update({"label": pr["strict"], "label_lenient": pr["lenient"], "well_formed": pr["well_formed"],
                            "correct": pr["strict"] == it["meta"]["label"],
                            "correct_lenient": pr["lenient"] == it["meta"]["label"]})
            else:
                rec.update({"f1": best_f1(ans["pred"], it["meta"]["answers"]),
                            "em": best_em(ans["pred"], it["meta"]["answers"])})
            done[key] = arm
            del ctx
        rec = dict(rec)
        if it["top"] is not None:
            rec["pos_top"] = perm.index(it["top"])
        if it["support"] is not None:
            pos = [perm.index(s) for s in it["support"]]
            rec["support_pos"] = pos
            rec["moved_mid"] = any(bucket(s, n) != 1 and bucket(p, n) == 1 for s, p in zip(it["support"], pos))
        out[arm] = rec
    return out


def run_setting(mw, args, path, tag, setting, n):
    fewshot = setting.startswith("fewshot")
    items = _shard(load_j(mw.tokenizer, setting, n, max_ctx=args.max_ctx), args.shard, args.nshards)
    done = _done_keys(path)
    todo = [it for it in items if it["key"] not in done]
    prog = Progress(f"J/{setting} {tag}", len(items), len(items) - len(todo), every_n=50 if fewshot else 5)
    prim = J_PRIMARY[setting]
    score = "correct" if fewshot else "f1"
    tot, flips, seen = {"app": 0.0, prim: 0.0}, 0, 0
    for it in todo:
        t0 = time.time()
        res = run_order_item(mw, it, args.b2_max_new if fewshot else args.max_new, fewshot)
        _append(path, {"key": it["key"], "exp": "J", "part": setting, **it["meta"], "n_blocks": len(it["blocks"]),
                       "block_tokens": sum(len(b) for b in it["blocks"]), "top": it["top"], "support": it["support"],
                       "orders": it["orders"], "prefix_tokens": len(it["prefix"]), "suffix_tokens": len(it["suffix"]),
                       "wall_s": time.time() - t0, "arms": res})
        _free(mw)
        seen += 1
        for a in tot:
            tot[a] += float(res[a][score])
        flips += not res[prim]["same_text"]
        prog.tick(extra=f"| {score} so far: app {tot['app'] / seen:.3f} {prim} {tot[prim] / seen:.3f}; {prim} changes the "
                        f"answer text in {flips}/{seen}; last item {len(set(tuple(o) for o in it['orders'].values()))} "
                        f"distinct orders, {time.time() - t0:.1f}s")


def run_j(mw, args, path, tag):
    sizes = {"fewshot8": args.n_j_fewshot, "fewshot16": args.n_j_fewshot, "mhr": args.n_j_mhr,
             "hotpot": args.n_j_hotpot, "longbench": args.n_j_longbench}
    for setting in [s for s in J_SETTINGS if s in args.j_settings.split(",")]:
        if sizes[setting] > 0:
            run_setting(mw, args, path, tag, setting, sizes[setting])
