"""Experiment runner (A, B1, B2 here; C, D, E in ``run_new``; F, G in ``run_fg``; H in ``run_h``; I in ``run_i``; J in ``run_j``), resumable, sharded
across workers.

    python -m kvreuse.run --exp A,B1,B2 --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \
        --dtype float32 --n-a 3 --n-b1 3 --n-b2 3 --max-ctx 1500 --out results/smoke

Each worker writes ``<out>/<exp>_shard<g>of<n>.jsonl``, one line per finished unit
(A: one LongBench item with all arms; B1: one HotpotQA item with all conditions x
arms; B2: one (k, seed, arm) block with all test items). On restart, finished units
are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import arms as A
from .core import kv_cos_distance, load_model
from .data import B1_CONDITIONS, b1_parts, load_b1, load_b2, load_longbench
from .metrics import best_em, best_f1, parse_trec
from .prompts import TREC_LABELS


class Progress:
    """One flushed line per block: done/total, speed, elapsed, ETA."""

    def __init__(self, tag, total, done=0, unit="item", every_s=60.0, every_n=5):
        self.tag, self.total, self.done0, self.unit = tag, total, done, unit
        self.done, self.t0, self.last = done, time.time(), 0.0
        self.every_s, self.every_n = every_s, every_n
        print(f"[{self.tag}] start: {done}/{total} {unit}s already done", flush=True)

    def tick(self, n=1, extra=""):
        self.done += n
        now = time.time()
        new = self.done - self.done0
        if new % self.every_n == 0 or now - self.last > self.every_s or self.done == self.total:
            self.last = now
            el = now - self.t0
            rate = el / max(new, 1)
            eta = rate * (self.total - self.done)
            print(f"[{self.tag}] {self.done}/{self.total} {self.unit}s | {rate:.1f} s/{self.unit} | "
                  f"elapsed {el / 60:.1f} min | ETA {eta / 60:.1f} min {extra}", flush=True)


def _done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    keys.add(json.loads(line)["key"])
                except Exception:
                    pass  # partial last line from a killed run
    return keys


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _shard(seq, g, n):
    return [x for i, x in enumerate(seq) if i % n == g]


def _free(mw):
    if mw.device.type == "cuda":
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------

def run_a(mw, args, path, tag):
    items = load_longbench(mw.tokenizer, n_per=args.n_a, max_ctx_tokens=args.max_ctx)
    items = _shard(items, args.shard, args.nshards)
    done = _done_keys(path)
    todo = [p for p in items if f"{p.meta['dataset']}/{p.meta['id']}" not in done]
    prog = Progress(f"A {tag}", len(items), len(items) - len(todo))
    for parts in todo:
        m = parts.meta
        t0 = time.time()
        res = A.run_prompt(mw, parts, A.ARMS_A, reuse_from=0, max_new=args.max_new)
        offline = res.pop("_offline")
        for rec in res.values():
            rec["f1"] = best_f1(rec["pred"], m["answers"])
            rec["em"] = best_em(rec["pred"], m["answers"])
        rec = {"key": f"{m['dataset']}/{m['id']}", "exp": "A", **m, "prefix_tokens": len(parts.prefix),
               "chunk_tokens": [len(c) for c in parts.chunks], "suffix_tokens": len(parts.suffix),
               "offline_s": offline, "wall_s": time.time() - t0, "arms": res}
        _append(path, rec)
        _free(mw)
        prog.tick(extra=f"| last ctx {m['ctx_tokens']} tok, full F1 {res['full']['f1']:.2f} rerot F1 {res['rerot']['f1']:.2f}")


def run_b1(mw, args, path, tag):
    items = load_b1(mw.tokenizer, n=args.n_b1)
    items = _shard(items, args.shard, args.nshards)
    done = _done_keys(path)
    todo = [it for it in items if it["id"] not in done]
    prog = Progress(f"B1 {tag}", len(items), len(items) - len(todo))
    for it in todo:
        t0 = time.time()
        memo = {}  # the answer doc is encoded once and reused in every condition
        conds = {}
        for cond in B1_CONDITIONS:
            parts, ai = b1_parts(it, cond)
            enc = A.Encodings(mw, parts, reuse_from=ai, reuse_to=ai + 1, memo=memo)
            res = A.run_prompt(mw, parts, A.ARMS_B1, max_new=args.max_new, enc=enc)
            res.pop("_offline")
            for rec in res.values():
                rec["f1"] = best_f1(rec["pred"], it["answers"])
                rec["em"] = best_em(rec["pred"], it["answers"])
            conds[cond] = {"answer_doc_start": parts.starts[ai], "answer_doc_index": ai,
                           "ctx_tokens": parts.ctx_end - len(parts.prefix), "arms": res}
        rec = {"key": it["id"], "exp": "B1", "id": it["id"], "question": it["question"], "answers": it["answers"],
               "answer_title": it["answer_title"], "bridge_title": it["bridge_title"],
               "related_title": it["related_title"], "n_rejected_distractors": it["n_rejected"],
               "answer_doc_tokens": len(it["answer_doc"]), "wall_s": time.time() - t0, "conditions": conds}
        _append(path, rec)
        _free(mw)
        prog.tick(extra=f"| bridge: full F1 {conds['bridge']['arms']['full']['f1']:.2f} "
                        f"rerot F1 {conds['bridge']['arms']['rerot']['f1']:.2f}")


def run_b2(mw, args, path, tag):
    """One unit = (k, seed, arm) over all test questions. Decoding stops at the first
    newline and at ``--b2-max-new`` tokens, identically for every arm. ``full``'s
    answers are always recomputed for the config (even on resume) because every other
    arm is compared to them item by item."""
    configs, tests = load_b2(mw.tokenizer, n_test=args.n_b2, ks=args.b2_k, seeds=args.b2_seeds)
    configs = _shard(configs, args.shard, args.nshards)
    done = _done_keys(path)
    units = [(c, arm) for c in configs for arm in A.ARMS_B2]
    todo_units = [(c, arm) for c, arm in units if f"k{c['k']}_s{c['seed']}_{arm}" not in done]
    prog = Progress(f"B2 {tag}", len(units) * len(tests), (len(units) - len(todo_units)) * len(tests),
                    unit="question", every_n=50)
    labels = list(TREC_LABELS.values())
    by_cfg = {}
    for c, arm in todo_units:
        by_cfg.setdefault((c["k"], c["seed"]), (c, []))[1].append(arm)
    for (k, seed), (c, arms) in by_cfg.items():
        parts = c["parts"]
        E, P = parts.ctx_end, len(parts.prefix)
        spans = [(s, s + len(x)) for s, x in zip(parts.starts, parts.chunks)]
        enc = A.Encodings(mw, parts)
        full_ctx = A.prepare_context(mw, parts, enc, "full")
        refs = {}
        for arm in ["full"] + [a for a in A.ARMS_B2 if a != "full"]:
            if arm not in arms and not (arm == "full" and len(arms) > 0):
                continue
            ctx = full_ctx if arm == "full" else A.prepare_context(mw, parts, enc, arm)
            kd, vd = kv_cos_distance(ctx.cache, full_ctx.cache, P, E)
            recs, attn_sum, n_attn, tq = [], {}, 0, 0.0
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
                for L, d in a["attn"].items():  # running mean of the attention probe
                    s = attn_sum.setdefault(L, {kk: [0.0] * len(v) if isinstance(v, list) else 0.0 for kk, v in d.items()})
                    for kk, v in d.items():
                        if isinstance(v, list):
                            s[kk] = [x + y for x, y in zip(s[kk], v)]
                        else:
                            s[kk] += v
                n_attn += 1
                if arm in arms:
                    prog.tick(extra=f"| k={k} seed={seed} {arm}")
            if arm not in arms:  # full recomputed only as the reference on resume
                continue
            attn_mean = {L: {kk: ([x / n_attn for x in v] if isinstance(v, list) else v / n_attn)
                             for kk, v in d.items()} for L, d in attn_sum.items()}
            n = len(tests)
            rec = {"key": f"k{k}_s{seed}_{arm}", "exp": "B2", "k": k, "seed": seed, "arm": arm,
                   "accuracy": n_strict / n, "accuracy_lenient": n_len / n, "well_formed_rate": n_wf / n,
                   "n_nonfinite": n_nonfinite, "n": n, "ctx_tokens": E - P, "prefix_tokens": P,
                   "q_pos_offset": ctx.q_pos_offset,
                   "frac_recomputed": ctx.n_recomputed / (E - P), "flops_frac": ctx.flops_frac,
                   "t_ctx": ctx.t_ctx, "t_q_mean": tq / n, "kdist": A._r(kd), "vdist": A._r(vd),
                   "attn_mean": A._r(attn_mean), "offline_s": dict(enc.t), "items": recs}
            _append(path, rec)
            print(f"[B2 {tag}] k={k} seed={seed} {arm}: accuracy strict {rec['accuracy']:.3f} "
                  f"lenient {rec['accuracy_lenient']:.3f} well-formed {rec['well_formed_rate']:.2f}", flush=True)
            if arm != "full":
                del ctx
            _free(mw)
        del full_ctx, enc, refs
        _free(mw)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="A,B1,B2")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--n-a", type=int, default=200, help="items per LongBench dataset")
    ap.add_argument("--n-b1", type=int, default=200)
    ap.add_argument("--n-b2", type=int, default=300)
    ap.add_argument("--b2-k", default="16,32")
    ap.add_argument("--b2-seeds", default="0,1,2")
    ap.add_argument("--max-ctx", type=int, default=6000)
    ap.add_argument("--max-new", type=int, default=32, help="A and B1")
    ap.add_argument("--b2-max-new", type=int, default=6, help="B2 (decoding also stops at a newline)")
    # Experiments C, D, E (run_new.py). 0 skips a part.
    ap.add_argument("--n-c1", type=int, default=100, help="C1 items per LongBench dataset")
    ap.add_argument("--n-c2", type=int, default=200, help="C2 leak-test items (hotpotqa passages)")
    ap.add_argument("--n-c3", type=int, default=100, help="C3 instruction-edit items (2wikimqa passages)")
    ap.add_argument("--c2-max-ctx", type=int, default=2000, help="passage token cap in C2/C3")
    ap.add_argument("--n-d", type=int, default=100, help="D items per LongBench dataset")
    ap.add_argument("--n-d-b2", type=int, default=100, help="D test questions per TREC config")
    ap.add_argument("--n-e-graph", type=int, default=120, help="E HotpotQA-distractor items")
    ap.add_argument("--n-e", type=int, default=12, help="E items per LongBench dataset")
    ap.add_argument("--n-e-b2", type=int, default=60, help="E test questions per TREC config")
    ap.add_argument("--n-e-gate", type=int, default=24, help="E gate-test triples (half dependent, half control)")
    ap.add_argument("--n-e-gate-packed", type=int, default=8, help="first triples repeated with packed positions")
    ap.add_argument("--n-e-dyn", type=int, default=200, help="E dynamic few-shot test questions (x 2 conditions)")
    ap.add_argument("--e-dyn-pool", type=int, default=64, help="demo pool of the dynamic few-shot part")
    ap.add_argument("--e-dyn-k", type=int, default=8, help="demos per assembly in the dynamic few-shot part")
    # Experiments F, G (run_fg.py). 0 skips a part.
    ap.add_argument("--n-f1", type=int, default=100, help="F1 dependent-edit items PER FAMILY (alias, rule, coref)")
    ap.add_argument("--f1-max-par", type=int, default=10, help="F1: real paragraphs per item")
    ap.add_argument("--f1-max-new", type=int, default=24, help="F1: answers are a number or a name")
    ap.add_argument("--f1-families", default="alias,unit,coref", help="F1 families (optional extra: rule)")
    ap.add_argument("--n-f2", type=int, default=25, help="F2 questions per LongBench dataset (x 6 conditions)")
    ap.add_argument("--n-f3", type=int, default=25, help="F3 chained-edit items per LongBench dataset")
    ap.add_argument("--n-g", type=int, default=24, help="G test prompts (x 2 edit kinds)")
    ap.add_argument("--n-g-cal", type=int, default=24, help="G2 calibration prompts (0 skips G2)")
    ap.add_argument("--g-ks", default="8,32", help="G1: top-k values ('' skips G1)")
    ap.add_argument("--g-ranks", default="64,128", help="G2: reconstruction ranks ('' skips G2)")
    ap.add_argument("--g-cal-tok", type=int, default=40, help="G2: sampled tokens per calibration prompt and edit kind")
    # Experiment H (run_h.py). 0 skips a part.
    ap.add_argument("--n-h", type=int, default=150, help="H items per LongBench dataset (core arms)")
    ap.add_argument("--n-h-full", type=int, default=30, help="H: the first items per dataset that run ALL arms")
    ap.add_argument("--n-h-b2", type=int, default=60, help="H test questions per TREC config")
    # Experiment I (run_i.py). 0 skips a part.
    ap.add_argument("--n-i1", type=int, default=100, help="I1 mechanism items PER FAMILY (alias, unit, removed)")
    ap.add_argument("--i1-max-par", type=int, default=10, help="I1: real paragraphs per item")
    ap.add_argument("--n-i2", type=int, default=50, help="I2 questions per LongBench dataset (x 6 conditions)")
    ap.add_argument("--n-i2-time", type=int, default=3, help="I2: questions per dataset with repeated timings")
    ap.add_argument("--i2-repeats", type=int, default=3, help="I2: warm repeats of each context build")
    # Experiment J (run_j.py). 0 skips a setting.
    ap.add_argument("--j-settings", default="fewshot8,fewshot16,mhr,hotpot,longbench", help="J settings to run")
    ap.add_argument("--n-j-fewshot", type=int, default=1500, help="J questions per few-shot setting (k=8 and k=16)")
    ap.add_argument("--n-j-mhr", type=int, default=850, help="J MultiHopRAG questions")
    ap.add_argument("--n-j-hotpot", type=int, default=500, help="J HotpotQA-distractor questions")
    ap.add_argument("--n-j-longbench", type=int, default=150, help="J LongBench items per dataset")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args(argv)
    args.b2_k = [int(x) for x in args.b2_k.split(",")]
    args.b2_seeds = [int(x) for x in args.b2_seeds.split(",")]
    args.g_ks = [int(x) for x in args.g_ks.split(",") if x]
    args.g_ranks = [int(x) for x in args.g_ranks.split(",") if x]
    dtype = args.dtype or ("float16" if args.device.startswith("cuda") else "float32")
    os.makedirs(args.out, exist_ok=True)
    tag = f"g{args.shard}"
    t0 = time.time()
    mw = load_model(args.model, device=args.device, dtype=dtype)
    print(f"[{tag}] loaded {args.model} on {args.device} {dtype} in {time.time() - t0:.0f}s; "
          f"layers={mw.n_layers} heads={mw.n_heads}/{mw.n_kv_heads}", flush=True)
    with open(os.path.join(args.out, f"config_shard{args.shard}.json"), "w") as f:
        json.dump({**vars(args), "dtype": dtype, "blend_layer": A.BLEND_LAYER,
                   "stats_layers": A.stats_layers(mw.n_layers)}, f, indent=1)
    for exp in args.exp.split(","):
        path = os.path.join(args.out, f"{exp}_shard{args.shard}of{args.nshards}.jsonl")
        te = time.time()
        if exp in ("C", "D", "E"):
            from . import run_new
            fn = {"C": run_new.run_c, "D": run_new.run_d, "E": run_new.run_e}[exp]
        elif exp == "J":
            from .run_j import run_j as fn
        elif exp == "I":
            from .run_i import run_i as fn
        elif exp == "H":
            from .run_h import run_h as fn
        elif exp in ("F", "G"):
            from . import run_fg
            fn = {"F": run_fg.run_f, "G": run_fg.run_g}[exp]
        else:
            fn = {"A": run_a, "B1": run_b1, "B2": run_b2}[exp]
        fn(mw, args, path, tag)
        print(f"[{tag}] {exp} finished in {(time.time() - te) / 60:.1f} min", flush=True)
    print(f"[{tag}] all done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
