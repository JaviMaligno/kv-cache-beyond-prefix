"""Runner for Experiment H, primed chunk caches (dispatched from ``kvreuse.run``).

Shards ``<out>/H_shard<g>of<n>.jsonl``, resumable, same record layout as D:
part ``A``       the first ``--n-h-full`` LongBench items per dataset, ALL arms
part ``A_core``  the remaining items up to ``--n-h`` per dataset, core arms only
                 (full, rerot, shared, primed_a)
part ``B2``      TREC few-shot, one unit per (k, seed, arm), all arms
"""

from __future__ import annotations

from . import arms as A
from . import methods as M
from . import primed as H
from .data import load_longbench
from .run_new import _b2_part, _qa_part


def h_builder(task: str, memo: dict):
    """``task``: 'qa' or 'b2' (which same-format filler ``primed_b`` uses). ``memo``
    keeps the filler encodes for the whole run (one per filler and prefix)."""

    def builder(mw, parts):
        enc = A.Encodings(mw, parts)
        tok = mw.tokenizer

        def build(arm, full_ctx):
            pr = H.parse_primed(arm)
            if pr is None:
                sb = M.parse_shared_blend(arm)
                return M.prepare_shared_blend(mw, parts, enc, sb) if sb is not None else A.prepare_context(
                    mw, parts, enc, arm)
            name, ratio = pr
            if name == "c":
                return H.prepare_primed(mw, parts, enc, "chunk", blend_ratio=ratio)
            filler = H.filler_tokens(tok, f"b_{task}" if name == "b" else name)
            return H.prepare_primed(mw, parts, enc, filler, blend_ratio=ratio, memo=memo)

        return build, lambda: {"offline_s": dict(enc.t)}

    return builder


def run_h(mw, args, path, tag):
    memo = {}
    if args.n_h > 0:
        full, core = [], []
        for ds in ("hotpotqa", "2wikimqa"):
            items = load_longbench(mw.tokenizer, datasets=(ds,), n_per=args.n_h, max_ctx_tokens=args.max_ctx)
            full += items[: args.n_h_full]
            core += items[args.n_h_full:]
        if full:
            _qa_part(mw, args, path, tag, "H", "A", full, H.H_ARMS, h_builder("qa", memo))
        if core:
            _qa_part(mw, args, path, tag, "H", "A_core", core, H.H_ARMS_CORE, h_builder("qa", memo))
    if args.n_h_b2 > 0:
        _b2_part(mw, args, path, tag, "H", H.H_ARMS, h_builder("b2", memo), args.n_h_b2)
