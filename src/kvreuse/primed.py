"""Experiment H: "primed" chunk caches.

Each chunk is cached ONCE, not alone and not after the instruction only, but after a
generic filler: its K/V come from one offline encode of [prefix][filler][chunk]. Online
the keys are re-rotated to the chunk's true position and the filler's K/V are simply
not there. One entry per chunk, content-addressed and order-free, nothing recomputed.

    shared      [prefix][chunk]               (existing arm; = primed with an empty filler)
    primed_x    [prefix][filler x][chunk]
    primed_c    [prefix][another chunk][chunk] (reference: not order-free)

Checked in ``tests/test_primed.py``; design and analysis in ``analyze_h``.
"""

from __future__ import annotations

import random
import re

import torch

from .arms import BLEND_LAYER, Ctx, Encodings
from .core import KV, Blend, ModelWrap, Timer, encode_chunk, forward_tokens, rerotate_kv
from .prompts import Parts, enc as tok_enc

# Content-free running text: it announces reference material and says nothing about it.
_A = [
    "The text below is reference material.",
    "It was gathered from several sources and is reproduced here without changes.",
    "Each part is separated from the next one and can be read on its own.",
    "Nothing in this notice describes the material, and nothing in it is needed to answer a question about the "
    "material.",
    "It is here only so that the material is preceded by ordinary running text of a similar length and style.",
    "Please read the material that follows with care.",
]
_A_MORE = [
    "The order in which the parts appear carries no meaning, and no part is more important than another.",
    "Some parts are long and some are short; their length says nothing about how useful they are.",
    "Names, dates and numbers are given as they were found, and no attempt was made to check them or to bring them "
    "up to date.",
    "Where two parts disagree, neither has been corrected, and the reader should not assume that the later one is "
    "right.",
    "The material was not written for this purpose, so it may mention things that are explained nowhere in it.",
    "No part was shortened because of what it says; where a part ends early, it is only for reasons of space.",
    "This notice is the same every time, whatever material comes after it, and it will not be mentioned again.",
    "It has no title, no author and no date, and it should not be quoted or summarised.",
    "Nothing that follows refers back to it, and it does not refer to anything that follows except to say that it "
    "follows.",
    "If a question is asked later, the answer is to be looked for in the material and not in these lines.",
    "These lines end here, and the material begins immediately after them.",
]
FILLER_TEXT = {
    "a30": " ".join(_A[:3]) + "\n\n",
    "a": " ".join(_A) + "\n\n",
    "a300": " ".join(_A + _A_MORE) + "\n\n",
    # same domain and format as A's passages: a Wikipedia-style paragraph about a fictional bridge
    "b_qa": ("Passage 0:\nHalden Bridge\nHalden Bridge is a steel arch bridge over the River Orrin in the town of "
             "Halden. It was designed by the engineer Tobias Verran and opened to traffic in 1931, replacing a timber "
             "ferry crossing that had operated since the eighteenth century. The bridge has a main span of 142 metres "
             "and carries two lanes of road traffic and a footpath. It was strengthened in 1987 and has been a "
             "protected structure since 2004.\n"),
    # same format as B2's demos: one fixed demo written for this experiment
    "b_b2": "Question: How many pages does the printed manual have ?\nType: number\n\n",
}
H_ARMS_CORE = ["full", "rerot", "shared", "primed_a"]
H_ARMS = H_ARMS_CORE + ["blend15", "shared_blend15", "primed_a30", "primed_a300", "primed_b", "primed_c",
                        "primed_a_blend15"]


def filler_tokens(tok, name: str) -> list:
    return tok_enc(tok, FILLER_TEXT[name])


def parse_primed(arm: str):
    """'primed_a300' -> ('a300', None); 'primed_a_blend15' -> ('a', 0.15); else None."""
    m = re.fullmatch(r"primed_([a-z]\d*)(?:_blend(\d+))?", arm)
    return (m.group(1), int(m.group(2)) / 100 if m.group(2) else None) if m else None


def partners(chunks) -> list:
    """For ``primed_c``: per chunk i, the index j != i of the chunk it is encoded after,
    drawn once and seeded by the chunk's own tokens and the prompt size (the same prompt
    always gives the same draw). A single chunk has no partner (None)."""
    m = len(chunks)
    if m < 2:
        return [None] * m
    out = []
    for i, c in enumerate(chunks):
        j = random.Random(f"h-c-{m}-{i}-{len(c)}-{sum(c[:16])}").randrange(m - 1)
        out.append(j if j < i else j + 1)
    return out


draw_partners = partners   # ``prepare_primed`` has an argument called ``partners``


def prepare_primed(mw: ModelWrap, parts: Parts, enc: Encodings, filler, blend_ratio=None, partners=None,
                   memo: dict | None = None, extra: int = 64) -> Ctx:
    """Context cache of the ``primed`` arms.

    ``filler``: a list of token ids (the filler is encoded once after the prefix; with
    ``memo`` that encode is shared across prompts with the same prefix), or ``"chunk"``:
    chunk i is encoded after chunk ``partners[i]`` of the same prompt (default
    ``partners(parts.chunks)``), whose own K/V are its ``shared`` encoding.

    Offline (not timed as online cost, logged in ``enc.t['primed']``): one encode per
    chunk. Online: concatenation and one rotation per chunk; ``n_recomputed`` = 0.
    ``blend_ratio``: additionally the CacheBlend-lite pass of ``shared_blend`` on top
    (all context tokens at layers 0..BLEND_LAYER, the top ratio by value deviation
    continue), same cost convention."""
    L, P, E, starts = mw.n_layers, len(parts.prefix), parts.ctx_end, parts.starts
    n_ctx = E - P
    sysc = enc.sys_prefix()
    encs = []
    with Timer(mw) as t_off:
        if isinstance(filler, str):
            assert filler == "chunk"
            ps = draw_partners(parts.chunks) if partners is None else partners
            for i, ch in enumerate(parts.chunks):
                j = ps[i]
                if j is None:
                    encs.append((enc.shared(i), starts[i] - P))
                    continue
                pre = KV.concat([sysc, enc.shared(j)])
                encs.append((encode_chunk(mw, ch, prefix_cache=pre), starts[i] - pre.length))
        else:
            filler = list(filler)
            key = ("primed", tuple(parts.prefix), tuple(filler))
            pre = None if memo is None else memo.get(key)
            if pre is None:
                pre = sysc.clone(extra_capacity=len(filler))
                if filler:
                    forward_tokens(mw, pre, torch.arange(P, P + len(filler)), torch.tensor(filler), want_logits=False)
                if memo is not None:
                    memo[key] = pre
            for i, ch in enumerate(parts.chunks):
                encs.append((encode_chunk(mw, ch, prefix_cache=pre), starts[i] - pre.length))
    enc.t["primed"] = enc.t.get("primed", 0.0) + t_off.dt
    ids = torch.tensor(parts.all_ids()[:E])
    with Timer(mw) as tm:
        c = KV.concat([sysc] + [rerotate_kv(mw, kv, d) for kv, d in encs], extra_capacity=extra)
        assert c.length == E
        n_rec, flops, sel = 0, 0.0, []
        if blend_ratio is not None:
            S = torch.arange(P, E)
            b = Blend(layer=BLEND_LAYER, ratio=blend_ratio, candidates=torch.ones(n_ctx, dtype=torch.bool))
            forward_tokens(mw, c, S, ids[S], blend=b, want_logits=False)
            sel = b.selected_slots.tolist()
            n_rec, flops = len(sel), (BLEND_LAYER * n_ctx + (L - BLEND_LAYER) * len(sel)) / (L * n_ctx)
    return Ctx(c, tm.dt, n_rec, flops, sel)
