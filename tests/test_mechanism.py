"""Exactness tests for Experiment I, the two controls asked by the external review
(written before ``kvreuse.mechanism`` and ``kvreuse.data_i`` existed). Qwen2.5-0.5B, CPU,
fp32. ``uv run pytest -s tests/test_mechanism.py``.

* M1: ``stale_target`` on spans that cover everything after the edit IS the true
  computation; on real spans it recomputes exactly those tokens (every other reused
  token keeps call 1's K/V, bit for bit) and costs their share.
* M2: the control spans: as many tokens, none inside an excluded passage, no overlap,
  deterministic.
* M3: ``prefix_only`` (reuse the exact common prefix of call 1, recompute everything from
  the edit on) and ``split_same`` (the new prompt prefilled in two calls split at the
  edit) are both the true computation, up to the rounding of the two-call path.
* M4: the I1 items: fresh (no question shared with F1's items), counterbalanced, target
  spans that hold exactly the fact sentences, a removed-value family whose old value is
  nowhere in call 2's text; note-only and passages-only prompts.
* M5: the I2 items: questions never used by C, D, F or H; the same kind of text at
  every size; front / mid.
"""

import os

import pytest
import torch

from kvreuse import mechanism as X
from kvreuse import methods as M
from kvreuse.arms import Encodings, answer, prepare_context
from kvreuse.core import KV, load_model
from kvreuse.metrics import normalize_answer
from kvreuse.prompts import QA_TAIL, Parts, build_parts, enc as tok_enc, template_halves

MODEL = os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LOGIT_TOL = 1e-4

P1 = ("Passage 1:\nGates v. Collier\nGates v. Collier was a case decided in federal court in 1972 "
      "that ended the trusty system at Mississippi State Penitentiary and the abuse of inmates.\n")
P2 = ("Passage 2:\nMiller v. California\nMiller v. California was a landmark decision of the US "
      "Supreme Court in 1973 that redefined its definition of obscenity.\n")
P3 = ("Passage 3:\nRoe v. Wade\nRoe v. Wade was a decision of the US Supreme Court in 1973 on "
      "the constitutional right to abortion.\n")
Q = QA_TAIL.format(q="Which case was decided first, Miller v. California or Gates v. Collier?")
H0 = "Request id: 48213. Date: Tuesday 3 March 2026, 09:14.\n\n"
H1 = "Request id: 7. Date: Wednesday 23 September 2026, 17:02.\n\n"


@pytest.fixture(scope="module")
def mw():
    torch.manual_seed(0)
    return load_model(MODEL, device="cpu", dtype="float32")


@pytest.fixture(scope="module")
def setup(mw):
    tok = mw.tokenizer
    head, _ = template_halves(tok)
    prefix = tok_enc(tok, head + M.C_HEAD)
    ho, hn = tok_enc(tok, H0), tok_enc(tok, H1)
    chunks = [tok_enc(tok, p) for p in (P1, P2, P3)]
    suffix = build_parts(tok, "", [], Q).suffix
    old = M.stale_call1(mw, prefix, ho, chunks)
    parts = Parts(prefix=prefix + hn, chunks=chunks, suffix=suffix)
    full = prepare_context(mw, parts, Encodings(mw, parts), "full")
    return prefix, ho, hn, chunks, suffix, old, parts, full


def _logits(mw, cache, parts):
    spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
    return answer(mw, cache, parts.ctx_end, parts.suffix, spans, max_new=1, return_logits=True)["first_logits"]


def _max_kv_diff(a: KV, b: KV, lo, hi):
    return max(max((a.k[l][:, :, lo:hi] - b.k[l][:, :, lo:hi]).abs().max().item(),
                   (a.v[l][:, :, lo:hi] - b.v[l][:, :, lo:hi]).abs().max().item()) for l in range(len(a.k)))


def test_m1_stale_target(mw, setup):
    prefix, ho, hn, chunks, suffix, old, parts, full = setup
    n_post, nb, Pn = sum(len(c) for c in chunks), len(hn), len(prefix) + len(hn)
    every = X.prepare_stale_spans(mw, prefix, len(ho), hn, chunks, old, [(0, n_post)])
    d = (_logits(mw, full.cache, parts) - _logits(mw, every.cache, parts)).abs().max().item()
    assert d < LOGIT_TOL and every.flops_frac == pytest.approx(1.0)
    spans = [(5, 12), (len(chunks[0]) + 3, len(chunks[0]) + 9)]
    st = X.prepare_stale_spans(mw, prefix, len(ho), hn, chunks, old, spans)
    plain = M.prepare_stale(mw, prefix, len(ho), hn, chunks, old)
    inside = torch.zeros(parts.ctx_end, dtype=torch.bool)
    for a, b in spans:
        inside[Pn + a: Pn + b] = True
    rest = (~inside).nonzero().flatten()
    for l in range(mw.n_layers):
        assert torch.equal(st.cache.k[l][:, :, rest], plain.cache.k[l][:, :, rest])
        assert torch.equal(st.cache.v[l][:, :, rest], plain.cache.v[l][:, :, rest])
    ins = inside.nonzero().flatten()
    moved = max((st.cache.v[l][:, :, ins] - plain.cache.v[l][:, :, ins]).abs().max().item()
                for l in range(2, mw.n_layers))
    print(f"\n[M1] spans = everything: max|dlogit| vs full {d:.2e}; 13 target tokens moved by {moved:.3f}, all "
          f"others identical to stale; flops {st.flops_frac:.3f}")
    assert moved > 1e-3 and st.selected == sorted(inside.nonzero().flatten().tolist())
    assert st.n_recomputed == nb + 13 and st.flops_frac == pytest.approx((nb + 13) / (nb + n_post))


def test_m2_control_spans():
    lens = [40, 9, 55, 30, 61, 12]
    for target in ([(3, 20)], [(45, 60), (100, 111)], [(0, 9)]):
        n = sum(b - a for a, b in target)
        sp = X.other_spans(lens, exclude={0, 2}, n_tokens=n, seed="x")
        assert sp == X.other_spans(lens, exclude={0, 2}, n_tokens=n, seed="x")
        assert sum(b - a for a, b in sp) == n
        starts = [sum(lens[:i]) for i in range(len(lens))]
        banned = [(starts[i], starts[i] + lens[i]) for i in (0, 2)]
        for a, b in sp:
            assert 0 <= a < b <= sum(lens) and all(b <= x or a >= y for x, y in banned)
        cover = sorted(sp)
        assert all(cover[i][1] <= cover[i + 1][0] for i in range(len(cover) - 1)), "no overlap"
    assert sum(b - a for a, b in X.other_spans(lens, {0, 2}, 10 ** 6, "x")) == 9 + 30 + 61 + 12, "clipped to the pool"
    assert X.other_spans(lens, {0, 2}, 17, "x") != X.other_spans(lens, {0, 2}, 17, "y")


def test_m3_prefix_only_and_split_same_are_exact(mw, setup):
    prefix, ho, hn, chunks, suffix, old, parts, full = setup
    lf = _logits(mw, full.cache, parts)
    n_post, nb = sum(len(c) for c in chunks), len(hn)
    po = X.prepare_prefix_only(mw, prefix, hn, chunks, old)
    ss = X.prepare_split_same(mw, prefix, hn, chunks)
    for name, c in (("prefix_only", po), ("split_same", ss)):
        d = (lf - _logits(mw, c.cache, parts)).abs().max().item()
        dk = _max_kv_diff(c.cache, full.cache, 0, parts.ctx_end)
        print(f"\n[M3] {name} vs full: max|dlogit| = {d:.2e}, max|dKV| = {dk:.2e}; recomputed {c.n_recomputed}")
        assert d < LOGIT_TOL and dk < 1e-4
    assert po.n_recomputed == nb + n_post and po.flops_frac == pytest.approx(1.0)
    assert ss.n_recomputed == len(prefix) + nb + n_post
    # mid-prompt edit: the common prefix includes the first passage
    pre = prefix + ho + chunks[0]
    blk_old, blk_new, post = chunks[1], tok_enc(mw.tokenizer, "Passage 2:\nAnother paragraph, unrelated.\n"), [chunks[2]]
    old2 = M.stale_call1(mw, pre, blk_old, post)
    p2 = Parts(prefix=pre + blk_new, chunks=post, suffix=suffix)
    f2 = prepare_context(mw, p2, Encodings(mw, p2), "full")
    po2 = X.prepare_prefix_only(mw, pre, blk_new, post, old2)
    d2 = (_logits(mw, f2.cache, p2) - _logits(mw, po2.cache, p2)).abs().max().item()
    assert d2 < LOGIT_TOL and po2.n_recomputed == len(blk_new) + len(post[0])
    t = X.timed(lambda: X.prepare_prefix_only(mw, pre, blk_new, post, old2), repeats=3)
    assert len(t["runs"]) == 3 and t["median"] == sorted(t["runs"])[1] > 0


def test_m4_mechanism_items(mw):
    from kvreuse.data_f import load_f1
    from kvreuse.data_i import I1_FAMILIES, load_i1
    from kvreuse.methods import leak_label

    tok = mw.tokenizer
    items = load_i1(tok, n_per_family=4, max_par=5)
    assert [it["meta"]["family"] for it in items] == [f for _ in range(4) for f in I1_FAMILIES]
    assert I1_FAMILIES == ["alias", "unit", "removed"] and items == load_i1(tok, n_per_family=4, max_par=5)
    f1_ids = {it["meta"]["id"] for it in load_f1(tok, n_per_family=100)}
    big = load_i1(tok, n_per_family=100)
    assert len(big) == 300 and not {it["meta"]["id"] for it in big} & f1_ids, "fresh: no question shared with F1"
    assert len({it["meta"]["id"] for it in big}) == 300
    order = {f: [it["meta"]["order"] for it in big if it["meta"]["family"] == f] for f in I1_FAMILIES}
    for f, o in order.items():
        counts = {x: o.count(x) for x in set(o)}
        assert len(counts) >= 2 and max(counts.values()) - min(counts.values()) <= 1, f"{f} counterbalanced: {counts}"
    assert set(order["alias"]) == {"old first", "new first"} and len(set(order["unit"])) == 4
    for it in items:
        m = it["meta"]
        post = [t for c in it["post"] for t in c]
        txt = tok.decode(post)
        held = "".join(tok.decode(post[a:b]) for a, b in m["target_spans"])
        old, new, q = tok.decode(it["b_old"]), tok.decode(it["b_new"]), tok.decode(it["suffix"])
        assert it["b_old"] != it["b_new"] and m["value_old"] != m["value_new"]
        assert 0 < m["target_tokens"] == sum(b - a for a, b in m["target_spans"]) < len(post) / 4
        assert m["other_pool"] and all(0 <= i < len(it["post"]) for i in m["other_pool"])
        starts = [sum(len(c) for c in it["post"][:i]) for i in range(len(it["post"]))]
        for a, b in m["target_spans"]:   # no target token inside a control passage
            assert all(b <= starts[i] or a >= starts[i] + len(it["post"][i]) for i in m["other_pool"])
        if m["family"] in ("alias", "unit"):
            # both candidate values are in the passages, inside the target spans and nowhere else
            for v in (m["value_old"], m["value_new"]):
                assert held.count(v) == 1 and txt.count(v) == 1 and v not in old + new + q
            first = min((txt.index(m["value_old"]), "old"), (txt.index(m["value_new"]), "new"))[1]
            assert m["order"].startswith(f"{first} first") or f"{first} first" in m["order"]
        else:
            # removed value: the names are only in the note; call 2's text does not contain the old one
            rest = normalize_answer(tok.decode(it["pre"]) + txt + q)
            assert normalize_answer(m["value_old"]) not in rest and normalize_answer(m["value_new"]) not in rest
            assert m["value_old"] in old and m["value_new"] in new and "duty officer" in held and "duty officer" in q
        assert leak_label(m["value_old"], m["value_new"], m["value_old"]) == "old"
    it = items[0]
    print("\n[M4] alias: " + tok.decode(it["b_new"]).strip() + " | target: "
          + " / ".join(tok.decode([t for c in it["post"] for t in c][a:b]).strip() for a, b in it["meta"]["target_spans"]))
    it = items[2]
    print("[M4] removed: " + tok.decode(it["b_old"]).strip() + " -> " + tok.decode(it["b_new"]).strip() + " | "
          + tok.decode([t for c in it["post"] for t in c][slice(*it["meta"]["target_spans"][0])]).strip() + " | "
          + it["meta"]["question"])


def test_m5_size_position_items(mw):
    from kvreuse.data_i import I2_CONDITIONS, I2_FIRST, load_i2
    from kvreuse.data import load_longbench

    tok = mw.tokenizer
    items = load_i2(tok, n_per=2, max_ctx=600)
    assert I2_FIRST == 150 and I2_CONDITIONS == ["front30", "mid30", "front200", "mid200", "front800", "mid800"]
    assert len(items) == 2 * 2 * 6
    want = {ds: [p.meta["id"] for p in load_longbench(tok, datasets=(ds,), n_per=200, max_ctx_tokens=600)[150:152]]
            for ds in ("hotpotqa", "2wikimqa")}
    for it in items:
        m = it["meta"]
        assert m["id"] in want[m["dataset"]], "questions 150.. of each dataset: not used by C, D, F or H"
        assert it["b_old"] != it["b_new"] and abs(len(it["b_old"]) - m["size"]) <= 2 and abs(len(it["b_new"]) - m["size"]) <= 2
        for blk in (it["b_old"], it["b_new"]):
            assert tok.decode(blk).startswith("Additional passage:\n"), "the same kind of text at every size"
        assert (m["exact_passage_tokens"] > 0) == (m["position"] == "mid")
        assert m["ctx_tokens_total"] == len(it["pre"]) - len(it["prefix"]) + len(it["b_new"]) + sum(len(c) for c in it["post"])
