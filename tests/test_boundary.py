"""Exactness tests for Experiment F, "the boundary of stale reuse" (written before the
code of ``kvreuse.boundary`` / ``kvreuse.data_f`` existed), Qwen2.5-0.5B, CPU, fp32.

Run with ``uv run pytest -s tests/test_boundary.py`` to see the printed numbers.

What each check can catch:
* F1: ``stale_sel`` with a 100 % budget is the true computation (plumbing of the
  two-pass selection); with the SAME header nothing deviates and it equals full.
* F2: ``stale_sel`` recomputes exactly ceil(r n) tokens; the set is the top of the
  documented layer-1 K+V deviation, recomputed here from HF's OWN forward of the two
  prompts; every other reused token keeps call 1's K/V at EVERY layer (this is the
  difference with ``stale_blend``, which leaves fresh layer-0/1 K/V on all of them).
* F3: an edit in the MIDDLE of the prompt: what precedes the edit is exact, the block
  is exact, what follows is call 1's K/V rotated by the shift (against HF's forward).
* F4: chained stale calls never touch the passages except by rotation: after three
  chained edits the cache equals ONE stale step from call 0 to the last header.
* F5: the chained blend carries its repaired tokens forward (it is NOT the one-step
  blend from call 0), and its first step is the existing ``stale_blend``.
* F6-F8: the item builders (dependent-edit families, size x position sweep, chains).
  F6 was updated on 2026-12-02 when the families were redesigned (see analyze_fg, AMENDMENT).
"""

import math
import os

import pytest
import torch

from kvreuse import boundary as B
from kvreuse import methods as M
from kvreuse.arms import BLEND_LAYER, Encodings, answer, prepare_context
from kvreuse.core import KV, load_model, rerotate_kv
from kvreuse.data import contains_words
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
H2 = "Request id: 90455. Date: Sunday 1 February 2026, 23:59.\n\n"
H3 = "Request id: 512. Date: Friday 13 November 2026, 06:30.\n\n"


@pytest.fixture(scope="module")
def mw():
    torch.manual_seed(0)
    return load_model(MODEL, device="cpu", dtype="float32")


def _logits(mw, cache, parts):
    spans = [(s, s + len(c)) for s, c in zip(parts.starts, parts.chunks)]
    return answer(mw, cache, parts.ctx_end, parts.suffix, spans, max_new=1, return_logits=True)["first_logits"]


def _max_kv_diff(a: KV, b: KV, lo, hi, layers=None):
    layers = range(len(a.k)) if layers is None else layers
    return max(max((a.k[l][:, :, lo:hi] - b.k[l][:, :, lo:hi]).abs().max().item(),
                   (a.v[l][:, :, lo:hi] - b.v[l][:, :, lo:hi]).abs().max().item()) for l in layers)


def _hf_kv(mw, ids) -> KV:
    with torch.no_grad():
        pkv = mw.model(torch.tensor([ids]), use_cache=True).past_key_values
    return KV([pkv[l][0].clone() for l in range(mw.n_layers)], [pkv[l][1].clone() for l in range(mw.n_layers)],
              len(ids))


def _setup(mw, h_old, h_new):
    tok = mw.tokenizer
    head, _ = template_halves(tok)
    prefix = tok_enc(tok, head + M.C_HEAD)
    ho, hn = tok_enc(tok, h_old), tok_enc(tok, h_new)
    chunks = [tok_enc(tok, p) for p in (P1, P2, P3)]
    suffix = build_parts(tok, "", [], Q).suffix
    old = M.stale_call1(mw, prefix, ho, chunks)
    return prefix, ho, hn, chunks, suffix, old, Parts(prefix=prefix + hn, chunks=chunks, suffix=suffix)


# ----------------------------------------------------------------------------
# stale_sel
# ----------------------------------------------------------------------------

def test_f1_stale_sel_full_budget_and_same_header(mw):
    prefix, ho, hn, chunks, suffix, old, parts = _setup(mw, H0, H1)
    full = prepare_context(mw, parts, Encodings(mw, parts), "full")
    lf = _logits(mw, full.cache, parts)
    st = B.prepare_stale_sel(mw, prefix, len(ho), hn, chunks, old, ratio=1.0)
    d = (lf - _logits(mw, st.cache, parts)).abs().max().item()
    dkv = _max_kv_diff(st.cache, full.cache, 0, parts.ctx_end)
    n_pass = sum(len(c) for c in chunks)
    print(f"\n[F1] stale_sel, 100 % budget vs full: max|dlogit| = {d:.2e}, max|dKV| = {dkv:.2e}; "
          f"flops {st.flops_frac:.3f}")
    assert d < LOGIT_TOL and dkv < 1e-4 and len(st.selected) == n_pass
    assert st.n_recomputed == len(hn) + n_pass and st.flops_frac == pytest.approx(1.0)

    prefix, ho, hn, chunks, suffix, old, parts = _setup(mw, H0, H0)
    full = prepare_context(mw, parts, Encodings(mw, parts), "full")
    st = B.prepare_stale_sel(mw, prefix, len(ho), hn, chunks, old, ratio=0.05)
    d = (_logits(mw, full.cache, parts) - _logits(mw, st.cache, parts)).abs().max().item()
    print(f"[F1] same header, 5 % budget: max|dlogit| = {d:.2e}")
    assert d < LOGIT_TOL


def test_f2_stale_sel_selects_the_top_layer1_deviation_and_touches_nothing_else(mw):
    prefix, ho, hn, chunks, suffix, old, parts = _setup(mw, H0, H1)
    shift = len(hn) - len(ho)
    assert shift != 0
    P0, Pn, E = len(prefix), len(prefix) + len(hn), parts.ctx_end
    n_pass = E - Pn
    ratio = 0.15
    plain = M.prepare_stale(mw, prefix, len(ho), hn, chunks, old)
    st = B.prepare_stale_sel(mw, prefix, len(ho), hn, chunks, old, ratio=ratio)
    bl = M.prepare_stale(mw, prefix, len(ho), hn, chunks, old, blend_ratio=ratio)
    n_keep = math.ceil(round(ratio * n_pass, 6))
    assert len(st.selected) == n_keep == len(bl.selected)

    # the documented score, from HF's own forward of both prompts (layer SEL_LAYER, keys in
    # the frame of call 2): dK / mean(K^2) + dV / mean(V^2), sums over heads and dims
    flat = [t for c in chunks for t in c]
    hf_new = _hf_kv(mw, prefix + hn + flat).slice(Pn, E)
    hf_old = rerotate_kv(mw, _hf_kv(mw, prefix + ho + flat).slice(P0 + len(ho), P0 + len(ho) + n_pass), shift)
    l = B.SEL_LAYER
    assert l == BLEND_LAYER == 1
    sq = lambda x: (x.float() ** 2).sum(dim=(0, 1, 3))
    score = (sq(hf_new.k[l][:, :, :n_pass] - hf_old.k[l][:, :, :n_pass]) / sq(hf_old.k[l][:, :, :n_pass]).mean()
             + sq(hf_new.v[l][:, :, :n_pass] - hf_old.v[l][:, :, :n_pass]) / sq(hf_old.v[l][:, :, :n_pass]).mean())
    want = sorted((torch.topk(score, n_keep).indices + Pn).tolist())
    assert sorted(st.selected) == want, "stale_sel must pick the top layer-1 K+V deviation"
    mine = B.sel_scores(hf_new, hf_old, 0, n_pass)
    assert torch.allclose(mine, score, rtol=1e-4, atol=1e-8)

    # every non-selected reused token keeps call 1's K/V at EVERY layer; selected ones change
    sel = torch.zeros(E, dtype=torch.bool)
    sel[st.selected] = True
    rest = (~sel).nonzero().flatten()
    rest = rest[rest >= Pn]
    for ly in range(mw.n_layers):
        assert torch.equal(st.cache.k[ly][:, :, rest], plain.cache.k[ly][:, :, rest])
        assert torch.equal(st.cache.v[ly][:, :, rest], plain.cache.v[ly][:, :, rest])
    moved = max((st.cache.v[ly][:, :, st.selected] - plain.cache.v[ly][:, :, st.selected]).abs().max().item()
                for ly in range(2, mw.n_layers))
    # stale_blend, by contrast, rewrites layer 1 of every reused token
    bl_l1 = (bl.cache.v[1][:, :, rest] - plain.cache.v[1][:, :, rest]).abs().max().item()
    L = mw.n_layers
    want_flops = (L * len(hn) + B.SEL_LAYER * n_pass + (L - B.SEL_LAYER) * n_keep) / (L * (len(hn) + n_pass))
    print(f"\n[F2] stale_sel {n_keep}/{n_pass} tokens; selected moved by {moved:.3f} (layers >= 2); non-selected "
          f"identical to call 1 at all layers; stale_blend moves non-selected layer-1 V by {bl_l1:.3f}; "
          f"overlap with blend's selection {len(set(st.selected) & set(bl.selected))}/{n_keep}; flops {st.flops_frac:.3f}")
    assert moved > 1e-3 and bl_l1 > 1e-4
    assert st.flops_frac == pytest.approx(want_flops) == pytest.approx(bl.flops_frac)
    assert st.n_recomputed == len(hn) + n_keep


# ----------------------------------------------------------------------------
# edits anywhere, chains
# ----------------------------------------------------------------------------

def test_f3_mid_prompt_edit(mw):
    """[prefix][P1] | block | [P2][P3]: everything before the edit and the block itself
    are exact; what follows is the call-1 computation, rotated by the shift."""
    tok = mw.tokenizer
    head, _ = template_halves(tok)
    prefix = tok_enc(tok, head + M.C_HEAD)
    c1, c2, c3 = (tok_enc(tok, p) for p in (P1, P2, P3))
    b_old, b_new = tok_enc(tok, H0), tok_enc(tok, H1)
    pre, post = prefix + c1, [c2, c3]
    old = M.stale_call1(mw, pre, b_old, post)
    st = M.prepare_stale(mw, pre, len(b_old), b_new, post, old)
    flat = c2 + c3
    hf_new, hf_old = _hf_kv(mw, pre + b_new + flat), _hf_kv(mw, pre + b_old + flat)
    a, b = len(pre) + len(b_new), len(pre) + len(b_new) + len(flat)
    d_exact = _max_kv_diff(st.cache, hf_new, 0, a)
    back = rerotate_kv(mw, st.cache.slice(a, b), len(b_old) - len(b_new))
    ref = hf_old.slice(len(pre) + len(b_old), hf_old.length)
    d_stale = _max_kv_diff(back, ref, 0, ref.length)
    d_true = _max_kv_diff(st.cache, hf_new, a, b, layers=range(1, mw.n_layers))
    print(f"\n[F3] mid-prompt edit: before the edit + block vs HF(new) {d_exact:.2e}; after the edit vs HF(old), "
          f"rotated back {d_stale:.2e}; after the edit vs HF(new) {d_true:.3f} (stale)")
    assert d_exact < 1e-4 and d_stale < 1e-4 and d_true > 1e-3

    out, info = B.run_edit_item(mw, pre, b_old, b_new, post, build_parts(tok, "", [], Q).suffix,
                                arms=["full", "old", "stale", "stale_blend5", "stale_sel5"], max_new=4)
    assert set(out) == {"full", "old", "stale", "stale_blend5", "stale_sel5"}
    n_post = len(flat)
    assert info["n_block_new"] == len(b_new) and info["stale_tokens"] == n_post and info["shift"] == len(b_new) - len(b_old)
    assert out["stale"]["frac_recomputed"] == pytest.approx(len(b_new) / (len(b_new) + n_post))
    assert out["full"]["frac_recomputed"] == 1.0 and out["old"]["frac_recomputed"] == 0.0
    assert out["stale"]["vdist"][0] < 1e-6 and out["stale"]["vdist"][2] > 0
    assert out["stale_sel5"]["n_selected"] == out["stale_blend5"]["n_selected"] == math.ceil(0.05 * n_post)
    assert out["stale_sel5"]["sel_in_dep"] is None and info["dep_share"] is None, "no dependent spans given"


def test_f4_chain_of_stale_calls_is_one_step_from_call0(mw):
    prefix, h0, _, chunks, suffix, call0, _ = _setup(mw, H0, H1)
    tok = mw.tokenizer
    hs = [h0] + [tok_enc(tok, h) for h in (H1, H2, H3)]
    assert len({len(h) for h in hs}) > 1, "headers of different token counts, so rotations compose"
    steps = list(B.stale_chain(mw, prefix, hs, chunks, call0))
    assert [d for d, _ in steps] == [1, 2, 3]
    direct = M.prepare_stale(mw, prefix, len(h0), hs[3], chunks, call0)
    E = len(prefix) + len(hs[3]) + sum(len(c) for c in chunks)
    d = _max_kv_diff(steps[-1][1].cache, direct.cache, 0, E)
    one = M.prepare_stale(mw, prefix, len(h0), hs[1], chunks, call0)
    d1 = _max_kv_diff(steps[0][1].cache, one.cache, 0, len(prefix) + len(hs[1]) + sum(len(c) for c in chunks))
    print(f"\n[F4] 3 chained stale calls vs one stale step from call 0: max|dKV| = {d:.2e} (rotation rounding only); "
          f"first step vs prepare_stale {d1:.2e}")
    assert d < 1e-4 and d1 == 0.0
    assert all(c.n_recomputed == len(h) for (_, c), h in zip(steps, hs[1:]))


def test_f5_chained_blend_carries_its_repairs(mw):
    prefix, h0, _, chunks, suffix, call0, _ = _setup(mw, H0, H1)
    tok = mw.tokenizer
    hs = [h0] + [tok_enc(tok, h) for h in (H1, H2, H3)]
    steps = list(B.stale_chain(mw, prefix, hs, chunks, call0, blend_ratio=0.15))
    one = M.prepare_stale(mw, prefix, len(h0), hs[1], chunks, call0, blend_ratio=0.15)
    E1 = len(prefix) + len(hs[1]) + sum(len(c) for c in chunks)
    assert _max_kv_diff(steps[0][1].cache, one.cache, 0, E1) == 0.0
    direct = M.prepare_stale(mw, prefix, len(h0), hs[3], chunks, call0, blend_ratio=0.15)
    E3 = len(prefix) + len(hs[3]) + sum(len(c) for c in chunks)
    d = _max_kv_diff(steps[-1][1].cache, direct.cache, len(prefix) + len(hs[3]), E3, layers=range(2, mw.n_layers))
    print(f"\n[F5] chained blend15 after 3 edits vs one blend15 step from call 0: max|dKV| = {d:.3f} (expected > 0: "
          f"tokens repaired at steps 1 and 2 stay in the cache)")
    assert d > 1e-3


# ----------------------------------------------------------------------------
# item builders
# ----------------------------------------------------------------------------

def _text(tok, ids):
    return tok.decode(ids)


def test_f6_dependent_edit_items(mw):
    from kvreuse.data_f import F1_FAMILIES, load_f1

    tok = mw.tokenizer
    items = load_f1(tok, n_per_family=4, max_par=5)
    assert [it["meta"]["family"] for it in items] == [f for _ in range(4) for f in F1_FAMILIES]
    assert items == load_f1(tok, n_per_family=4, max_par=5), "deterministic"
    assert [it["meta"]["id"] for it in load_f1(tok, n_per_family=2, max_par=5)] == [it["meta"]["id"] for it in items[:6]]
    dirs, gaps = set(), set()
    for it in items:
        m = it["meta"]
        old, new, post = _text(tok, it["b_old"]), _text(tok, it["b_new"]), _text(tok, [t for c in it["post"] for t in c])
        pre, q = _text(tok, it["pre"]), _text(tok, it["suffix"])
        assert it["b_old"] != it["b_new"] and m["value_old"] != m["value_new"]
        nv = lambda v: normalize_answer(v)
        rest = normalize_answer(pre + post + q)
        if m["family"] == "alias":
            # the note names the referent; each shelf number sits once, in its own passage
            assert m["alias"] in old and m["alias"] in new and m["alias"] in q and m["alias"] in post
            assert m["entity_old"] in old and m["entity_new"] in new and m["entity_old"] != m["entity_new"]
            assert post.count(m["value_old"]) == 1 and post.count(m["value_new"]) == 1
            assert m["value_old"] not in old + new + q and m["value_new"] not in old + new + q
        elif m["family"] == "unit":
            # one invoice, two amounts in the passage; the note says which currency counts
            assert {m["value_old"], m["value_new"]} == {m["euros"], m["dollars"]}
            assert f"{m['euros']} euros" in post and f"{m['dollars']} dollars" in post
            assert m["company"] in post and m["company"] in q and m["value_new"] not in old + new + q
            u_old, u_new = m["direction"].split("->")
            assert u_old in old and u_new in new and u_old not in new and m[u_new] == m["value_new"]
            dirs.add(m["direction"])
        else:
            # the name is ONLY in the edited early passage; a later passage refers back to it
            assert m["value_old"] in old and m["value_new"] in new
            assert nv(m["value_old"]) not in rest and nv(m["value_new"]) not in rest
            assert not set(m["value_old"].split()) & set(m["value_new"].split())
            assert "named in the staff note above" in post and m["city"] in post and m["city"] in q
            assert it["pre"][: len(it["prefix"])] == it["prefix"]
            gaps.add(m["passages_between"])
            log = tok.decode(it["post"][m["passages_between"]])
            assert log.startswith("Travel log") and m["direction"] == f"gap {m['passages_between']}"
        for a, b in m["dep_spans"]:
            assert 0 <= a < b <= sum(len(c) for c in it["post"])
        from kvreuse.methods import leak_label
        assert leak_label(m["value_new"], m["value_new"], m["value_old"]) == "new"
        assert leak_label(f"{m['value_old']} and {m['value_new']}", m["value_new"], m["value_old"]) == "both"
    assert dirs == {"euros->dollars", "dollars->euros"} and gaps == {0, 1, 3}
    rule = load_f1(tok, n_per_family=2, max_par=5, families=["rule"])      # optional threshold family
    for it in rule:
        m, old, new = it["meta"], _text(tok, it["b_old"]), _text(tok, it["b_new"])
        assert m["threshold_low"] < m["amount"] < m["threshold_high"]
        assert (m["value_new"] == "large") == (f"above {m['threshold_low']} dollars" in new)
        assert (f"above {m['threshold_low']} dollars" in old) != (f"above {m['threshold_low']} dollars" in new)
    assert {it["meta"]["direction"] for it in rule} == {"large->small", "small->large"}
    print(f"\n[F6] {len(items)} items; context tokens "
          f"{sorted(len(it['pre']) + sum(len(c) for c in it['post']) for it in items)}")
    it = items[0]
    print("[F6] alias example:\n" + _text(tok, it["b_old"]) + _text(tok, it["b_new"]) + "..."
          + _text(tok, it["post"][-1]) + _text(tok, it["suffix"])[-160:])


def test_f7_size_position_sweep_items(mw):
    from kvreuse.data_f import F2_CONDITIONS, load_f2
    from kvreuse.data_new import load_c1

    tok = mw.tokenizer
    items = load_f2(tok, n_per=2, max_ctx=600)
    assert len(items) == 2 * 2 * len(F2_CONDITIONS) == 24
    c1 = {it["meta"]["id"]: it for it in load_c1(tok, n_per=2, max_ctx=600)}
    by = {}
    for it in items:
        m = it["meta"]
        by.setdefault((m["dataset"], m["id"]), {})[m["condition"]] = it
        flat = [t for c in it["post"] for t in c]
        orig = [t for c in c1[m["id"]]["chunks"] for t in c]
        size, pos = m["size"], m["position"]
        assert it["b_old"] != it["b_new"]
        if pos == "front":
            assert flat == orig, "front: every passage follows the edit"
            assert m["exact_passage_tokens"] == 0
        else:
            k = m["exact_passage_tokens"]
            assert 0 < k < len(orig) and it["pre"][-k:] == orig[:k] and flat == orig[k:]
            assert abs(k - len(orig) / 2) <= max(len(c) for c in c1[m["id"]]["chunks"])
        if size == 30:
            assert len(it["b_old"]) < 60 and len(it["b_new"]) < 60
        else:
            assert abs(len(it["b_old"]) - size) <= 12 and abs(len(it["b_new"]) - size) <= 12
            for blk in (it["b_old"], it["b_new"]):
                t = normalize_answer(tok.decode(blk))
                assert m["yes_no"] or not m["blocks_clean"] or not any(
                    contains_words(t, normalize_answer(a)) for a in m["answers"])
        assert it["suffix"] == c1[m["id"]]["suffix"]
    for conds in by.values():
        assert set(conds) == set(F2_CONDITIONS)
        f30 = conds["front30"]
        one = c1[f30["meta"]["id"]]
        # front30 IS the C1 item: same prefix, same two headers
        assert f30["pre"] == one["prefix"] and f30["b_old"] == one["h_old"] and f30["b_new"] == one["h_new"]
    print("\n[F7] block tokens old/new per condition: "
          + ", ".join(f"{c} {len(v['b_old'])}/{len(v['b_new'])}" for c, v in next(iter(by.values())).items()))


def test_f8_chain_items(mw):
    from kvreuse.data_f import F3_DEPTHS, load_f3
    from kvreuse.data_new import load_c1

    tok = mw.tokenizer
    items = load_f3(tok, n_per=2, max_ctx=600)
    c1 = {it["meta"]["id"]: it for it in load_c1(tok, n_per=2, max_ctx=600)}
    assert F3_DEPTHS == (1, 3, 6) and len(items) == 4
    for it in items:
        hs = it["headers"]
        assert len(hs) == 7 and all(hs[i] != hs[i + 1] for i in range(6))
        one = c1[it["meta"]["id"]]
        assert hs[0] == one["h_old"] and hs[1] == one["h_new"] and it["chunks"] == one["chunks"]
