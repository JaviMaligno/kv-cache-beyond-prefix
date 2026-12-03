"""Exactness tests for the 2026-12-02 extension of Experiment E: the odds-normalised
sum (``add_odds``), the attention-mass probe it needs, the gate test (four forward
passes with reserved positions), the pair store of the dynamic few-shot case, and the
analysis helpers. Written BEFORE the implementation. Qwen2.5-0.5B-Instruct, CPU, fp32.

Run with ``uv run pytest -s tests/test_e_composition.py`` to see the printed numbers.

What each check can catch:
* O1-O3 (no model): the weight formula on a synthetic single attention. O1 is the
  counterexample given by an external design review (D reads 0 alone, 1/2 with A, 1/2 with B, 2/3 with
  both; the plain sum predicts 1). O2: exact for ANY logits, values and subset of
  sources, per query token; one source gives weight 1. O3: the m -> 0 and m -> 1 limits.
* O4: the probe (forward hooks on q_proj, no change to ``core``) against the
  attention-mass statistic that ``core.forward_tokens`` computes itself.
* O5: with ONE predecessor add_odds is base + delta (w = 1), hence the true K/V.
* O6: four passages, the last chunk rebuilt from HF's own pair forwards and the
  literal weight formula; top-2 by odds is the argsort of the masses.
* O7: on the REAL model the formula is exact where it must be: per head, on the
  attention output of layer 0 in the gate's fixed-position arms (queries, keys and
  values are context-free there), and the plain sum is not.
* G1: every gate arm against HF's own forward with explicit ``position_ids`` (an absent
  passage is simply not in HF's input, so it cannot be in any denominator).
* G2: the numbers the gate reports are the norms of the tensors it claims.
* S1: the pair store: a hit returns the same K/V as a fresh encode, also when the
  pair sits at other positions and in another order.
* L1, A1, A2 (no model beyond the tokenizer): loaders and analysis helpers.
"""

import itertools
import os

import pytest
import torch

from kvreuse import gate as G
from kvreuse import methods as M
from kvreuse.arms import Encodings, prepare_context
from kvreuse.core import KV, Stats, forward_tokens, load_model, rerotate
from kvreuse.prompts import QA_HEAD, QA_TAIL, build_parts

MODEL = os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

P1 = ("Passage 1:\nGates v. Collier\nGates v. Collier was a case decided in federal court in 1972 "
      "that ended the trusty system at Mississippi State Penitentiary and the abuse of inmates.\n")
P2 = ("Passage 2:\nMiller v. California\nMiller v. California was a landmark decision of the US "
      "Supreme Court in 1973 that redefined its definition of obscenity.\n")
P3 = ("Passage 3:\nRoe v. Wade\nRoe v. Wade was a decision of the US Supreme Court in 1973 on "
      "the constitutional right to abortion.\n")
P4 = ("Passage 4:\nBrown v. Board of Education\nBrown v. Board of Education was a 1954 decision of the US "
      "Supreme Court that ruled racial segregation in public schools unconstitutional.\n")
Q = QA_TAIL.format(q="Which case was decided first, Miller v. California or Gates v. Collier?")


@pytest.fixture(scope="module")
def mw():
    torch.manual_seed(0)
    return load_model(MODEL, device="cpu", dtype="float32")


def _parts(mw, chunks):
    return build_parts(mw.tokenizer, QA_HEAD, chunks, Q)


def _max_kv_diff(a: KV, b: KV, lo, hi):
    return max(max((a.k[l][:, :, lo:hi] - b.k[l][:, :, lo:hi]).abs().max().item(),
                   (a.v[l][:, :, lo:hi] - b.v[l][:, :, lo:hi]).abs().max().item()) for l in range(len(a.k)))


def _hf_kv_at(mw, ids, positions) -> KV:
    """K/V from HF's own forward with explicit (possibly gapped) position_ids."""
    with torch.no_grad():
        pkv = mw.model(torch.tensor([ids]), position_ids=torch.tensor([positions]), use_cache=True).past_key_values
    return KV([pkv[l][0].clone() for l in range(mw.n_layers)], [pkv[l][1].clone() for l in range(mw.n_layers)],
              len(ids))


# ----------------------------------------------------------------------------
# O1-O3: the weight formula on a synthetic single attention (no model)
# ----------------------------------------------------------------------------

def _read(own_logits, own_vals, sources, subset):
    """One attention head. Query rows read their own keys (logits [Q, n0], values
    [n0, d]) plus the keys of the sources in ``subset`` (each (logits [Q, n], values
    [n, d])). Returns (output [Q, d], mass on each source of ``subset`` [len, Q])."""
    lg = [own_logits] + [sources[j][0] for j in subset]
    vals = [own_vals] + [sources[j][1] for j in subset]
    p = torch.softmax(torch.cat(lg, 1), 1)
    out = p @ torch.cat(vals, 0)
    edges = list(itertools.accumulate([x.shape[1] for x in lg]))
    mass = [p[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])]
    return out, mass


def test_o1_toy_case_gives_two_thirds():
    z = lambda *v: torch.tensor([list(v)], dtype=torch.float64)
    own_l, own_v = z(0.0), z(0.0).T                       # D's local value 0
    src = {"A": (z(0.0), z(1.0).T), "B": (z(0.0), z(1.0).T)}   # equal score, value 1
    base, _ = _read(own_l, own_v, src, [])
    fa, (ma,) = _read(own_l, own_v, src, ["A"])
    fb, (mb,) = _read(own_l, own_v, src, ["B"])
    fab, _ = _read(own_l, own_v, src, ["A", "B"])
    assert (float(base), float(fa), float(fb)) == (0.0, 0.5, 0.5)
    assert abs(float(fab) - 2 / 3) < 1e-15
    plain = base + (fa - base) + (fb - base)
    assert float(plain) == 1.0                              # the plain sum of deltas overshoots
    w = M.odds_weights(torch.stack([ma, mb]))
    assert torch.allclose(w, torch.full_like(w, 2 / 3), atol=1e-12)
    odds = M.compose_odds(base, [fa - base, fb - base], [ma, mb])
    assert abs(float(odds) - 2 / 3) < 1e-12
    print(f"\n[O1] one head: D alone {float(base)}, with A {float(fa)}, with B {float(fb)}, with both "
          f"{float(fab):.6f}; plain sum {float(plain)}, odds-normalised sum {float(odds):.6f}")


def test_o2_exact_for_any_single_attention():
    g = torch.Generator().manual_seed(0)
    Qn, d = 6, 8
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    own_l, own_v = 2 * r(Qn, 5), r(5, d)
    src = {j: (2 * r(Qn, n), r(n, d)) for j, n in enumerate((3, 7, 4, 5))}
    base, _ = _read(own_l, own_v, src, [])
    single = {j: _read(own_l, own_v, src, [j]) for j in src}
    worst, worst_plain = 0.0, 0.0
    for size in (1, 2, 3, 4):
        for S in itertools.combinations(src, size):
            true, _ = _read(own_l, own_v, src, list(S))
            deltas = [single[j][0] - base for j in S]
            masses = [single[j][1][0] for j in S]
            est = M.compose_odds(base, deltas, masses)
            worst = max(worst, float((est - true).abs().max()))
            if size == 1:   # one predecessor: weight exactly 1 up to rounding
                assert torch.allclose(M.odds_weights(torch.stack(masses)), torch.ones(1, Qn, dtype=torch.float64),
                                      atol=1e-12)
            else:
                worst_plain = max(worst_plain, float((base + sum(deltas) - true).abs().max()))
    print(f"\n[O2] random single attention, every subset of 4 sources, {Qn} query rows: max abs error "
          f"odds-normalised {worst:.1e}, plain sum {worst_plain:.2f}")
    assert worst < 1e-10 and worst_plain > 0.1


def test_o3_limits_are_finite():
    m = torch.tensor([[0.0, 0.3], [0.5, 1.0], [0.25, 0.0]], dtype=torch.float64)   # [S=3, 2 rows]
    w = M.odds_weights(m)
    assert torch.isfinite(w).all() and (w > 0).all()
    # m_j -> 0: the weight is 1 / (1 + sum of the odds), not 0/0
    assert abs(float(w[0, 0]) - 1 / (1 + 1.0 + 1 / 3)) < 1e-12
    # a source that takes ALL the mass alone: composed with it, the others vanish and its weight -> 1
    assert abs(float(w[1, 1]) - 1.0) < 1e-3 and float(w[0, 1]) * 0.3 < 1e-3
    # the literal definition, where it is defined
    o = m[:, 0] / (1 - m[:, 0])
    lit = (o / (1 + o.sum())) / m[:, 0]
    assert torch.allclose(w[1:, 0], lit[1:], atol=1e-12)


# ----------------------------------------------------------------------------
# O4: the probe against core's own attention statistic
# ----------------------------------------------------------------------------

def test_o4_probe_mass_matches_core_stats(mw):
    parts = _parts(mw, [P1, P2])
    enc = Encodings(mw, parts)
    P, n1, n2 = len(parts.prefix), len(parts.chunks[0]), len(parts.chunks[1])
    c = KV.concat([enc.sys_prefix(), enc.shared(0)], extra_capacity=n2)
    slots = torch.arange(P + n1, P + n1 + n2)
    spans = [(0, P), (P, P + n1), (P + n1, P + n1 + n2)]
    layers = list(range(mw.n_layers))
    st = Stats(layers=layers, rows=torch.ones(n2, dtype=torch.bool), spans=spans)
    with M.AttnProbe(mw) as probe:
        forward_tokens(mw, c, slots, torch.tensor(parts.chunks[1]), stats=st, want_logits=False)
        mass = probe.mass(c, slots, slots, spans)           # [L, H, n2, 3]
    assert mass.shape == (mw.n_layers, mw.n_heads, n2, 3)
    assert (mass.sum(-1) - 1).abs().max() < 1e-5            # prefix + predecessor + itself = everything
    worst = max(abs(float(mass[l, :, :, s].mean()) - st.out[l]["span"][s]) for l in layers for s in range(3))
    print(f"\n[O4] attention mass of passage 2 on (prefix, passage 1, itself), probe vs core Stats, all "
          f"{mw.n_layers} layers: max abs diff {worst:.1e}; mass on passage 1, head-mean, by layer: "
          + " ".join(f"{float(mass[l, :, :, 1].mean()):.2f}" for l in layers))
    assert worst < 1e-5


# ----------------------------------------------------------------------------
# O5-O6: add_odds inside additive_kv
# ----------------------------------------------------------------------------

def test_o5_one_predecessor_is_base_plus_delta(mw):
    parts = _parts(mw, [P1, P2, P3])
    enc = Encodings(mw, parts)
    full = prepare_context(mw, parts, enc, "full")
    add = M.additive_kv(mw, parts, enc, true_cache=full.cache)
    tg = M.additive_kv(mw, parts, enc, true_cache=full.cache, gap="true")
    s2, s3, E = parts.starts[1], parts.starts[2], parts.ctx_end
    for v in ("odds", "odds_top2", "odds_same"):
        # chunk 2 has ONE predecessor: w = 1, so odds = base + delta = the plain sum = the true K/V
        assert _max_kv_diff(add.caches[v], add.caches["all"], 0, s3) < 2e-5, v
        assert _max_kv_diff(add.caches[v], full.cache, 0, s3) < 2e-4, v
    assert _max_kv_diff(tg.caches["odds"], full.cache, 0, s3) < 2e-4
    # chunk 3 has two: the weights are below 1, so it differs from the plain sum; top-2 of 2 = all of them
    assert _max_kv_diff(add.caches["odds"], add.caches["all"], s3, E) > 1e-3
    # (two float32 evaluation orders of the same weights: 1.5e-05 on keys of magnitude ~10)
    assert _max_kv_diff(add.caches["odds_top2"], add.caches["odds"], s3, E) < 1e-4
    assert _max_kv_diff(add.caches["odds_same"], add.caches["odds"], s3, E) > 1e-3   # other layer alignment
    L = mw.n_layers
    r = lambda res, v, x: sum(res.resid[v][x]) / L
    assert {"odds", "odds_top2", "odds_same"} <= set(add.resid) and "odds" in tg.resid
    print(f"\n[O5] 3 passages, residual to the true K/V on chunks 2-3, layer mean (K | V): "
          + ", ".join(f"{v} {r(add, v, 'k'):.4f} | {r(add, v, 'v'):.4f}"
                      for v in ("base", "all", "mean", "top1", "odds", "odds_same", "oracle1"))
          + f"; true-gap odds {r(tg, 'odds', 'k'):.4f} | {r(tg, 'odds', 'v'):.4f}")
    m = len(parts.chunks)
    assert all((add.mass[i][j] is None) == (j >= i) for i in range(m) for j in range(m))
    assert all(0 < add.mass[i][j] < 1 for i in range(m) for j in range(i))


def test_o6_four_passages_literal_formula_and_top2(mw):
    parts = _parts(mw, [P1, P2, P3, P4])
    enc = Encodings(mw, parts)
    full = prepare_context(mw, parts, enc, "full")
    store = M.PairStore()
    add = M.additive_kv(mw, parts, enc, true_cache=full.cache, store=store)
    P, E, st, ch, L = len(parts.prefix), parts.ctx_end, parts.starts, parts.chunks, mw.n_layers
    m = len(ch)
    i = m - 1
    n = len(ch[i])
    # top-2 by odds = the two largest mean masses, in order
    for r_ in range(m):
        want = sorted(range(r_), key=lambda j: -add.mass[r_][j])[:2]
        assert add.top_odds[r_] == want, (r_, add.top_odds[r_], add.mass[r_][:r_])
    assert len({round(add.mass[i][j], 7) for j in range(i)}) == i     # no ties: the order is a real check
    assert _max_kv_diff(add.caches["odds_top2"], add.caches["odds"], st[i], E) > 1e-4   # 2 of 3 is not all

    # the last chunk rebuilt from HF's own forwards of [prefix][j][i] and the LITERAL weights
    pre = list(parts.prefix)
    base = _hf_kv_at(mw, pre + ch[i], list(range(P + n)))
    dK, dV, mass = [], [], []
    for j in range(i):
        nj = len(ch[j])
        pr = _hf_kv_at(mw, pre + ch[j] + ch[i], list(range(P + nj + n)))
        dK.append([rerotate(mw, pr.k[l][:, :, P + nj:], -nj) - base.k[l][:, :, P:] for l in range(L)])
        dV.append([pr.v[l][:, :, P + nj:] - base.v[l][:, :, P:] for l in range(L)])
        mass.append(store.mass(ch[i], ch[j]))                # [L, n], head-mean, on j's span
        assert mass[-1].shape == (L, n)

    def rebuild(align):
        worst = 0.0
        for l in range(L):
            if align == "cum":      # K/V of layer l are produced by the attention of layers < l
                ml = [mm[:l].mean(0) if l > 0 else torch.zeros(n) for mm in mass]
            else:                   # the same layer's own mass
                ml = [mm[l] for mm in mass]
            o = [x / (1 - x) for x in ml]
            tot = 1 + sum(o)
            w = [torch.where(x > 0, (oo / tot) / x.clamp_min(1e-30), 1 / tot) for x, oo in zip(ml, o)]
            Kc = base.k[l][:, :, P:] + sum(w[j][None, None, :, None] * dK[j][l] for j in range(i))
            Vc = base.v[l][:, :, P:] + sum(w[j][None, None, :, None] * dV[j][l] for j in range(i))
            v = "odds" if align == "cum" else "odds_same"
            c = add.caches[v]
            worst = max(worst, (c.k[l][:, :, st[i]:E] - rerotate(mw, Kc, st[i] - P)).abs().max().item(),
                        (c.v[l][:, :, st[i]:E] - Vc).abs().max().item())
        return worst

    wc, ws = rebuild("cum"), rebuild("same")
    print(f"\n[O6] chunk {m} of {m} rebuilt from HF pair forwards + the literal weight formula: max abs diff "
          f"odds {wc:.1e}, odds_same {ws:.1e}; mean mass on predecessors {[round(x, 3) for x in add.mass[i][:i]]}, "
          f"top-2 by odds {add.top_odds[i]}, top-2 by content score {add.top[i]}")
    assert wc < 3e-4 and ws < 3e-4


# ----------------------------------------------------------------------------
# O7, G1, G2: the gate test
# ----------------------------------------------------------------------------

def _triple(mw):
    t = mw.tokenizer
    e = lambda s: t(s, add_special_tokens=False)["input_ids"]
    return e(P1), e(P2), e(P3)


def test_o7_layer0_attention_output_per_head_is_exact(mw):
    a, b, d = _triple(mw)
    parts = _parts(mw, [P1])
    sysc = Encodings(mw, parts).sys_prefix()
    P, H, hd = sysc.length, mw.n_heads, mw.head_dim
    segs = G.arm_segments(P, a, b, d)
    got = {}
    hook = mw.model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(
        lambda mod, inp: got.__setitem__("o", inp[0][0].detach().clone()))
    out, mass = {}, {}
    try:
        with M.AttnProbe(mw) as probe:
            for name in ("0", "A", "B", "AB"):
                _, mm = G.encode_arm(mw, sysc, segs[name], probe)
                out[name] = got["o"].view(len(d), H, hd).transpose(0, 1)       # [H, n, hd], D's rows
                mass[name] = mm
    finally:
        hook.remove()
    mA, mB = mass["A"][0, :, :, 0], mass["B"][0, :, :, 0]                       # layer 0, per head [H, n]
    dA, dB = out["A"] - out["0"], out["B"] - out["0"]
    est = M.compose_odds(out["0"], [dA, dB], [mA, mB])
    plain = out["0"] + dA + dB
    scale = float(out["AB"].abs().max())
    # float32 limit, not a property of the formula: a head that puts all but < 1e-4 of its mass on a
    # predecessor leaves 1 - m with no significant digits (one head of 14 does that on a few tokens here).
    # Those (head, token) entries are excluded and counted. The arms use the HEAD-MEAN mass, which never
    # gets there.
    ok = (mA < 1 - 1e-4) & (mB < 1 - 1e-4)                                      # [H, n]
    e_odds = float((est - out["AB"]).abs().amax(-1)[ok].max()) / scale
    e_plain = float((plain - out["AB"]).abs().amax(-1)[ok].max()) / scale
    print(f"\n[O7] layer-0 attention output of D per head, D after A and B at reserved positions: max abs "
          f"error / max abs value: odds-normalised {e_odds:.1e}, plain sum {e_plain:.2e}; mass on A "
          f"{float(mA.mean()):.3f}, on B {float(mB.mean()):.3f} (head and token mean); "
          f"{int((~ok).sum())} of {ok.numel()} (head, token) entries excluded (mass > 1 - 1e-4)")
    assert e_odds < 1e-4 and e_plain > 100 * e_odds and float((~ok).float().mean()) < 0.05


def test_g1_gate_arms_against_hf_with_position_ids(mw):
    a, b, d = _triple(mw)
    parts = _parts(mw, [P1])
    sysc = Encodings(mw, parts).sys_prefix()
    pre = list(parts.prefix)
    P, nA, nB, nD = len(pre), len(a), len(b), len(d)
    r = lambda lo, n: list(range(lo, lo + n))
    pD = P + nA + nB
    want = {  # arm -> (HF input ids, HF position ids, position of D): an absent passage is NOT in HF's input
        "0": (pre + d, r(0, P) + r(pD, nD), pD),
        "A": (pre + a + d, r(0, P) + r(P, nA) + r(pD, nD), pD),
        "B": (pre + b + d, r(0, P) + r(P + nA, nB) + r(pD, nD), pD),
        "AB": (pre + a + b + d, r(0, pD + nD), pD),
        "BA": (pre + b + a + d, r(0, pD + nD), pD),
    }
    wantp = {
        "0": (pre + d, r(0, P + nD), P),
        "A": (pre + a + d, r(0, P + nA + nD), P + nA),
        "B": (pre + b + d, r(0, P + nB + nD), P + nB),
    }
    worst = {}
    for packed, table in ((False, want), (True, wantp)):
        arms = G.gate_arms(mw, sysc, a, b, d, packed=packed)
        assert set(arms) == set(table)
        for name, (ids, pos, p_d) in table.items():
            hf = _hf_kv_at(mw, ids, pos)
            kv = arms[name].kv
            assert kv.length == nD and arms[name].pos == p_d
            s = len(ids) - nD
            dk = max((kv.k[l][:, :, :nD] - rerotate(mw, hf.k[l][:, :, s:], -p_d)).abs().max().item()
                     for l in range(mw.n_layers))                    # keys in D's local frame
            dv = max((kv.v[l][:, :, :nD] - hf.v[l][:, :, s:]).abs().max().item() for l in range(mw.n_layers))
            worst[("packed " if packed else "") + name] = max(dk, dv)
    print("\n[G1] gate arms vs HF's own forward (explicit position_ids, absent passages not in the input), "
          "max abs K/V diff of D's rows: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    assert all(v < 3e-4 for v in worst.values())


def test_g2_gate_numbers_are_the_norms_they_claim(mw):
    a, b, d = _triple(mw)
    parts = _parts(mw, [P1])
    sysc = Encodings(mw, parts).sys_prefix()
    L = mw.n_layers
    res = G.gate_triple(mw, sysc, a, b, d, packed=True, return_arms=True)
    arms, parms = res["arms"]["fixed"], res["arms"]["packed"]
    sq = lambda x: float(x.float().pow(2).sum())
    n = len(d)
    for x in ("k", "v"):
        T = {name: [getattr(arm.kv, x)[l][:, :, :n] for l in range(L)] for name, arm in arms.items()}
        Tp = {name: [getattr(arm.kv, x)[l][:, :, :n] for l in range(L)] for name, arm in parms.items()}
        f, p = res["fixed"][x], res["packed"][x]
        for l in range(L):
            F0, FA, FB, FAB, FBA = (T[k][l] for k in ("0", "A", "B", "AB", "BA"))
            ref = {"true": sq(FAB), "base": sq(FAB - F0), "sum": sq(FAB - FA - FB + F0), "pA": sq(FAB - FA),
                   "pB": sq(FAB - FB), "mean": sq(FAB - F0 - 0.5 * (FA - F0) - 0.5 * (FB - F0)),
                   "swap": sq(FAB - FBA) / 4, "ba_base": sq(FBA - F0), "ba_sum": sq(FBA - FA - FB + F0)}
            for k, v in ref.items():
                assert f[k][l] == pytest.approx(v, rel=1e-4, abs=1e-9), (x, k, l)
            # triangle inequality: no single estimate can be within ||F_AB - F_BA|| / 2 of both orders
            for est in ("base", "sum", "mean", "odds"):
                assert max(f[est][l], f["ba_" + est][l]) >= f["swap"][l] * (1 - 1e-6) - 1e-9
            P0, PA, PB = (Tp[k][l] for k in ("0", "A", "B"))
            refp = {"true": sq(FAB), "base": sq(FAB - P0), "sum": sq(FAB - PA - PB + P0),
                    "place0": sq(P0 - F0), "placeA": sq(PA - FA), "placeB": sq(PB - FB)}
            for k, v in refp.items():
                assert p[k][l] == pytest.approx(v, rel=1e-4, abs=1e-9), (x, k, l)
        # layer 0 K/V only see the token and its position: every arm is the same there
        assert f["base"][0] < 1e-8 * f["true"][0] and f["sum"][0] < 1e-8 * f["true"][0]
    up = G.upper_layers(L)
    assert up == list(range(round(2 * L / 3), L)) and G.upper_layers(36) == list(range(24, 36))
    agg = lambda d_, k: sum(d_[k][l] for l in up)
    line = lambda d_: ", ".join(f"{k} {(agg(d_, k) / agg(d_, 'base')) ** 0.5:.3f}"
                                for k in ("sum", "mean", "odds", "pA", "pB", "swap") if k in d_)
    print(f"\n[G2] one triple (P3 after P1, P2), layers {up[0]}-{up[-1]} of {L}, ||error|| / ||F_AB - F_0||: "
          f"K: {line(res['fixed']['k'])} | V: {line(res['fixed']['v'])}; packed positions V: "
          f"{line(res['packed']['v'])}")
    assert res["oracle_parent"] in ("A", "B")


# ----------------------------------------------------------------------------
# S1: the pair store of the dynamic few-shot case
# ----------------------------------------------------------------------------

def test_s1_pair_store_hits_are_position_free(mw):
    memo, store = {}, M.PairStore()
    p1 = _parts(mw, [P1, P2, P3])
    cold = M.additive_kv(mw, p1, Encodings(mw, p1, memo=memo), store=store, variants=("top1", "odds"))
    assert cold.n_pairs == 3 and cold.n_pair_hits == 0 and len(store) == 3
    warm = M.additive_kv(mw, p1, Encodings(mw, p1, memo=memo), store=store, variants=("top1", "odds"))
    assert warm.n_pairs == 0 and warm.n_gap == 0 and warm.n_pair_hits == 3
    for v in ("top1", "odds"):
        assert _max_kv_diff(cold.caches[v], warm.caches[v], 0, p1.ctx_end) == 0.0
    # another prompt: P4 first, then P2, P3. The pair (P3 | P2) is in the store although both passages
    # now sit elsewhere; the result must equal a store-less computation of the new prompt.
    p2 = _parts(mw, [P4, P2, P3])
    mixed = M.additive_kv(mw, p2, Encodings(mw, p2, memo=memo), store=store, variants=("top1", "odds"))
    fresh = M.additive_kv(mw, p2, Encodings(mw, p2), variants=("top1", "odds"))
    assert mixed.n_pair_hits == 1 and mixed.n_pairs == 2 and len(store) == 5
    worst = max(_max_kv_diff(mixed.caches[v], fresh.caches[v], 0, p2.ctx_end) for v in ("top1", "odds"))
    print(f"\n[S1] pair store: warm rerun identical; new order with 1 of 3 pairs from the store vs fresh "
          f"encodes: max abs K/V diff {worst:.1e}; store holds {len(store)} ordered pairs")
    assert worst < 2e-5 and mixed.top == fresh.top and mixed.top_odds == fresh.top_odds


# ----------------------------------------------------------------------------
# L1: loaders (tokenizer only)
# ----------------------------------------------------------------------------

def test_l1_gate_triples_and_dynamic_demos(mw):
    from kvreuse.data_new import jaccard, load_dyn, load_gate

    tok = mw.tokenizer
    tr = load_gate(tok, n=8, max_tok=150)
    assert len(tr) == 8 and [t["kind"] for t in tr].count("dep") == 4
    assert tr == load_gate(tok, n=8, max_tok=150)                      # deterministic
    assert len({tuple(t["prefix"]) for t in tr}) == 1                   # the same instruction prefix
    dep = [t for t in tr if t["kind"] == "dep"]
    ctrl = [t for t in tr if t["kind"] == "ctrl"]
    assert sorted(t["bridge_slot"] for t in dep) == ["A", "A", "B", "B"]
    for t, c in zip(dep, ctrl):
        assert t["D"] == c["D"] and t["id"] == c["id"]                  # same D, unrelated A and B
        assert t["titles"]["D"] == c["titles"]["D"]
        assert not {c["titles"]["A"], c["titles"]["B"]} & set(t["context_titles"])
        assert t["titles"][t["bridge_slot"]] == t["bridge_title"]
    for t in tr:
        assert all(8 <= len(t[x]) <= 150 for x in "ABD") and t["key"].startswith(f"GATE/{t['kind']}/")
    assert len({t["key"] for t in tr}) == 8

    pool, prefix, tests = load_dyn(tok, n_pool=64, n_test=12, k=8)
    assert len(pool) == 64 and len(tests) == 12
    labels = [p["label"] for p in pool]
    assert len(set(labels)) == 6 and max(labels.count(x) for x in set(labels)) <= 11   # class-balanced
    for t in tests:
        for cond in ("random", "nearest"):
            ids = t[cond]
            assert len(ids) == len(set(ids)) == 8 and all(0 <= i < 64 for i in ids)
        sim = [jaccard(t["text"], p["text"]) for p in pool]
        chosen = t["nearest"]
        assert min(sim[i] for i in chosen) >= max(sim[i] for i in range(64) if i not in chosen) - 1e-12
        assert [sim[i] for i in chosen] == sorted(sim[i] for i in chosen)   # most similar next to the question
    assert tests == load_dyn(tok, n_pool=64, n_test=12, k=8)[2]
    assert len({tuple(t["random"]) for t in tests}) > 1
    assert jaccard("What is the capital of France ?", "what is the capital of Peru ?") == pytest.approx(5 / 7)


# ----------------------------------------------------------------------------
# A1-A2: analysis helpers (no model)
# ----------------------------------------------------------------------------

def test_a1_gate_stats_on_synthetic_rows():
    from kvreuse.analyze import gate_stats

    L = 6
    lay = lambda v: [v] * L

    def row(i, kind, scale=1.0):
        d = {"true": lay(100.0 * scale), "base": lay(1.0 * scale), "sum": lay(4.0 * scale),
             "mean": lay(0.64 * scale), "odds": lay(0.25 * scale), "odds_same": lay(0.36 * scale),
             "pA": lay(0.5 * scale), "pB": lay(0.8 * scale), "swap": lay(0.09 * scale),
             "ba_base": lay(1.0 * scale), "ba_sum": lay(4.0 * scale), "ba_mean": lay(0.64 * scale),
             "ba_odds": lay(0.25 * scale)}
        pk = {**{k: d[k] for k in ("true", "base", "sum", "mean", "odds", "odds_same", "pA", "pB")},
              "place0": lay(0.01 * scale), "placeA": lay(0.04 * scale), "placeB": lay(0.04 * scale)}
        return {"key": f"GATE/{kind}/{i}", "exp": "E", "part": "GATE", "kind": kind, "oracle_parent": "A",
                "bridge_slot": "A" if kind == "dep" else None, "n_layers": L,
                "fixed": {"k": d, "v": d}, "packed": {"k": pk, "v": pk} if i < 2 else None}

    rows = [row(i, "dep", 1.0 + i) for i in range(6)] + [row(i, "ctrl", 0.1) for i in range(6)]
    g = gate_stats(rows)
    assert g["n"] == {"dep": 6, "ctrl": 6, "all": 12} and g["upper_layers"] == [4, 5]
    up = g["groups"]["dep"]["fixed"]["v"]["upper"]
    want = {"sum": 2.0, "mean": 0.8, "odds": 0.5, "odds_same": 0.6, "single_oracle": 0.5 ** 0.5, "swap_bound": 0.3}
    for k, v in want.items():   # every triple has the same ratio: the bootstrap CI is degenerate
        e = up["ratios"][k]
        assert e["ratio"] == pytest.approx(v) and e["lo"] == pytest.approx(v) and e["hi"] == pytest.approx(v), k
    # absolute denominator: RMS over triples of ||F_AB - F_0|| on the 2 upper layers; relative to ||F_AB||
    assert up["den_abs"] == pytest.approx((sum(2 * (1.0 + i) for i in range(6)) / 6) ** 0.5)
    assert up["den_rel"] == pytest.approx(0.1)
    assert g["groups"]["ctrl"]["fixed"]["v"]["upper"]["den_abs"] == pytest.approx(0.2 ** 0.5)
    assert set(g["groups"]["dep"]["fixed"]["k"]["by_layer"]) == {"4", "5"}
    pk = g["groups"]["dep"]["packed"]
    assert pk["n"] == 2 and pk["v"]["upper"]["ratios"]["sum"]["ratio"] == pytest.approx(2.0)
    assert pk["v"]["upper"]["ratios"]["place0"]["ratio"] == pytest.approx(0.1)
    # worse of the two orders for a commutative estimate
    assert up["ratios"]["sum_worse_order"]["ratio"] == pytest.approx(2.0)
    v = g["verdict"]
    assert v["sum"] == {"k": False, "v": False} and v["odds"] == {"k": True, "v": True}
    assert v["odds_clearly"] == {"k": True, "v": True} and v["mean_clearly"] == {"k": False, "v": False}


def test_a2_recurrence_of_ordered_pairs():
    from kvreuse.analyze import recurrence

    a = [0, 1, 2, 3]
    r = recurrence([a, a])
    assert r["assemblies"] == 2 and r["pair_uses"] == 12 and r["distinct_ordered"] == 6
    assert r["uses_per_distinct"] == 2.0 and r["hit_rate"] == 0.5 and r["hit_rate_second_half"] == 1.0
    r = recurrence([a, a[::-1]])        # the same passages in reverse order: no ordered pair recurs
    assert r["distinct_ordered"] == 12 and r["distinct_unordered"] == 6 and r["hit_rate"] == 0.0
    r = recurrence([[0, 1, 2], [3, 4, 5], [0, 1, 5]])
    assert r["pair_uses"] == 9 and r["distinct_ordered"] == 8 and r["curve"][-1] == [3, 8]
    assert r["order_free_store"] == 6 * 5      # every ordered pair of the 6 demos seen
