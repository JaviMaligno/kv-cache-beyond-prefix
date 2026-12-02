"""Gate test of Experiment E: the interaction that pairwise K/V deltas leave out.

For a triple (A, B, D) after one instruction prefix, D's K/V are collected from forward
passes that differ only in which predecessors are present:

    F_0   [prefix]       [D]         F_A   [prefix][A]   [D]
    F_B   [prefix]   [B] [D]         F_AB  [prefix][A][B][D]      F_BA  [prefix][B][A][D]

With RESERVED positions (default) A sits at P.., B right after A and D after both in
every arm, whatever is present; an absent passage is not in the cache at all, so it is
in no attention numerator and no denominator. With PACKED positions F_0, F_A and F_B
are encoded the way a pair store would hold them (D right after what precedes it).

    I = F_AB - F_A - F_B + F_0

is exactly the error of the pairwise sum under these interventions. ``F_AB - F_BA``,
halved, bounds from below the worse-order error of any estimator that returns one
estimate for both orders. Keys are compared in D's local RoPE frame (rotated back by
D's start position), so arms that place D elsewhere stay comparable.

Checked against HF's own forward with explicit position_ids in
``tests/test_e_composition.py`` (G1, G2, O7).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .core import KV, ModelWrap, forward_tokens, rerotate_kv
from .methods import AttnProbe, layer_mass, odds_weights


def upper_layers(n_layers: int):
    """The layers reported one by one: the top third (24-35 of 36)."""
    return list(range(round(2 * n_layers / 3), n_layers))


@dataclass
class GateArm:
    kv: KV                 # D's rows; keys in D's local RoPE frame
    mass: torch.Tensor     # [L, H, n_D, n_predecessors]: attention mass of D's rows on each predecessor
    pos: int               # RoPE position of D's first token in this arm


def arm_segments(P: int, a, b, d, packed: bool = False) -> dict:
    """arm -> [(tokens, RoPE start position), ...] in slot order; D is always last."""
    nA, nB = len(a), len(b)
    if packed:
        return {"0": [(d, P)], "A": [(a, P), (d, P + nA)], "B": [(b, P), (d, P + nB)]}
    pA, pB, pD = P, P + nA, P + nA + nB
    return {"0": [(d, pD)], "A": [(a, pA), (d, pD)], "B": [(b, pB), (d, pD)],
            "AB": [(a, pA), (b, pB), (d, pD)], "BA": [(b, P), (a, P + nB), (d, pD)]}


def encode_arm(mw: ModelWrap, sysc: KV, segs, probe: AttnProbe | None = None):
    """Encode the segments one after the other on top of the prefix cache: each attends
    to the prefix and to the segments before it (and to nothing else), at its own RoPE
    positions. Returns (K/V of the last segment with keys in its local frame, attention
    mass of its rows on each earlier segment [L, H, n, S] or None)."""
    c = sysc.clone(extra_capacity=sum(len(t) for t, _ in segs))
    spans, s = [], sysc.length
    for tokens, pos in segs:
        n = len(tokens)
        forward_tokens(mw, c, torch.arange(s, s + n), torch.tensor(list(tokens)), pos_offset=pos - s,
                       want_logits=False)
        spans.append((s, s + n))
        s += n
    (lo, hi), pos = spans[-1], segs[-1][1]
    mass = None
    if probe is not None:
        mass = probe.mass(c, torch.arange(lo, hi), torch.arange(pos, pos + hi - lo), spans[:-1])
    return rerotate_kv(mw, c.slice(lo, hi), -pos), mass


def gate_arms(mw: ModelWrap, sysc: KV, a, b, d, packed: bool = False) -> dict:
    out = {}
    with AttnProbe(mw) as probe:
        for name, segs in arm_segments(sysc.length, a, b, d, packed).items():
            kv, mass = encode_arm(mw, sysc, segs, probe)
            out[name] = GateArm(kv, mass, segs[-1][1])
    return out


def _sq(x) -> float:
    return float(x.float().pow(2).sum())


def _numbers(arms: dict, truth: dict, L: int, n: int, ref: dict | None = None):
    """Per layer, for K and V: squared Frobenius norms over D's rows of the error of
    each estimate built from ``arms`` (F_0, F_A, F_B) against ``truth`` (F_AB, and F_BA
    when present). ``ref`` (the reserved-position arms): adds the placement terms."""
    mA = arms["A"].mass[..., 0].mean(1)        # [L, n] head mean
    mB = arms["B"].mass[..., 0].mean(1)
    w = {md: odds_weights(torch.stack([layer_mass(mA, md), layer_mass(mB, md)])) for md in ("cum", "same")}
    wide = lambda x: x[None, None, :, None]
    out = {}
    for x in ("k", "v"):
        names = ["true", "base", "sum", "mean", "odds", "odds_same", "pA", "pB"]
        if "BA" in truth:
            names += ["swap", "ba_base", "ba_sum", "ba_mean", "ba_odds"]
        if ref is not None:
            names += ["place0", "placeA", "placeB"]
        r = {k: [0.0] * L for k in names}
        for l in range(L):
            g = lambda arm: getattr(arm.kv, x)[l][:, :, :n].float()
            F0, FA, FB, FAB = g(arms["0"]), g(arms["A"]), g(arms["B"]), g(truth["AB"])
            dA, dB = FA - F0, FB - F0
            est = {"base": F0, "sum": F0 + dA + dB, "mean": F0 + 0.5 * (dA + dB),
                   "odds": F0 + wide(w["cum"][0, l]) * dA + wide(w["cum"][1, l]) * dB,
                   "odds_same": F0 + wide(w["same"][0, l]) * dA + wide(w["same"][1, l]) * dB,
                   "pA": FA, "pB": FB}
            r["true"][l] = _sq(FAB)
            for k, e in est.items():
                r[k][l] = _sq(FAB - e)
            if "BA" in truth:
                FBA = g(truth["BA"])
                r["swap"][l] = _sq(FAB - FBA) / 4
                for k in ("base", "sum", "mean", "odds"):
                    r["ba_" + k][l] = _sq(FBA - est[k])
            if ref is not None:
                for k in ("0", "A", "B"):
                    r["place" + k][l] = _sq(g(arms[k]) - g(ref[k]))
        out[x] = r
    return out


def _oracle(num: dict) -> str:
    """The single parent with the smaller value error, summed over layers relative to
    the true value norm (chosen WITH the truth, as ``oracle1`` in ``additive_kv``)."""
    v = num["v"]
    tot = lambda k: sum(e / max(t, 1e-30) for e, t in zip(v[k], v["true"]))
    return "A" if tot("pA") <= tot("pB") else "B"


def gate_triple(mw: ModelWrap, sysc: KV, a, b, d, packed: bool = False, return_arms: bool = False) -> dict:
    """All numbers of one triple. ``fixed``: reserved positions (five passes).
    ``packed`` (optional, three more passes): F_0, F_A, F_B at packed positions against
    the same truth F_AB (which is packed by nature)."""
    L, n = mw.n_layers, len(d)
    fixed = gate_arms(mw, sysc, a, b, d)
    truth = {"AB": fixed["AB"], "BA": fixed["BA"]}
    num = _numbers(fixed, truth, L, n)
    lay = lambda arm: [float(x) for x in arm.mass[..., 0].mean(dim=(1, 2))]
    out = {"n_layers": L, "fixed": num, "packed": None, "oracle_parent": _oracle(num),
           "oracle_parent_packed": None, "mass": {"A": lay(fixed["A"]), "B": lay(fixed["B"])}}
    parms = None
    if packed:
        parms = gate_arms(mw, sysc, a, b, d, packed=True)
        out["packed"] = _numbers(parms, {"AB": fixed["AB"]}, L, n, ref=fixed)
        out["oracle_parent_packed"] = _oracle(out["packed"])
    if return_arms:
        out["arms"] = {"fixed": fixed, "packed": parms}
    return out
