"""Experiment G: two MEASUREMENT probes proposed by an external design review of this
project. Nothing here is a cache method; both ask whether one would be worth
building.

G1  top-k attention maintenance. ``sparse_forward`` runs the model with every attention
    row restricted to its k best keys per head; ``maintenance_sim`` takes the two fresh
    sparse traces of an equal-length edit and counts, layer by layer, the rows whose
    winner sets are PROVABLY unchanged (``certify_layer``), propagating dirtiness
    upward, and checks on the spot that certified rows have the same hidden state.
G2  MLP response reconstruction. y = W_down g(x), g(x) = SiLU(W_gate x) * (W_up x).
    ``fit_basis`` builds, from calibration differences of g, a rank-r basis U, r sampled
    neurons S (pivoted QR) and B = W_down U (U[S])^-1; ``mlp_open_loop`` measures
    y0 + B (g(x)[S] - g0[S]) against the true output on true inputs;
    ``prepare_mlp_arm`` runs the tokens after an edit with live attention and that
    reconstruction in place of the MLP (closed loop).

Checked in ``tests/test_probes.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .arms import Ctx
from .core import KV, ModelWrap, Timer, _repeat_kv, forward_tokens

NEG = float("-inf")


# ----------------------------------------------------------------------------
# G1: top-k attention
# ----------------------------------------------------------------------------

def topk_keep(sc: torch.Tensor, k: int, mask: torch.Tensor) -> torch.Tensor:
    """Winner mask of the sparse rule. ``sc`` [..., n, T] scores, ``mask`` [n, T] the
    causally visible keys. Each row keeps its k largest visible scores; ties at the
    k-th score go to the LOWEST key index; a row with fewer than k visible keys keeps
    all of them."""
    sc = sc.masked_fill(~mask, NEG)
    if k >= sc.shape[-1]:
        return mask.expand_as(sc).clone()
    kth = sc.topk(k, -1).values[..., -1:]
    gt = sc > kth
    eq = (sc == kth) & mask
    need = k - gt.sum(-1, keepdim=True)
    return (gt | (eq & (eq.cumsum(-1, dtype=torch.int32) <= need))) & mask


def winners(sc: torch.Tensor, keep: torch.Tensor, k: int):
    """From masked scores and the winner mask: (kidx [..., n, kk] winner indices, valid
    [..., n, kk] False where a row has fewer winners, kth [..., n] the weakest winner's
    score, -inf for rows whose every visible key is a winner because there are fewer
    than k of them)."""
    kk = min(k, sc.shape[-1])
    kidx = keep.to(torch.float32).topk(kk, -1).indices
    valid = keep.gather(-1, kidx)
    kth = sc.gather(-1, kidx).masked_fill(~valid, float("inf")).min(-1).values
    kth = torch.where(valid.sum(-1) < k, torch.full_like(kth, NEG), kth)
    return kidx, valid, kth


@torch.no_grad()
def sparse_forward(mw: ModelWrap, cache: KV, ids, k=None, on_layer=None, want_logits: bool = True,
                   row_chunk: int = 512):
    """Append the rows ``ids`` at slots cache.length.. with EXPLICIT attention (float32
    scores, softmax, weighted sum of values), every row and head restricted to its top-k
    visible keys (``topk_keep``); ``k=None`` is the dense model (test P1). Returns the
    float32 logits of the last row. ``on_layer(li, info)`` receives, per layer, the
    rows' rotated queries ``q`` [H, n, d], the hidden states leaving the layer ``h_out``
    [n, D] and, with a k, ``kidx``, ``valid`` [H, n, kk] and ``kth`` [H, n]."""
    m = mw.model
    ids = torch.as_tensor(ids, dtype=torch.long, device=mw.device)
    n, s = ids.numel(), cache.length
    T = s + n
    cache.ensure(T)
    slots = torch.arange(s, T, device=mw.device)
    keys = torch.arange(T, device=mw.device)
    n_rep = mw.n_heads // mw.n_kv_heads
    h = m.model.embed_tokens(ids)[None]
    cos, sin = mw.rotary(h, slots[None])
    for li, layer in enumerate(m.model.layers):
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        q = attn.q_proj(x).view(1, -1, mw.n_heads, mw.head_dim).transpose(1, 2)
        kx = attn.k_proj(x).view(1, -1, mw.n_kv_heads, mw.head_dim).transpose(1, 2)
        v = attn.v_proj(x).view(1, -1, mw.n_kv_heads, mw.head_dim).transpose(1, 2)
        if hasattr(attn, "q_norm"):
            q, kx = attn.q_norm(q), attn.k_norm(kx)
        q, kx = mw._apply_rope(q, kx, cos, sin)
        cache.k[li][:, :, s:T] = kx.to(cache.k[li].dtype)
        cache.v[li][:, :, s:T] = v.to(cache.v[li].dtype)
        Kr = _repeat_kv(cache.k[li][:, :, :T], n_rep).float().transpose(-1, -2)
        Vr = _repeat_kv(cache.v[li][:, :, :T], n_rep).float()
        outs, tr = [], []
        for a in range(0, n, row_chunk):
            b = min(n, a + row_chunk)
            mask = keys[None, :] <= slots[a:b, None]
            sc = (torch.matmul(q[:, :, a:b].float(), Kr) * attn.scaling).masked_fill(~mask, NEG)
            if k is not None:
                keep = topk_keep(sc, k, mask)
                if on_layer is not None:
                    tr.append(winners(sc, keep, k))
                sc = sc.masked_fill(~keep, NEG)
            outs.append(torch.matmul(torch.softmax(sc, -1), Vr))
        o = torch.cat(outs, 2).to(h.dtype).transpose(1, 2).reshape(1, n, -1)
        h = h + attn.o_proj(o)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        if on_layer is not None:
            info = {"q": q[0], "h_out": h[0]}
            if k is not None:
                info.update(kidx=torch.cat([t[0] for t in tr], 2)[0], valid=torch.cat([t[1] for t in tr], 2)[0],
                            kth=torch.cat([t[2] for t in tr], 2)[0])
            on_layer(li, info)
    cache.length = T
    if not want_logits:
        return None
    return m.lm_head(m.model.norm(h[:, -1:]))[0, -1].float()


@torch.no_grad()
def sparse_generate(mw: ModelWrap, cache: KV, suffix, k, max_new: int = 32) -> dict:
    """Question prefill + greedy decoding, all under the sparse rule."""
    first = lg = sparse_forward(mw, cache, suffix, k=k)
    nonfinite = not bool(torch.isfinite(lg).all())
    out, tok = [], int(lg.argmax())
    while tok not in mw.eos_ids:
        out.append(tok)
        if len(out) >= max_new:
            break
        lg = sparse_forward(mw, cache, [tok], k=k)
        nonfinite = nonfinite or not bool(torch.isfinite(lg).all())
        tok = int(lg.argmax())
    return {"pred": mw.tokenizer.decode(out, skip_special_tokens=True), "tokens": out, "n_gen": len(out),
            "nonfinite": nonfinite, "first_logits": first}


@torch.no_grad()
def certify_layer(q, K_new, kidx, valid, kth, dirty, scaling: float, n_rep: int, row_chunk: int = 1024) -> dict:
    """The invalidation rule at one layer. Row t = slot t (a prefill from slot 0).

    q      [H, T, d]  OLD rotated queries (a clean row has the same query in the new run)
    K_new  [Hkv, T, d] NEW rotated keys
    kidx, valid [H, T, kk], kth [H, T]: the OLD winners and weakest winning score
    dirty  [T] rows whose input to this layer changed (so their K/V here changed)

    Per (head, row): ``win_dirty`` a winner is a dirty row; ``chall`` a dirty visible key
    now scores >= the weakest winner (a tie counts: conservative); ``head_ok`` = the row
    is clean on input and neither holds: its winners, their scores and their values are
    then identical, so the head's output is."""
    H, T, _ = q.shape
    dirty = dirty.to(q.device)
    win_dirty = (dirty[kidx] & valid).any(-1)
    chall = torch.zeros(H, T, dtype=torch.bool, device=q.device)
    dj = dirty.nonzero().flatten()
    if dj.numel():
        Kd = _repeat_kv(K_new[None][:, :, dj], n_rep)[0].float().transpose(-1, -2)      # [H, d, nd]
        rows = torch.arange(T, device=q.device)
        for a in range(0, T, row_chunk):
            b = min(T, a + row_chunk)
            s = torch.matmul(q[:, a:b].float(), Kd) * scaling
            vis = dj[None, :] <= rows[a:b, None]
            chall[:, a:b] = ((s >= kth[:, a:b, None]) & vis[None]).any(-1)
    return {"head_ok": ~win_dirty & ~chall & ~dirty[None], "win_dirty": win_dirty, "chall": chall}


@torch.no_grad()
def maintenance_sim(mw: ModelWrap, ids_old, ids_new, k: int, return_cache: bool = False) -> dict:
    """Simulate top-k maintenance for an equal-length edit from the two FRESH sparse
    prefills (the first step of the proposed test). ``ids_*``: the whole context, from slot 0.

    Layer 0: the changed tokens are dirty. At each layer ``certify_layer`` decides which
    rows are certified (every head ok); the others are dirty from the next layer on.
    Suffix = the unchanged tokens after the first changed one. Returned per layer:
    ``head_ok`` share of (suffix token, head) pairs certified, ``head_ok_clean`` the same
    among suffix rows with a clean input, ``row_clean`` share of suffix rows certified,
    the reason a suffix row is lost (``lost_input`` it arrived dirty, ``lost_winner`` a
    winner was dirty, ``lost_challenger`` only a new entrant), and the soundness check
    ``verify_max_diff`` = max |h_new - h_old| over certified rows (must be ~0) next to
    ``dirty_max_diff`` over the others. ``work_saved`` = mean over layers of row_clean
    (1.0 when nothing changed)."""
    assert len(ids_old) == len(ids_new), "equal token count only (the proposal falls back to fresh prefill otherwise)"
    T, L = len(ids_new), mw.n_layers
    n_rep = mw.n_heads // mw.n_kv_heads
    changed = torch.tensor([a != b for a, b in zip(ids_old, ids_new)], device=mw.device)
    first = int(changed.nonzero()[0]) if bool(changed.any()) else T
    suffix = (torch.arange(T, device=mw.device) > first) & ~changed
    n_suf = int(suffix.sum())
    trace = []
    cpu = lambda d: {key: val.cpu() for key, val in d.items()}
    old = KV.empty(mw, T)
    sparse_forward(mw, old, ids_old, k=k, on_layer=lambda li, info: trace.append(cpu(info)), want_logits=False)
    del old
    out = {key: [] for key in ("head_ok", "head_ok_clean", "row_clean", "lost_input", "lost_winner",
                               "lost_challenger", "verify_max_diff", "dirty_max_diff")}
    state = {"dirty": changed.clone(), "prefix_dirty": 0}
    new = KV.empty(mw, T)

    def on_layer(li, info):
        t = {key: val.to(mw.device) for key, val in trace[li].items()}
        trace[li] = None
        dirty = state["dirty"]
        scaling = float(mw.model.model.layers[li].self_attn.scaling)
        c = certify_layer(t["q"], new.k[li][0, :, :T], t["kidx"], t["valid"], t["kth"], dirty, scaling, n_rep)
        row_ok = c["head_ok"].all(0)
        diff = (info["h_out"].float() - t["h_out"].float()).abs().max(-1).values
        out["verify_max_diff"].append(float(diff[row_ok].max()) if bool(row_ok.any()) else 0.0)
        out["dirty_max_diff"].append(float(diff[~row_ok].max()) if bool((~row_ok).any()) else 0.0)
        state["prefix_dirty"] += int((~row_ok[:first]).sum())
        if n_suf:
            clean_in = suffix & ~dirty
            win = c["win_dirty"].any(0)
            out["head_ok"].append(float(c["head_ok"][:, suffix].float().mean()))
            out["head_ok_clean"].append(float(c["head_ok"][:, clean_in].float().mean()) if bool(clean_in.any())
                                        else 0.0)
            out["row_clean"].append(float(row_ok[suffix].float().mean()))
            out["lost_input"].append(int((suffix & dirty).sum()))
            out["lost_winner"].append(int((clean_in & win).sum()))
            out["lost_challenger"].append(int((clean_in & ~win & c["chall"].any(0)).sum()))
        else:
            for key in ("head_ok", "head_ok_clean", "row_clean"):
                out[key].append(1.0)
            for key in ("lost_input", "lost_winner", "lost_challenger"):
                out[key].append(0)
        state["dirty"] = dirty | ~row_ok

    sparse_forward(mw, new, ids_new, k=k, on_layer=on_layer, want_logits=False)
    out.update({"k": k, "T": T, "first_changed": first, "n_changed": int(changed.sum()), "n_suffix": n_suf,
                "prefix_rows_dirty": state["prefix_dirty"], "work_saved": sum(out["row_clean"]) / L})
    if return_cache:
        out["_cache"] = new
    return out


# ----------------------------------------------------------------------------
# G2: MLP response reconstruction
# ----------------------------------------------------------------------------

def mlp_g(mlp, x):
    """The hidden activation the down-projection reads: SiLU(W_gate x) * (W_up x)."""
    return mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)


def mlp_g_thin(mlp, x, S):
    """The same on the sampled neurons ``S`` only: 2 |S| D multiply-adds per token."""
    S = S.to(x.device)
    b = lambda lin: None if lin.bias is None else lin.bias[S]
    return mlp.act_fn(F.linear(x, mlp.gate_proj.weight[S], b(mlp.gate_proj))) * F.linear(
        x, mlp.up_proj.weight[S], b(mlp.up_proj))


class MlpTap:
    """Hooks on every layer's MLP: ``fn(li, x, g, y)`` gets its input, hidden activation
    and output; a tensor returned by ``fn`` REPLACES the output (closed loop)."""

    def __init__(self, mw: ModelWrap, fn):
        self.mw, self.fn, self._g, self._h = mw, fn, {}, []

    def __enter__(self):
        for li, layer in enumerate(self.mw.model.model.layers):
            self._h.append(layer.mlp.down_proj.register_forward_hook(
                lambda mod, inp, out, li=li: self._g.__setitem__(li, inp[0])))
            self._h.append(layer.mlp.register_forward_hook(
                lambda mod, inp, out, li=li: self.fn(li, inp[0], self._g.pop(li), out)))
        return self

    def __exit__(self, *a):
        for h in self._h:
            h.remove()
        self._h, self._g = [], {}


@dataclass
class Basis:
    S: torch.Tensor        # [r_eff] sampled neuron indices
    B: torch.Tensor        # [D, r_eff]  W_down U (U[S])^-1
    Q: torch.Tensor        # [D, r_eff]  orthonormal basis of the column space of W_down U (oracle fit)
    r_eff: int             # min(requested rank, numerical rank of the calibration differences)
    cond: float            # condition number of U[S]
    energy: float          # share of the calibration differences' squared norm inside the basis


def fit_basis(dG: torch.Tensor, W_down: torch.Tensor, ranks=(64, 128)) -> dict:
    """``dG`` [N, I]: calibration differences of g (rows = sampled tokens). Per rank r:
    U = top-r right singular vectors (via the N x N Gram matrix, float64), S = the first
    r pivots of a column-pivoted QR of U^T (discrete empirical interpolation points),
    B = W_down U (U[S])^-1. If the differences span fewer than r directions the rank is
    clipped (``r_eff``)."""
    import scipy.linalg

    X = dG.double().cpu()
    W = W_down.detach().cpu().double()
    w, V = torch.linalg.eigh(X @ X.T)
    order = torch.argsort(w, descending=True)
    w, V = w[order].clamp_min(0), V[:, order]
    rank = int((w > w[0] * 1e-10).sum()) if float(w[0]) > 0 else 0
    out = {}
    for r in ranks:
        re = min(r, rank)
        if re == 0:
            D = W.shape[0]
            out[r] = Basis(torch.zeros(0, dtype=torch.long), torch.zeros(D, 0), torch.zeros(D, 0), 0, 1.0, 0.0)
            continue
        U = X.T @ (V[:, :re] / w[:re].sqrt())                                 # [I, re], orthonormal
        _, _, piv = scipy.linalg.qr(U.T.numpy(), pivoting=True, mode="economic")
        S = torch.as_tensor(piv[:re].copy(), dtype=torch.long)
        M = U[S]
        WU = W @ U
        Bm = torch.linalg.solve(M.T, WU.T).T
        out[r] = Basis(S, Bm.float(), torch.linalg.qr(WU).Q.float(), re, float(torch.linalg.cond(M)),
                       float(w[:re].sum() / w.sum()))
    return out


def recon(y0, gS, g0S, B):
    """y0 + B (g[S] - g0[S])."""
    return y0.float() + (gS.float() - g0S.float()) @ B.to(y0.device).T


def oracle_residual(d, Q):
    """What is left of ``d`` = y - y0 after the least-squares fit in span(W_down U)."""
    Q = Q.to(d.device)
    d = d.float()
    return d - (d @ Q) @ Q.T


def _true_forward(mw: ModelWrap, ids, fn):
    c = KV.empty(mw, len(ids))
    with MlpTap(mw, fn):
        forward_tokens(mw, c, torch.arange(len(ids)), torch.tensor(list(ids)), want_logits=False)
    return c


@torch.no_grad()
def collect_dg(mw: ModelWrap, ids_old, ids_new, rows) -> list:
    """Per layer, g(new) - g(old) at ``rows`` in the two TRUE computations: float32
    [len(rows), I] on the CPU."""
    rows = torch.as_tensor(rows, dtype=torch.long).to(mw.device)
    got = {}
    _true_forward(mw, ids_old, lambda li, x, g, y: got.__setitem__(li, g[0, rows].float().cpu()))
    old = [got[li] for li in range(mw.n_layers)]
    _true_forward(mw, ids_new, lambda li, x, g, y: got.__setitem__(li, g[0, rows].float().cpu()))
    return [got[li] - old[li] for li in range(mw.n_layers)]


def fit_all(mw: ModelWrap, dG: list, ranks=(64, 128)) -> list:
    """One ``fit_basis`` per layer, with that layer's W_down."""
    return [fit_basis(dG[li], layer.mlp.down_proj.weight, ranks) for li, layer in enumerate(mw.model.model.layers)]


@dataclass
class MlpRef:
    y0: torch.Tensor       # [L, n, D] the reference MLP outputs (model dtype, on the device)
    g0: dict               # rank -> list over layers of [n, r_eff]
    rows: torch.Tensor


@torch.no_grad()
def mlp_reference(mw: ModelWrap, ids_old, rows, bases: list) -> MlpRef:
    """The reference a cache would hold: y0 and g0[S] of ``rows`` in the true
    computation of the OLD prompt. g0[S] is evaluated with ``mlp_g_thin``, as on a hit."""
    rows = torch.as_tensor(rows, dtype=torch.long).to(mw.device)
    y0, g0 = {}, {r: {} for r in bases[0]}
    layers = mw.model.model.layers

    def fn(li, x, g, y):
        y0[li] = y[0, rows].clone()
        for r, b in bases[li].items():
            g0[r][li] = mlp_g_thin(layers[li].mlp, x[0, rows], b.S)

    _true_forward(mw, ids_old, fn)
    L = mw.n_layers
    return MlpRef(torch.stack([y0[li] for li in range(L)]), {r: [g0[r][li] for li in range(L)] for r in g0}, rows)


@torch.no_grad()
def mlp_open_loop(mw: ModelWrap, ids_new, rows, ref: MlpRef, bases: list, groups=None) -> list:
    """Open loop: on the TRUE computation of the new prompt, per layer, sums of squares
    over ``rows`` of: ``norm`` |y|^2, ``frozen`` |y - y0|^2, ``recon`` {r: |y - y0 -
    B (g[S] - g0[S])|^2}, ``oracle`` {r: residual of the least-squares fit of y - y0 in
    span(W_down U)}. ``groups``: {name: bool mask over rows} adds the same sums over a
    subset under ``by[name]``."""
    rows = torch.as_tensor(rows, dtype=torch.long).to(mw.device)
    layers = mw.model.model.layers
    out = {}
    groups = groups or {}

    def fn(li, x, g, y):
        yt = y[0, rows].float()
        d = yt - ref.y0[li].float()
        per = {"norm": (yt ** 2).sum(-1), "frozen": (d ** 2).sum(-1), "recon": {}, "oracle": {}}
        for r, b in bases[li].items():
            yh = recon(ref.y0[li], mlp_g_thin(layers[li].mlp, x[0, rows], b.S), ref.g0[r][li], b.B)
            per["recon"][r] = ((yt - yh) ** 2).sum(-1)
            per["oracle"][r] = (oracle_residual(d, b.Q) ** 2).sum(-1)

        def tot(mask=None):
            f = lambda v: float(v.sum() if mask is None else v[mask.to(v.device)].sum())   # noqa: E731
            return {"norm": f(per["norm"]), "frozen": f(per["frozen"]),
                    "recon": {r: f(v) for r, v in per["recon"].items()},
                    "oracle": {r: f(v) for r, v in per["oracle"].items()}}

        out[li] = {**tot(), "n": int(rows.numel()),
                   "by": {name: {**tot(m), "n": int(m.sum())} for name, m in groups.items()}}

    _true_forward(mw, ids_new, fn)
    return [out[li] for li in range(mw.n_layers)]


def flop_share(D: int, I: int, d_kv: int, T: int, r: int) -> dict:
    """Multiply-adds of one token in one layer at context length T: the three MLP
    matrices 3 D I; attention projections q, o (D D each) and k, v (D d_kv each); the
    attention itself 2 T D (scores and the weighted sum of values, all heads). The thin
    evaluation costs 2 r D (r rows of gate and up) + r D (B)."""
    mlp, proj, attn = 3 * D * I, 2 * D * D + 2 * D * d_kv, 2 * T * D
    thin = 3 * r * D
    share = mlp / (mlp + proj + attn)
    return {"mlp_share": share, "thin_over_dense": thin / mlp, "saved_per_replaced_row": share * (1 - thin / mlp)}


def model_flop_share(mw: ModelWrap, T: int, r: int) -> dict:
    cfg = mw.model.config
    return flop_share(cfg.hidden_size, cfg.intermediate_size, mw.n_kv_heads * mw.head_dim, T, r)


@torch.no_grad()
def prepare_mlp_arm(mw: ModelWrap, ids_new, first: int, ref: MlpRef, bases: list, mode, use=None,
                    extra: int = 64) -> Ctx:
    """Closed loop. Slots [0, first) are the exact prefix (computed normally). Rows
    first.. run in ONE pass with live attention at every layer (each row reads the rows
    before it as this arm computed them) and, where ``use`` is True (default: all), the
    MLP output replaced: ``mode='frozen'`` by y0, ``mode=r`` by y0 + B (g[S] - g0[S]).
    Rows with ``use`` False keep the real MLP (the edited tokens themselves).
    ``flops_frac`` is arithmetic: 1 - saved share x replaced share."""
    T = len(ids_new)
    n = T - first
    assert ref.y0.shape[1] == n
    ids = torch.tensor(list(ids_new))
    layers = mw.model.model.layers
    use = torch.ones(n, dtype=torch.bool) if use is None else use
    use_d = use.to(mw.device)[None, :, None]

    def fn(li, x, g, y):
        if mode == "frozen":
            yh = ref.y0[li]
        else:
            b = bases[li][mode]
            yh = recon(ref.y0[li], mlp_g_thin(layers[li].mlp, x[0], b.S), ref.g0[mode][li], b.B)
        return torch.where(use_d, yh.to(y.dtype)[None], y)

    with Timer(mw) as tm:
        c = KV.empty(mw, T + extra)
        if first:
            forward_tokens(mw, c, torch.arange(first), ids[:first], want_logits=False, force_mask=True)
        with MlpTap(mw, fn):
            forward_tokens(mw, c, torch.arange(first, T), ids[first:], want_logits=False)
    r = 0 if mode == "frozen" else bases[0][mode].r_eff
    saved = model_flop_share(mw, T, r)["saved_per_replaced_row"] * float(use.float().mean())
    return Ctx(c, tm.dt, n, 1.0 - saved, [])
