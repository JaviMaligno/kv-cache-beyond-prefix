"""Every number of the article section "I tried to go beyond the prefix", recomputed
from the raw result shards (C/D: cd-full-2026-12-02, E: e-full-2026-12-02, F/G/H:
fgh-full-2026-12-03). Independent of the repo's analysis code; the bootstrap uses the
same convention (10,000 resamples, seed 0, percentile 95 % CI) so intervals are comparable.

    python3 recompute.py [BASE_DIR]
"""
import glob, json, math, os, sys
import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CD, E, FGH = (os.path.join(BASE, d, "results") for d in ("cd-full-2026-12-02", "e-full-2026-12-02", "fgh-full-2026-12-03"))


def load(d, exp):
    return [json.loads(l) for f in sorted(glob.glob(f"{d}/{exp}_shard*.jsonl")) for l in open(f)]


def idx(n):
    return np.random.default_rng(0).integers(0, n, size=(10_000, n))


def boot(d, ix=None):
    d = np.asarray(d, float)
    m = d[idx(len(d)) if ix is None else ix].mean(1)
    return f"{d.mean():+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]"


def ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    ix = idx(len(num))
    b = np.sqrt(num[ix].sum(1) / den[ix].sum(1))
    return f"{math.sqrt(num.sum() / den.sum()):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{k}/{n} = {p:.3f} [{max(0, c - h):.3f}, {min(1, c + h):.3f}]"


prim = lambda r: r.get("answer_in_context", True) and not r.get("yes_no", False)
g = lambda items, arm, f: np.array([float(r["arms"][arm][f]) for r in items])

# ---------------------------------------------------------------- C: stale reading
C = load(CD, "C")
c1 = [r for r in C if r["part"] == "C1" and prim(r)]
print(f"C1 unrelated header edit, primary subset n={len(c1)} (of {sum(r['part'] == 'C1' for r in C)})")
print(f"   header tokens old/new: mean {np.mean([r['n_header_old'] for r in c1]):.1f} / {np.mean([r['n_header_new'] for r in c1]):.1f}"
      f" (min {min(r['n_header_new'] for r in c1)}, max {max(r['n_header_new'] for r in c1)}); context tokens mean {np.mean([r['ctx_tokens'] for r in c1]):.0f}")
for a in ("full", "stale", "rerot"):
    print(f"   {a:6s} F1 {g(c1, a, 'f1').mean():.3f}  same text {g(c1, a, 'same_text').mean():.3f}  recomputed {g(c1, a, 'frac_recomputed').mean():.4f}")
print(f"   stale - full F1 {boot(g(c1, 'stale', 'f1') - g(c1, 'full', 'f1'))}; same text {int(g(c1, 'stale', 'same_text').sum())}/{len(c1)}")
c2 = [r for r in C if r["part"] == "C2"]
fn = [r for r in c2 if r["arms"]["full"]["label"] == "new"]
lab = [r["arms"]["stale"]["label"] for r in fn]
print(f"C2 the question asks for the changed value, n={len(c2)}: full answers new {len(fn)}; stale among those: new {lab.count('new')}/{len(fn)}, "
      f"old or both {lab.count('old') + lab.count('both')}; the old cache as is answers old {sum(r['arms']['old']['label'] == 'old' for r in c2)}/{len(c2)}")

# ---------------------------------------------------------------- F: boundary
F = load(FGH, "F")
f3 = [r for r in F if r["part"] == "F3" and prim(r)]
print(f"F3 chained edits without refreshing, primary subset n={len(f3)}")
for d in ("1", "3", "6"):
    a = lambda arm, f: np.array([float(r["depths"][d]["arms"][arm][f]) for r in f3])
    print(f"   depth {d}: stale - full F1 {boot(a('stale', 'f1') - a('full', 'f1'))}  same text {a('stale', 'same_text').mean():.3f}  KL {a('stale', 'kl_full').mean():.4f}")
f2 = [r for r in F if r["part"] == "F2" and prim(r)]
print("F2 size x position of an unrelated edit, primary subset")
for cond in ("front30", "mid30", "front200", "mid200", "front800", "mid800"):
    it = [r for r in f2 if r["condition"] == cond]
    print(f"   {cond:9s} n={len(it)} block {np.mean([r['n_block_new'] for r in it]):.0f} tok  stale - full F1 {boot(g(it, 'stale', 'f1') - g(it, 'full', 'f1'))}"
          f"  same text {g(it, 'stale', 'same_text').mean():.3f} ({int(g(it, 'stale', 'same_text').sum())}/{len(it)})")
f1 = [r for r in F if r["part"] == "F1"]
print("F1 later text depends on the edited block (valid pair = full answers NEW and the old cache answers OLD)")
tot = {a: [0, 0] for a in ("stale", "stale_blend5", "stale_blend15", "stale_sel5")}
for fam in ("alias", "unit", "coref"):
    it = [r for r in f1 if r["family"] == fam]
    val = [r for r in it if r["arms"]["full"]["label"] == "new" and r["arms"]["old"]["label"] == "old"]
    usable = len(val) / len(it) >= 0.5
    s = f"   {fam:5s} n={len(it)} valid {len(val)} usable {usable}:"
    for a in tot:
        k = sum(r["arms"][a]["label"] in ("old", "both") for r in val)
        s += f" {a} {k}/{len(val)}"
        if usable:
            tot[a][0] += k; tot[a][1] += len(val)
    print(s + f"  recomputed stale {g(it, 'stale', 'frac_recomputed').mean():.3f}, blend15 {g(it, 'stale_blend15', 'frac_recomputed').mean():.3f}")
for a, (k, n) in tot.items():
    print(f"   pooled usable families, old answer comes out, {a}: {wilson(k, n)}")
u = [r for r in f1 if r["family"] == "unit" and r["direction"] == "euros->dollars" and r["arms"]["full"]["label"] == "new" and r["arms"]["old"]["label"] == "old"]
print(f"   unit euros->dollars: stale {sum(r['arms']['stale']['label'] in ('old', 'both') for r in u)}/{len(u)}, blend15 {sum(r['arms']['stale_blend15']['label'] in ('old', 'both') for r in u)}/{len(u)}")

# ---------------------------------------------------------------- D: layers vs tokens
D = [r for r in load(CD, "D") if r["part"] == "A" and prim(r)]
print(f"D layers dial vs tokens dial, primary subset pooled n={len(D)}")
for a in ("full", "rerot", "shared", "blend15", "shared_blend15", "split6", "split12", "split18", "split24", "split30"):
    print(f"   {a:15s} F1 {g(D, a, 'f1').mean():.3f}  flops {g(D, a, 'flops_frac').mean():.3f}  tokens recomputed {g(D, a, 'frac_recomputed').mean():.3f}")
print(f"   split30 - shared_blend15 F1 {boot(g(D, 'split30', 'f1') - g(D, 'shared_blend15', 'f1'))}")

# ---------------------------------------------------------------- E: additive deltas
Er = load(E, "E")
G = [r for r in Er if r["part"] == "G" and prim(r)]
print(f"E pairwise deltas on 10-paragraph HotpotQA (distractor), primary subset n={len(G)} (of {sum(r['part'] == 'G' for r in Er)}); n_passages {sorted({r['n_passages'] for r in G})}")
for a in ("full", "rerot", "blend15", "add_all", "add_odds", "add_top1", "add_mean"):
    print(f"   {a:9s} F1 {g(G, a, 'f1').mean():.3f}")
gate = [r for r in Er if r["part"] == "GATE" and r["kind"] == "dep" and r.get("fixed")]
up = gate[0]["upper_layers"]
for x in ("k", "v"):
    s = lambda r, k: sum(r["fixed"][x][k][l] for l in up)
    den = [s(r, "base") for r in gate]
    print(f"   gate, two predecessors, dependent triples n={len(gate)}, layers {up[0]}-{up[-1]}, {x.upper()}: |error of the sum| / |joint effect| = {ratio([s(r, 'sum') for r in gate], den)}"
          f"; mean {ratio([s(r, 'mean') for r in gate], den)}")

# ---------------------------------------------------------------- H: neutral filler
H = [r for r in load(FGH, "H") if r["part"] in ("A", "A_core") and prim(r)]
ix = idx(len(H))
print(f"H cache each chunk after a generic filler paragraph, primary subset pooled n={len(H)}")
for a in ("full", "rerot", "shared", "primed_a"):
    print(f"   {a:9s} F1 {g(H, a, 'f1').mean():.3f}")
print(f"   primed_a - rerot F1 {boot(g(H, 'primed_a', 'f1') - g(H, 'rerot', 'f1'), ix)}; primed_a - shared {boot(g(H, 'primed_a', 'f1') - g(H, 'shared', 'f1'), ix)}")

# ---------------------------------------------------------------- G: top-k certificate, MLP reconstruction
Gr = load(FGH, "G")
for kind in ("entity", "header"):
    it = [r for r in Gr if r["part"] == "G1" and r["kind"] == kind and not r["skipped"]]
    s = f"G1 sparse top-k attention with a certificate, {kind} edit n={len(it)}:"
    for k in it[0]["sims"]:
        ws = np.array([r["sims"][k]["work_saved"] for r in it])
        rc = np.mean([r["sims"][k]["row_clean"] for r in it], 0)
        s += f" k={k} work that survives {ws.mean():.3f}, rows certified layer 0 {rc[0]:.2f}, max over layers>=1 {rc[1:].max():.4f};"
    if it[0]["arms"]:
        s += " F1 " + ", ".join(f"{a} {np.mean([r['arms'][a]['f1'] for r in it]):.3f}" for a in it[0]["arms"])
    print(s)
for kind in ("entity", "header"):
    it = [r for r in Gr if r["part"] == "G2" and r["kind"] == kind and not r["skipped"]]
    print(f"G2 MLP output from a few neurons, {kind} edit n={len(it)}: F1 " + ", ".join(f"{a} {np.mean([r['arms'][a]['f1'] for r in it]):.3f}" for a in it[0]["arms"]))

# ================================================================ additions after the review of the section
print("\n--- additions (second pass) ---")
print(f"C1 control, the ENTIRE old prompt (old header) vs full: F1 {boot(g(c1, 'old', 'f1') - g(c1, 'full', 'f1'))}; same text {int(g(c1, 'old', 'same_text').sum())}/{len(c1)}")
for cond in ("front200", "front800", "mid800"):
    it = [r for r in f2 if r["condition"] == cond]
    print(f"F2 {cond}: old prompt gives the same text as the new one in {int(g(it, 'old', 'same_text').sum())}/{len(it)}; stale {int(g(it, 'stale', 'same_text').sum())}/{len(it)}")
val = [r for r in f1 if r["family"] in ("alias", "unit") and r["arms"]["full"]["label"] == "new" and r["arms"]["old"]["label"] == "old"]
leak = lambda r, a: r["arms"][a]["label"] in ("old", "both")
print(f"F1 repair with 15 %: old answers corrected {sum(leak(r, 'stale') and not leak(r, 'stale_blend15') for r in val)}, introduced {sum(leak(r, 'stale_blend15') and not leak(r, 'stale') for r in val)}")
for d in ("euros->dollars", "dollars->euros"):
    u = [r for r in val if r["family"] == "unit" and r["direction"] == d]
    print(f"   unit {d}: stale {sum(leak(r, 'stale') for r in u)}/{len(u)}, blend15 {sum(leak(r, 'stale_blend15') for r in u)}/{len(u)}")
co = [r for r in f1 if r["family"] == "coref"]
cv = [r for r in co if r["arms"]["full"]["label"] == "new" and r["arms"]["old"]["label"] == "old"]
print(f"F1 coref: full answers new {sum(r['arms']['full']['label'] == 'new' for r in co)}/{len(co)}, old cache answers old {sum(r['arms']['old']['label'] == 'old' for r in co)}/{len(co)}, valid {len(cv)}, old answer under stale {sum(leak(r, 'stale') for r in cv)}/{len(cv)}")
pilot = {json.loads(l)["key"] for f in glob.glob(os.path.join(BASE, "f1-check-2026-12-03", "results", "F_shard*.jsonl")) for l in open(f)}
rest = [r for r in val if r["key"] not in pilot]
print(f"F1 pilot overlap: {sum(r['key'] in pilot for r in f1)} of the final items were in the pilot; excluding them, old answer under stale {sum(leak(r, 'stale') for r in rest)}/{len(rest)}")
Gall = [r for r in Er if r["part"] == "G" and r.get("resid")]
for x in ("k", "v"):
    s = lambda r, v: sum(r["resid"][v][x][l] for l in up)
    R = lambda v: math.sqrt(np.mean([s(r, v) for r in Gall]) / np.mean([s(r, "base") for r in Gall]))
    Rm = lambda v: float(np.mean([math.sqrt(s(r, v) / s(r, "base")) for r in Gall]))
    print(f"E real prompts n={len(Gall)}, layers 24-35, {x.upper()} error relative to the uncorrected cache: mean of corrections {R('mean'):.3f} (per-prompt mean {Rm('mean'):.3f}), one correction {R('top1'):.3f}, sum of all {R('all'):.3f}")
print(f"D cost in token-layer work: split30 {g(D, 'split30', 'flops_frac').mean():.4f}, shared_blend15 {g(D, 'shared_blend15', 'flops_frac').mean():.4f}")
print(f"E mean of corrections vs pasting (rerot), n={len(G)}: F1 {g(G, 'add_mean', 'f1').mean():.3f} vs {g(G, 'rerot', 'f1').mean():.3f}, difference {boot(g(G, 'add_mean', 'f1') - g(G, 'rerot', 'f1'))}")
it = [r for r in f2 if r["condition"] == "mid800"]
print(f"F2 mid800 stale - full F1 {boot(g(it, 'stale', 'f1') - g(it, 'full', 'f1'))} (pre-registered margin +-0.03)")

# ================================================================ experiment I (controls of the boundary, i-full-2026-12-03)
print("\n--- experiment I ---")
I = load(os.path.join(BASE, "i-full-2026-12-03", "results"), "I")
for fam in ("alias", "unit", "removed"):
    it = [r for r in I if r["part"] == "I1" and r["family"] == fam]
    val = [r for r in it if r["arms"]["full"]["label"] == "new" and r["arms"]["old"]["label"] == "old"]
    s = f"I1 {fam}: n={len(it)}, valid {len(val)}; old answer:"
    for a in ("stale", "stale_blend15", "stale_target", "stale_target_other"):
        s += f" {a} {sum(r['arms'][a]['label'] in ('old', 'both') for r in val)}/{len(val)}"
    s += f"; new answer under stale {sum(r['arms']['stale']['label'] == 'new' for r in val)}/{len(val)}"
    s += f"; target sentences = {np.mean([r['target_share'] for r in it]):.3f} of the reused tokens; recomputed in total, target {g(it, 'stale_target', 'frac_recomputed').mean():.3f}, control {g(it, 'stale_target_other', 'frac_recomputed').mean():.3f}"
    print(s)
i2 = [r for r in I if r["part"] == "I2" and prim(r)]
for cond in ("front30", "front200", "front800", "mid30", "mid200", "mid800"):
    it = [r for r in i2 if r["condition"] == cond]
    tm = [r for r in it if r.get("timed")]
    t = lambda a: float(np.median([r["arms"][a]["t_ctx_median"] for r in tm]))
    print(f"I2 {cond:9s} n={len(it)} block {np.mean([r['n_block_new'] for r in it]):.0f} tok: stale - full F1 {boot(g(it, 'stale', 'f1') - g(it, 'full', 'f1'))}, same text {int(g(it, 'stale', 'same_text').sum())}/{len(it)} = {g(it, 'stale', 'same_text').mean():.3f}"
          f"; old prompt same text {g(it, 'old', 'same_text').mean():.3f}; context build on {len(tm)} timed questions: full {t('full'):.2f} s, stale {t('stale'):.2f} s, exact prefix {t('prefix_only'):.2f} s")
