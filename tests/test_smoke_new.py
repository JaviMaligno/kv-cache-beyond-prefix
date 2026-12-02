"""Tiny end-to-end smoke of Experiments C, D, E on CPU, the pre-registered analysis on
its output, and a rerun that must resume (append nothing). Slow (~10 min); skip with
KVREUSE_SKIP_SMOKE=1."""

import json
import os

import pytest

from kvreuse.run import main
from kvreuse.run_new import C_ARMS, E_ARMS, E_ARMS_B2, E_ARMS_DYN, d_arms

pytestmark = pytest.mark.skipif(os.environ.get("KVREUSE_SKIP_SMOKE") == "1", reason="smoke skipped")


def _lines(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def test_smoke_new_experiments_and_resume(tmp_path):
    out = str(tmp_path / "res")
    args = ["--exp", "C,D,E", "--model", os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            "--device", "cpu", "--n-c1", "1", "--n-c2", "3", "--n-c3", "2", "--c2-max-ctx", "400",
            "--n-d", "1", "--n-d-b2", "2", "--n-e-graph", "1", "--n-e", "1", "--n-e-b2", "2",
            "--n-e-gate", "4", "--n-e-gate-packed", "2", "--n-e-dyn", "2",
            "--b2-k", "16", "--b2-seeds", "0", "--max-ctx", "400", "--out", out]
    main(args)
    c = _lines(os.path.join(out, "C_shard0of1.jsonl"))
    d = _lines(os.path.join(out, "D_shard0of1.jsonl"))
    e = _lines(os.path.join(out, "E_shard0of1.jsonl"))
    L = 24 if "0.5B" in args[3] else None

    # C: 2 + 3 + 2 items, every arm, costs and labels present
    assert [r["part"] for r in c] == ["C1"] * 2 + ["C2"] * 3 + ["C3"] * 2
    for r in c:
        assert set(r["arms"]) == set(C_ARMS[r["part"]])
        st, full = r["arms"]["stale"], r["arms"]["full"]
        n_ctx = r["n_header_new"] + r["passage_tokens"]
        assert abs(st["frac_recomputed"] - r["n_header_new"] / n_ctx) < 1e-9 and full["frac_recomputed"] == 1.0
        assert st["frac_recomputed"] < r["arms"]["stale_blend5"]["frac_recomputed"] < 0.2
        assert st["kdist"][0] < 1e-5 and st["vdist"][0] < 1e-5      # layer 0 never depends on the header
        if r["part"] == "C1":
            assert r["arms"]["rerot"]["vdist"][1] > st["vdist"][1]   # isolated cache is farther than stale
        else:
            assert all(a["label"] in ("new", "old", "both", "neither") for a in r["arms"].values())
        if r["part"] == "C2":
            assert r["value_old"] != r["value_new"]
            assert all("label_lenient" in a for a in r["arms"].values())
            assert ("name_tokens" in full) == (r["family"] == "name")
        if r["part"] == "C3":
            dflt = r["arms"]["default"]
            assert dflt["format"] in ("short", "sentence", "upper", "lower", "neither") and r["header_default"]
            if r["family"] == "length":
                assert all(len(a.split()) <= 2 for a in r["answers"])
        print(f"\n[smoke C] {r['key']}: shift {r['shift']:+d}, recomputed {st['frac_recomputed']:.3f}, "
              f"KL stale {st['kl_full']:.2e} old {r['arms']['old']['kl_full']:.2e}, "
              + (f"F1 full {full['f1']:.2f} stale {st['f1']:.2f}" if r["part"] == "C1"
                 else f"labels full={full['label']} stale={st['label']} old={r['arms']['old']['label']}"))

    # D: 2 QA items with all arms, then one (k=16, seed 0) config per arm
    qa = [r for r in d if r["part"] == "A"]
    b2 = [r for r in d if r["part"] == "B2"]
    assert len(qa) == 2 and len(b2) == len(d_arms(L or 24, qa=False))
    for r in qa:
        arms = r["arms"]
        splits = sorted((a for a in arms if a.startswith("split") and "b" not in a), key=lambda a: int(a[5:]))
        assert len(splits) == 5 and "shared_blend15" in arms
        assert abs(arms["shared_blend15"]["flops_frac"] - arms["blend15"]["flops_frac"]) < 1e-9
        fl = [arms[a]["flops_frac"] for a in splits]
        assert fl == sorted(fl, reverse=True) and 0 < fl[-1] < fl[0] < 1
        k = int(splits[0][5:])
        assert max(arms[splits[0]]["vdist"][:k]) == pytest.approx(max(arms["shared"]["vdist"][:k]), abs=1e-6)
        print(f"[smoke D] {r['key']}: " + ", ".join(f"{a} flops {v['flops_frac']:.2f} KL {v['kl_full']:.3f}"
                                                     for a, v in arms.items()))
    for r in b2:
        print(f"[smoke D] {r['key']}: acc {r['accuracy']:.2f} flops {r['flops_frac']:.2f}")

    # E: gate triples first, graph item (full delta matrix), 2 QA items, B2 units, dynamic few-shot
    gt = [r for r in e if r["part"] == "GATE"]
    g = [r for r in e if r["part"] == "G"]
    ea = [r for r in e if r["part"] == "A"]
    eb = [r for r in e if r["part"] == "B2"]
    dy = [r for r in e if r["part"] == "DYN"]
    assert [r["part"] for r in e[:4]] == ["GATE"] * 4 and [r["kind"] for r in gt] == ["dep", "ctrl"] * 2
    for r in gt:
        assert (r["packed"] is not None) == (r["index"] < 2) and r["oracle_parent"] in ("A", "B")
        for x in ("k", "v"):
            f = r["fixed"][x]
            assert len(f["sum"]) == (L or len(f["sum"])) and f["base"][0] <= 1e-8 * f["true"][0]   # layer 0
            assert all(v >= 0 for vals in f.values() for v in vals)
    assert len(g) == 1 and len(ea) == 2 and sorted(r["arm"] for r in eb) == sorted(E_ARMS_B2)
    m = g[0]["n_passages"]
    assert all((g[0]["scores"][i][j] is None) == (i == j) for i in range(m) for j in range(m))
    for f in ("scores_raw", "scores_gap", "mass"):
        assert all((g[0][f][i][j] is None) == (i == j) for i in range(m) for j in range(m))
    assert all((g[0]["scores_tg"][i][j] is None) == (j >= i) for i in range(m) for j in range(m))
    assert all(0 < g[0]["mass"][i][j] < 1 for i in range(m) for j in range(m) if i != j)
    pr = g[0]["pairs"]
    assert pr["n_adj"] == pr["n_gap"] == pr["n_order_free"] == m * (m - 1) and pr["n_tg"] == m * (m - 1) // 2
    assert pr["n_used"] == pr["online_delta_loads_all"] == m * (m - 1) // 2 and pr["storage_copies_all"] == m - 1
    adj = {"base", "all", "mean", "top1", "top2", "gap", "c_all", "c_mean", "c_top1", "cg_all", "odds",
           "odds_top2", "odds_same", "oracle1"}
    tgv = {"base_tg", "all_tg", "mean_tg", "top1_tg", "top2_tg", "odds_tg", "oracle1_tg"}
    for r in g + ea:
        assert set(r["arms"]) == set(E_ARMS)
        assert set(r["resid"]) == (adj | tgv if r["part"] == "G" else adj)     # true-gap only on the graph items
        assert (r["pairs"]["n_tg"] > 0) == (r["part"] == "G")
        mean = lambda v: sum(r["resid"][v]["v"]) / len(r["resid"][v]["v"])
        assert mean("oracle1") <= mean("top1") + 1e-9
        assert all(a["flops_frac"] == 0 for k, a in r["arms"].items() if k.startswith("add_"))
        assert r["arms"]["blend15"]["flops_frac"] > 0.1
        print(f"[smoke E] {r['key']}: V residual " + ", ".join(f"{v} {mean(v):.3f}" for v in r["resid"])
              + f"; pairs {r['pairs']['n_used']} = {r['pairs']['x_ctx']:.2f} x ctx")
    assert any("resid" in r for r in eb)
    # dynamic few-shot: 2 questions x 2 conditions, 8 demos of 64, 28 ordered pairs per assembly
    assert [(r["cond"], r["i"]) for r in dy] == [("random", 0), ("nearest", 0), ("random", 1), ("nearest", 1)]
    for r in dy:
        assert set(r["arms"]) == set(E_ARMS_DYN) and len(set(r["demos"])) == 8 and r["pair_uses"] == 28
        assert r["n_new_pairs"] + r["n_pair_hits"] == 28 and {"odds", "top1", "base"} <= set(r["resid"])
    assert dy[0]["n_pair_hits"] == 0 and dy[-1]["store_pairs"] == sum(r["n_new_pairs"] for r in dy)

    from kvreuse.analyze import analyze, report
    res = analyze([out])
    report(res)
    assert res["C"]["C1"]["primary"] or res["C"]["C1"]["all"]
    assert res["C"]["C2"]["pooled"]["n"] == 3 and res["C"]["C3"]["pooled"]["n"] == 2
    assert res["D"]["A"] and res["D"]["B2"]["pooled"] and res["D"]["B2_vs_shared"] and res["D"]["B2_vs_token_dial"]
    prim = [k for k, v in res["D"]["contrasts"].items() if v["primary"]]
    assert len(prim) <= 1 and all(k.endswith("- shared_blend15") for k in prim)
    c3 = res["C"]["C3"]
    assert any("->" in k for k in c3) and "stale_leak_beyond_default" in c3["pooled"]
    assert "stale_lenient" in res["C"]["C2"]["pooled"]
    gp = res["E"]["G"]["gold_pair"]
    assert {"content", "raw", "gap_only", "length_baselines"} <= set(gp) and "centred" in gp["content"]
    assert res["E"]["G"]["resid"]["offline"]["pairs_order_free_mean"] == m * (m - 1)
    assert res["E"]["G"]["gold_pair"]["n"] == 1 and res["E"]["A"]["resid"]["n"] == 2 and res["E"]["B2"]["resid"]
    ge = res["E"]["GATE"]
    assert ge["n"] == {"dep": 2, "ctrl": 2, "all": 4} and set(ge["verdict"]["odds"]) == {"k", "v"}
    assert ge["groups"]["dep"]["packed"]["n"] == 1 and "swap_bound" in ge["groups"]["dep"]["fixed"]["v"]["upper"]["ratios"]
    assert "odds" in res["E"]["G"]["resid_upper"]["variants"] and "ii" in res["E"]["G"]["criteria"]
    dn = res["E"]["DYN"]
    assert dn["random"]["n"] == dn["nearest"]["n"] == 2 and dn["random"]["recurrence"]["pair_uses"] == 56
    assert dn["both"]["recurrence"]["distinct_ordered"] == dy[-1]["store_pairs"]
    assert not res["A"] and not res["B1"] and not res["B2"]   # old experiments untouched by these shards

    sizes = {f: os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".jsonl")}
    main(args)  # resume: everything is done, nothing appended
    assert sizes == {f: os.path.getsize(os.path.join(out, f)) for f in sizes}
