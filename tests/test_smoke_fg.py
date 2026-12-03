"""Tiny end-to-end smoke of Experiments F and G on CPU, the pre-registered analysis on
its output, and a rerun that must resume (append nothing). Slow (~15 min); skip with
KVREUSE_SKIP_SMOKE=1."""

import json
import os

import pytest

from kvreuse.boundary import F1_ARMS, F2_ARMS
from kvreuse.data_f import F1_FAMILIES, F2_CONDITIONS, F3_DEPTHS
from kvreuse.run import main

pytestmark = pytest.mark.skipif(os.environ.get("KVREUSE_SKIP_SMOKE") == "1", reason="smoke skipped")


def _lines(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def test_smoke_f_g_and_resume(tmp_path):
    out = str(tmp_path / "res")
    args = ["--exp", "F,G", "--model", os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            "--device", "cpu", "--n-f1", "1", "--f1-max-par", "5", "--n-f2", "1", "--n-f3", "1",
            "--n-g", "2", "--n-g-cal", "2", "--g-ks", "8", "--g-ranks", "8,16", "--g-cal-tok", "16",
            "--max-ctx", "400", "--out", out]
    main(args)
    f = _lines(os.path.join(out, "F_shard0of1.jsonl"))
    g = _lines(os.path.join(out, "G_shard0of1.jsonl"))
    L = 24 if "0.5B" in args[3] else None

    f1, f2, f3 = ([r for r in f if r["part"] == p] for p in ("F1", "F2", "F3"))
    assert [r["family"] for r in f1] == F1_FAMILIES and len(f2) == 2 * len(F2_CONDITIONS) and len(f3) == 2
    for r in f1:
        assert set(r["arms"]) == set(F1_ARMS)
        assert all(a["label"] in ("new", "old", "both", "neither") for a in r["arms"].values())
        st = r["arms"]["stale"]
        assert st["frac_recomputed"] == pytest.approx(r["n_block_new"] / (r["n_block_new"] + r["stale_tokens"]))
        assert st["frac_recomputed"] < r["arms"]["stale_sel5"]["frac_recomputed"] < r["arms"]["stale_blend15"]["frac_recomputed"]
        assert r["arms"]["stale_sel5"]["flops_frac"] == pytest.approx(r["arms"]["stale_blend5"]["flops_frac"])
        assert 0 < r["dep_share"] < 1 and 0 <= r["arms"]["stale_sel5"]["sel_in_dep"] <= 1 and 0 <= r["sel_overlap"] <= 1
        assert r["valid_pair"] == (r["arms"]["full"]["label"] == "new" and r["arms"]["old"]["label"] == "old")
        assert ("label_lenient" in st) == (r["family"] == "coref")
        print(f"\n[smoke F1] {r['key']}: ctx {r['ctx_tokens']} tok, block {r['n_block_old']}->{r['n_block_new']}; "
              + ", ".join(f"{a}={v['label']}({v['pred']!r})" for a, v in r["arms"].items()))
    for r in f2:
        assert set(r["arms"]) == set(F2_ARMS) and r["condition"] in F2_CONDITIONS
        st = r["arms"]["stale"]
        assert st["vdist"][0] < 1e-5 and (r["exact_passage_tokens"] > 0) == (r["position"] == "mid")
        assert r["stale_tokens"] + r["exact_passage_tokens"] == r["ctx_tokens"]
        print(f"[smoke F2] {r['key']}: block {r['n_block_new']} tok, stale {r['stale_tokens']}, KL stale "
              f"{st['kl_full']:.2e} old {r['arms']['old']['kl_full']:.2e}, F1 full {r['arms']['full']['f1']:.2f} "
              f"stale {st['f1']:.2f}")
    for r in f3:
        assert sorted(r["depths"], key=int) == [str(d) for d in F3_DEPTHS] and len(r["header_tokens"]) == 7
        for d, e in r["depths"].items():
            assert set(e["arms"]) == {"full", "stale", "stale_blend5"} and e["rot_err"] < 1e-4
            assert e["arms"]["stale"]["vdist"][0] < 1e-5
        print(f"[smoke F3] {r['key']}: KL stale / blend5 by depth "
              + ", ".join(f"{d}: {e['arms']['stale']['kl_full']:.2e} / {e['arms']['stale_blend5']['kl_full']:.2e}"
                          for d, e in r["depths"].items()))

    g1, g2 = ([r for r in g if r["part"] == p] for p in ("G1", "G2"))
    assert len(g1) == len(g2) == 4 and [r["kind"] for r in g1] == ["header", "entity"] * 2
    for r in g1:
        if r["skipped"]:
            continue
        s = r["sims"]["8"]
        assert len(s["row_clean"]) == (L or len(s["row_clean"])) and 0 <= s["work_saved"] <= 1
        assert max(s["verify_max_diff"]) < 1e-4 and s["prefix_rows_dirty"] == 0 and s["n_suffix"] > 0
        assert (set(r["arms"]) == {"full", "rerot", "sparse8"}) == (r["kind"] == "header")
        print(f"[smoke G1] {r['key']}: {r['n_changed']} tokens changed, work saved k=8 {s['work_saved']:.3f}, "
              f"rows certified by layer {[round(x, 2) for x in s['row_clean'][:4]]}"
              + (f", F1 dense {r['arms']['full']['f1']:.2f} sparse8 {r['arms']['sparse8']['f1']:.2f}" if r["arms"] else ""))
    for r in g2:
        if r["skipped"]:
            continue
        assert set(r["arms"]) == {"full", "stale", "frozen", "recon8", "recon16"}
        ol = r["open_loop"]
        assert len(ol) == (L or len(ol)) and set(ol[0]["recon"]) == {"8", "16"} and "post" in ol[0]["by"]
        for e in ol:
            assert e["oracle"]["16"] <= e["frozen"] * (1 + 1e-5) + 1e-9
        fl = [r["arms"][a]["flops_frac"] for a in ("frozen", "recon8", "recon16")]   # frozen evaluates no neuron
        assert 0 < fl[0] < fl[1] < fl[2] < 1 and fl[2] - fl[0] < 0.01
        assert ("dep" in ol[0]["by"]) == (r["kind"] == "entity")
        print(f"[smoke G2] {r['key']}: KL " + ", ".join(f"{a} {v['kl_full']:.2e}" for a, v in r["arms"].items() if a != "full"))

    from kvreuse.analyze import analyze, report
    res = analyze([out])
    report(res)
    F, Gr = res["F"], res["G"]
    assert set(F1_FAMILIES) <= set(F["F1"]) and F["F1"]["alias"]["n"] == 1 and "band" in F["F1"]["unit"]["arms"]["stale"]
    assert "vs_stale" in F["F1"]["coref"]["arms"]["stale_sel5"] and "coref [lenient: any name token]" in F["F1"]
    assert set(F2_CONDITIONS) <= set(F["F2"]["all"]) and "front800 - front30" in F["F2"]["all"]["_contrasts"]
    assert F["F3"]["all"]["n"] == 2 and set(F["F3"]["all"]["drift"]["arms"]) == {"stale", "stale_blend5"}
    assert "8" in Gr["G1"]["header"]["k"] and set(Gr["G1"]["_gate"]) == {"8"}
    assert Gr["G2"]["header"]["stop_rule"]["rank"] == "16" and "recon16" in Gr["G2"]["header"]["arms"]
    assert not res["A"] and "C" not in res and "E" not in res

    sizes = {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out) if name.endswith(".jsonl")}
    main(args)  # resume: everything is done, nothing appended
    assert sizes == {name: os.path.getsize(os.path.join(out, name)) for name in sizes}
