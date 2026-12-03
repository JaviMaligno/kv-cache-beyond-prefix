"""Tiny end-to-end smoke of Experiment I on CPU, its analysis, and a rerun that must
resume (append nothing). Slow (~15 min); skip with KVREUSE_SKIP_SMOKE=1."""

import json
import os

import pytest

from kvreuse.data_i import I1_FAMILIES, I2_CONDITIONS
from kvreuse.mechanism import I1_ARMS, I2_ARMS
from kvreuse.run import main

pytestmark = pytest.mark.skipif(os.environ.get("KVREUSE_SKIP_SMOKE") == "1", reason="smoke skipped")


def test_smoke_i_and_resume(tmp_path):
    out = str(tmp_path / "res")
    args = ["--exp", "I", "--model", os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            "--device", "cpu", "--n-i1", "1", "--i1-max-par", "5", "--n-i2", "1", "--n-i2-time", "1",
            "--i2-repeats", "2", "--max-ctx", "400", "--out", out]
    main(args)
    with open(os.path.join(out, "I_shard0of1.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    i1, i2 = ([r for r in rows if r["part"] == p] for p in ("I1", "I2"))
    assert [r["family"] for r in i1] == I1_FAMILIES and len(i2) == 2 * len(I2_CONDITIONS)
    for r in i1:
        a = r["arms"]
        assert set(a) == set(I1_ARMS) and all(x["label"] in ("new", "old", "both", "neither") for x in a.values())
        n_t = r["target_tokens"]
        assert r["control_tokens"] == n_t == sum(e - s for s, e in r["control_spans"])
        assert a["stale_target"]["n_recomputed"] == a["stale_target_other"]["n_recomputed"] == r["n_block_new"] + n_t
        assert a["stale"]["frac_recomputed"] < a["stale_target"]["frac_recomputed"] < a["stale_blend15"]["frac_recomputed"]
        assert r["target_share"] == pytest.approx(n_t / r["stale_tokens"]) and r["target_share"] < 0.25
        assert r["valid_pair"] == (a["full"]["label"] == "new" and a["old"]["label"] == "old")
        if r["family"] != "removed":      # without passages neither number can be produced
            assert a["note_only"]["label"] == "neither"
        print(f"\n[smoke I1] {r['key']} ({r['order']}): " + ", ".join(f"{k}={v['label']}({v['pred']!r})" for k, v in a.items()))
    for r in i2:
        a = r["arms"]
        assert set(a) == set(I2_ARMS) and r["longbench_index"] == 150 and r["timed"]
        assert a["prefix_only"]["same_text"] and a["split_same"]["same_text"], "the exact controls give full's text"
        assert a["prefix_only"]["kl_full"] < 1e-6 and a["split_same"]["kl_full"] < 1e-6
        assert a["stale"]["recomp_ctx_share"] < a["prefix_only"]["recomp_ctx_share"] <= 1.0 == a["full"]["recomp_ctx_share"]
        assert (a["prefix_only"]["recomp_ctx_share"] < 0.9) == (r["position"] == "mid")
        assert all(len(a[k]["t_ctx_runs"]) == 2 and a[k]["t_ctx_median"] > 0 for k in ("full", "stale", "prefix_only", "split_same"))
        assert abs(r["n_block_new"] - r["size"]) <= 2 and abs(r["n_block_old"] - r["size"]) <= 2
        print(f"[smoke I2] {r['key']}: KL stale {a['stale']['kl_full']:.2e} old {a['old']['kl_full']:.2e} prefix_only "
              f"{a['prefix_only']['kl_full']:.1e}; recomputed stale {a['stale']['recomp_ctx_share']:.3f} prefix_only "
              f"{a['prefix_only']['recomp_ctx_share']:.3f}; t_ctx full {a['full']['t_ctx_median']:.2f}s stale "
              f"{a['stale']['t_ctx_median']:.2f}s prefix_only {a['prefix_only']['t_ctx_median']:.2f}s")

    from kvreuse.analyze import analyze, report
    res = analyze([out])
    report(res)
    I = res["I"]
    assert set(I1_FAMILIES) <= set(I["I1"]) and "stale_target vs stale_target_other" in I["I1"]["alias"]["contrasts"]
    assert I["I1"]["alias"]["contrasts"]["stale_target vs stale_target_other"]["primary"] and "reading" in I["I1"]["unit"]
    assert set(I2_CONDITIONS) <= set(I["I2"]["all"]) and I["I2"]["all"]["front800"]["timing"]["stale"]["n"] == 2
    assert all(I["I2"]["all"]["_floor_ok"].values()) and "vs_prefix_only" in I["I2"]["all"]["mid200"]["arms"]["stale"]
    assert not res["A"] and "F" not in res

    sizes = {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out) if name.endswith(".jsonl")}
    main(args)
    assert sizes == {name: os.path.getsize(os.path.join(out, name)) for name in sizes}
