"""Tiny end-to-end smoke of Experiment J on CPU, its analysis, and a rerun that must
resume (append nothing). Slow (~10 min); skip with KVREUSE_SKIP_SMOKE=1."""

import json
import os

import pytest

from kvreuse.data_j import J_ARMS, J_SETTINGS
from kvreuse.run import main

pytestmark = pytest.mark.skipif(os.environ.get("KVREUSE_SKIP_SMOKE") == "1", reason="smoke skipped")


def test_smoke_j_and_resume(tmp_path):
    out = str(tmp_path / "res")
    args = ["--exp", "J", "--model", os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            "--device", "cpu", "--n-j-fewshot", "4", "--n-j-mhr", "1", "--n-j-hotpot", "1", "--n-j-longbench", "1",
            "--max-ctx", "400", "--out", out]
    main(args)
    with open(os.path.join(out, "J_shard0of1.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    assert [r["part"] for r in rows] == ["fewshot8"] * 4 + ["fewshot16"] * 4 + ["mhr", "hotpot", "longbench", "longbench"]
    for r in rows:
        a, n = r["arms"], r["n_blocks"]
        want = J_ARMS if r["part"] != "longbench" else ["app", "hash", "rand1", "rand2"]
        assert list(a) == want and a["app"]["same_text"] and a["app"]["kl_app"] == 0 and a["app"]["same_order_as"] is None
        for arm, x in a.items():
            src = x["same_order_as"]
            assert (src is not None) == (r["orders"][arm] in [r["orders"][b] for b in want[: want.index(arm)]])
            if src is not None:                       # a copy: same order, same answer
                assert r["orders"][src] == r["orders"][arm] and x["pred"] == a[src]["pred"]
            if r["part"] != "longbench":
                assert x["pos_top"] == r["orders"][arm].index(r["top"])
        if r["part"].startswith("fewshot"):
            assert a["app"]["pos_top"] == a["pin"]["pos_top"] == n - 1 and all("correct" in x for x in a.values())
        elif r["part"] != "longbench":
            assert a["app"]["pos_top"] == 0 and a["pin"]["pos_top"] == n - 1 and not a["app"]["moved_mid"]
            assert all("f1" in x and len(x["support_pos"]) == len(r["support"]) for x in a.values())
        if r["part"] == "hotpot":
            assert a["pop"]["same_order_as"] == a["best"]["same_order_as"] == "hash"
        print(f"\n[smoke J] {r['key']}: " + ", ".join(f"{k}={v['pred']!r}" for k, v in a.items()))

    from kvreuse.analyze import analyze, report
    res = analyze([out])
    report(res)
    J = res["J"]
    assert set(J_SETTINGS) <= set(J) and J["fewshot8"]["primary"] == "best" and J["hotpot"]["primary"] == "hash"
    e = J["fewshot8"]["arms"]["best"]
    assert {"vs_app", "flip", "flip_minus_floor", "acceptable", "hit", "hit_gain", "by_top_position"} <= set(e)
    assert e["hit"] > J["fewshot8"]["app"]["hit"] and "by_support_moved_to_middle" in J["mhr"]["arms"]["best"]
    assert "hit" not in J["longbench"]["arms"]["hash"] and "free" in J["mhr"]["verdict"]
    assert not res["A"] and "I" not in res

    sizes = {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out) if name.endswith(".jsonl")}
    main(args)
    assert sizes == {name: os.path.getsize(os.path.join(out, name)) for name in sizes}
