"""Tiny end-to-end smoke: A, B1, B2 through all arms on CPU, then a rerun that must
resume (append nothing). Slow (~3-4 min); skip with KVREUSE_SKIP_SMOKE=1."""

import json
import os

import pytest

from kvreuse.arms import ARMS_A, ARMS_B1, ARMS_B2
from kvreuse.data import B1_CONDITIONS
from kvreuse.run import main

pytestmark = pytest.mark.skipif(os.environ.get("KVREUSE_SKIP_SMOKE") == "1", reason="smoke skipped")


def _lines(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def test_smoke_end_to_end_and_resume(tmp_path):
    out = str(tmp_path / "res")
    args = ["--exp", "A,B1,B2", "--model", os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            "--device", "cpu", "--n-a", "1", "--n-b1", "1", "--n-b2", "2", "--b2-k", "16",
            "--b2-seeds", "0,1", "--max-ctx", "600", "--out", out]
    main(args)
    a = _lines(os.path.join(out, "A_shard0of1.jsonl"))
    b1 = _lines(os.path.join(out, "B1_shard0of1.jsonl"))
    b2 = _lines(os.path.join(out, "B2_shard0of1.jsonl"))
    assert len(a) == 2 and all(set(r["arms"]) == set(ARMS_A) for r in a)
    assert len(b1) == 1 and set(b1[0]["conditions"]) == set(B1_CONDITIONS)
    assert all(set(c["arms"]) == set(ARMS_B1) for c in b1[0]["conditions"].values())
    assert sorted(r["arm"] for r in b2) == sorted(ARMS_B2 * 2)  # 2 orderings
    for r in a:
        full, pre = r["arms"]["full"], r["arms"]["prefix"]
        assert pre["pred"] == full["pred"] and max(pre["kdist"]) < 1e-5  # exact prefix reuse
        assert r["arms"]["rerot"]["kdist"][0] < 1e-5 < r["arms"]["naive"]["kdist"][0]
        print(f"\n[smoke] {r['key']}: " + ", ".join(f"{k}={v['f1']:.2f}" for k, v in r["arms"].items()))
    for r in a:
        for arm, x in r["arms"].items():
            assert {"kl_full", "lp_full_top1", "top1_agree", "same_text", "tf_lp_full", "nonfinite"} <= set(x)
        assert r["arms"]["full"]["kl_full"] < 1e-6 and r["arms"]["full"]["same_text"]
    for c in b1[0]["conditions"].values():
        assert c["arms"]["full"]["frac_recomputed"] == 1.0
    assert b1[0]["conditions"]["answer_first"]["answer_doc_index"] == 0
    assert b1[0]["conditions"]["answer_first"]["arms"]["rerot"]["frac_recomputed"] > 0  # bridge computed online
    for r in b2:
        assert {"accuracy_lenient", "well_formed_rate", "n_nonfinite"} <= set(r)
        assert all("\n" not in it["raw"].strip() for it in r["items"])  # newline stop
        print(f"[smoke] B2 {r['key']}: acc={r['accuracy']:.2f} lenient={r['accuracy_lenient']:.2f} "
              f"wf={r['well_formed_rate']:.2f} recomputed={r['frac_recomputed']:.3f}")
    from kvreuse.analyze import analyze, report
    res = analyze([out])
    report(res)
    assert res["A"] and res["B1"]["did"] and res["B2"]["pooled"]
    sizes = {f: os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".jsonl")}
    main(args)  # resume: everything is done, nothing appended
    assert sizes == {f: os.path.getsize(os.path.join(out, f)) for f in sizes}
