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
            "--b2-seeds", "0", "--max-ctx", "600", "--out", out]
    main(args)
    a = _lines(os.path.join(out, "A_shard0of1.jsonl"))
    b1 = _lines(os.path.join(out, "B1_shard0of1.jsonl"))
    b2 = _lines(os.path.join(out, "B2_shard0of1.jsonl"))
    assert len(a) == 2 and all(set(r["arms"]) == set(ARMS_A) for r in a)
    assert len(b1) == 1 and set(b1[0]["conditions"]) == set(B1_CONDITIONS)
    assert all(set(c["arms"]) == set(ARMS_B1) for c in b1[0]["conditions"].values())
    assert sorted(r["arm"] for r in b2) == sorted(ARMS_B2)
    for r in a:
        full, pre = r["arms"]["full"], r["arms"]["prefix"]
        assert pre["pred"] == full["pred"] and max(pre["kdist"]) < 1e-5  # exact prefix reuse
        assert r["arms"]["rerot"]["kdist"][0] < 1e-5 < r["arms"]["naive"]["kdist"][0]
        print(f"\n[smoke] {r['key']}: " + ", ".join(f"{k}={v['f1']:.2f}" for k, v in r["arms"].items()))
    for r in b2:
        print(f"[smoke] B2 {r['key']}: acc={r['accuracy']:.2f} recomputed={r['frac_recomputed']:.3f}")
    sizes = {f: os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".jsonl")}
    main(args)  # resume: everything is done, nothing appended
    assert sizes == {f: os.path.getsize(os.path.join(out, f)) for f in sizes}
