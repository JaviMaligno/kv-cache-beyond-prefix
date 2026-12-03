"""Tiny end-to-end smoke of Experiment H on CPU, its analysis, and a rerun that must
resume (append nothing). Slow (~10 min); skip with KVREUSE_SKIP_SMOKE=1."""

import json
import os

import pytest

from kvreuse.primed import H_ARMS, H_ARMS_CORE
from kvreuse.run import main

pytestmark = pytest.mark.skipif(os.environ.get("KVREUSE_SKIP_SMOKE") == "1", reason="smoke skipped")


def test_smoke_h_and_resume(tmp_path):
    out = str(tmp_path / "res")
    args = ["--exp", "H", "--model", os.environ.get("KVREUSE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            "--device", "cpu", "--n-h", "2", "--n-h-full", "1", "--n-h-b2", "2", "--b2-k", "16", "--b2-seeds", "0",
            "--max-ctx", "400", "--out", out]
    main(args)
    with open(os.path.join(out, "H_shard0of1.jsonl")) as f:
        h = [json.loads(l) for l in f]
    full, core, b2 = ([r for r in h if r["part"] == p] for p in ("A", "A_core", "B2"))
    assert len(full) == len(core) == 2 and sorted(r["arm"] for r in b2) == sorted(H_ARMS)
    for r in full + core:
        arms = r["arms"]
        assert set(arms) == set(H_ARMS if r["part"] == "A" else H_ARMS_CORE)
        assert arms["primed_a"]["flops_frac"] == 0 and arms["primed_a"]["n_recomputed"] == 0
        assert arms["primed_a"]["vdist"][0] < 1e-5 < arms["primed_a"]["vdist"][2]     # layer 0 has no context
        if r["part"] == "A":
            assert arms["primed_a_blend15"]["flops_frac"] == pytest.approx(arms["shared_blend15"]["flops_frac"])
            assert all(arms[a]["flops_frac"] == 0 for a in ("primed_a30", "primed_a300", "primed_b", "primed_c"))
        print(f"\n[smoke H] {r['key']}: layer-mean V distance to full "
              + ", ".join(f"{a} {sum(v['vdist']) / len(v['vdist']):.4f}" for a, v in arms.items() if a != "full")
              + " | F1 " + ", ".join(f"{a} {v['f1']:.2f}" for a, v in arms.items()))
    for r in b2:
        print(f"[smoke H] {r['key']}: acc {r['accuracy']:.2f} flops {r['flops_frac']:.2f} "
              f"V dist {sum(r['vdist']) / len(r['vdist']):.4f}")

    from kvreuse.analyze import analyze, report
    res = analyze([out])
    report(res)
    H = res["H"]
    pooled = H["A"]["all"]["pooled"]
    assert pooled["n"] == 4 and pooled["arms"]["primed_a"]["n"] == 4 and pooled["arms"]["primed_c"]["n"] == 2
    assert pooled["contrasts"]["primed_a - rerot"]["primary"] and "supported" in pooled["contrasts"]["primed_a - rerot"]
    assert pooled["contrasts"]["primed_a - shared"]["n"] == 4 and pooled["contrasts"]["primed_c - primed_a"]["n"] == 2
    assert H["B2"]["contrasts"]["primed_b - shared"]["primary"] and "k16" in H["B2"]["contrasts"]["primed_b - shared"]
    assert not res["A"] and "F" not in res

    sizes = {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out) if name.endswith(".jsonl")}
    main(args)
    assert sizes == {name: os.path.getsize(os.path.join(out, name)) for name in sizes}
