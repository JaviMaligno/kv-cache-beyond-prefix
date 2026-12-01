"""Every number the article quotes, recomputed from the raw result shards."""
import json, glob, sys, statistics as st
import numpy as np
D = sys.argv[1]
A = [json.loads(l) for f in sorted(glob.glob(f"{D}/A_shard*.jsonl")) for l in open(f)]
B1 = [json.loads(l) for f in sorted(glob.glob(f"{D}/B1_shard*.jsonl")) for l in open(f)]
B2 = [json.loads(l) for f in sorted(glob.glob(f"{D}/B2_shard*.jsonl")) for l in open(f)]
out = {}
prim = lambda r: r.get("answer_in_context", True) and not r.get("yes_no", False)
for ds in ("hotpotqa", "2wikimqa"):
    it = [r for r in A if r["dataset"] == ds and prim(r)]
    arms = list(it[0]["arms"])
    out[ds] = {"n": len(it), "n_all": sum(r["dataset"] == ds for r in A),
               "ctx_mean": float(np.mean([r["ctx_tokens"] for r in A if r["dataset"] == ds])) if "ctx_tokens" in A[0] else None,
               "chunks_mean": float(np.mean([r.get("n_chunks", 0) for r in A if r["dataset"] == ds])),
               "arms": {a: {"f1": float(np.mean([r["arms"][a]["f1"] for r in it])),
                            "rec": float(np.mean([r["arms"][a]["frac_recomputed"] for r in it])),
                            "same_text": float(np.mean([r["arms"][a].get("same_text", 0) for r in it]))} for a in arms}}
    # per-layer K/V cosine distance profile (all items of this dataset)
    for a in ("naive", "rerot", "epic16", "blend15"):
        kd = np.array([r["arms"][a]["kdist"] for r in A if r["dataset"] == ds])
        vd = np.array([r["arms"][a]["vdist"] for r in A if r["dataset"] == ds])
        out[ds]["arms"][a]["kdist_layers"] = [round(float(x), 4) for x in kd.mean(0)]
        out[ds]["arms"][a]["vdist_layers"] = [round(float(x), 4) for x in vd.mean(0)]
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "arms"} for k, v in out.items()}, indent=1))
for ds in out:
    print(ds, {a: (round(v["f1"], 3), round(v["rec"], 3), round(v["same_text"], 2)) for a, v in out[ds]["arms"].items()})
    for a in ("naive", "rerot", "blend15"):
        print("  ", a, "K", out[ds]["arms"][a]["kdist_layers"][:4], "...", out[ds]["arms"][a]["kdist_layers"][-3:])
        print("  ", a, "V", out[ds]["arms"][a]["vdist_layers"][:4], "...", out[ds]["arms"][a]["vdist_layers"][-3:])
print("B1 n", len(B1), "ctx", {c: B1[0]["conditions"][c]["ctx_tokens"] for c in B1[0]["conditions"]})
print("B2 rows", len(B2), sorted({(r["k"], r["seed"]) for r in B2}), "n items", B2[0]["n"])
json.dump(out, open(f"{D}/../article_numbers.json", "w"), indent=1)
