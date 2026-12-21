"""Post-freeze addendum (written after the frozen runs; does not change any frozen result).
1) complaint-only bootstrap for statistics that depend on the number of distinct models
   (class counts, contested share, union inflation): a two-way bootstrap that resamples
   models lowers the number of distinct models and biases these downward.
2) contested share and union inflation as a function of the number of models M (subsampling).
Usage: python3 addendum.py screening|held_out OUTDIR"""
import sys, json, numpy as np, pandas as pd
from core import *
from load import load
SAMPLE, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(20261222)
df, fam, rel = load()
d = df[df["sample"] == SAMPLE]
X = d.groupby(["complaint_id", "model"]).expected_score.mean().unstack().values
N, M = X.shape
CAPS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
def stats(Xb, c):
    k = kcap(N, c); A = topk(Xb, k).mean(1)
    return {"contested": np.mean((A > 0) & (A < 1)), "consensus_priority_n": (A == 1).sum(),
            "model_dependent_exclusion_n": ((A > 0) & (A < .5)).sum(),
            "model_sensitive_n": ((A >= .5) & (A < 1)).sum(), "union_over_k": (A > 0).sum() / k}
res = {"complaint_bootstrap": {}, "by_M": []}
for c in CAPS:
    pt = stats(X, c); bs = [stats(X[rng.integers(0, N, N)], c) for _ in range(1000)]
    res["complaint_bootstrap"][str(c)] = {k_: {"est": float(pt[k_]), "ci90": [float(np.quantile([b[k_] for b in bs], q)) for q in (.05, .95)]} for k_ in pt}
for m in range(2, M + 1):
    for c in [0.1, 0.2, 0.5]:
        v = [stats(X[:, rng.choice(M, m, replace=False)], c) for _ in range(200 if m < M else 1)]
        res["by_M"].append({"M": m, "c": c, "contested_mean": float(np.mean([x["contested"] for x in v])),
                            "union_over_k_mean": float(np.mean([x["union_over_k"] for x in v])),
                            "consensus_priority_share_of_k": float(np.mean([x["consensus_priority_n"] for x in v]) / kcap(N, c))})
json.dump(res, open(f"{OUT}/addendum.json", "w"), indent=1, default=float)
for c in ["0.05","0.2","0.5"]: print(c, {k:(round(v['est'],3),[round(x,3) for x in v['ci90']]) for k,v in res['complaint_bootstrap'][c].items()})
for r in res["by_M"]:
    if r["c"]==0.2 and r["M"] in (2,4,8,12,16,24,31): print(r)
