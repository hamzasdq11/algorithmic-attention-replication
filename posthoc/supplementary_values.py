"""Values reported in the paper that the v1.0.0 scripts did not write out (added in v1.1.0):
variance shares (Sections 4 and 5), Table 4, the log-linear fit of Section 4.1, digit mass (Section 3.4).
These are descriptive recomputations from the same ratings; they test nothing new."""
import json, os
import numpy as np
from common import ROOT, ratings, outdir
from core import gaussian_copula_overlap, max_turnover_given_rho

d = ratings(); out = {"variance_shares_percent": {}}

def variance_shares(X):
    """Expected-mean-squares estimates for a fully crossed complaint x model x prompt design, one rating per cell."""
    c, m, p = X.shape; g = X.mean()
    a, b, e = X.mean((1, 2)), X.mean((0, 2)), X.mean((0, 1))
    A, E, B = X.mean(2), X.mean(1), X.mean(0)
    Mc = m*p*((a-g)**2).sum()/(c-1); Mm = c*p*((b-g)**2).sum()/(m-1); Mp = c*m*((e-g)**2).sum()/(p-1)
    cm = p*((A-a[:, None]-b+g)**2).sum()/((c-1)*(m-1))
    cp = m*((E-a[:, None]-e+g)**2).sum()/((c-1)*(p-1))
    mp = c*((B-b[:, None]-e+g)**2).sum()/((m-1)*(p-1))
    r = ((X-A[:, :, None]-E[:, None]-B+a[:, None, None]+b[:, None]+e-g)**2).sum()/((c-1)*(m-1)*(p-1))
    v = {"complaint": (Mc-cm-cp+r)/(m*p), "model": (Mm-cm-mp+r)/(c*p), "complaint_x_model": (cm-r)/p,
         "prompt": (Mp-cp-mp+r)/(c*m), "complaint_x_prompt": (cp-r)/m, "model_x_prompt": (mp-r)/c, "residual": r}
    v = {k: max(x, 0) for k, x in v.items()}; t = sum(v.values())
    return {k: 100*x/t for k, x in v.items()}

for s in ["screening", "held_out"]:
    w = d[d["sample"] == s].pivot_table(index=["complaint_id", "model"], columns="prompt_id", values="expected_score")
    X = w.values.reshape(w.index.levels[0].size, w.index.levels[1].size, w.shape[1])
    assert not np.isnan(X).any()
    out["variance_shares_percent"][s] = variance_shares(X)

out["table4_percent"] = {f"{r:.2f}": {**{f"turnover_{int(100*c)}": 100*float(1-gaussian_copula_overlap(r, c)) for c in (.05, .1, .2, .5)},
                                      "max_not_excluded_20": 100*float(max_turnover_given_rho(250, 50, r))/50} for r in (.7, .8, .9, .95, .99)}

by_M = [x for x in json.load(open(os.path.join(ROOT, "results", "screening", "addendum.json")))["by_M"] if x["c"] == 0.2]
x = np.log2([z["M"] for z in by_M]); y = np.array([100*z["contested_mean"] for z in by_M])
b, a = np.polyfit(x, y, 1)
out["contested_share_vs_log2_models"] = {"points_per_doubling": float(b), "intercept": float(a), "r2": float(np.corrcoef(x, y)[0, 1]**2)}

g = d[d["sample"] == "screening"].groupby("model").digit_mass.mean()
out["digit_mass_screening"] = {"models_above_0.99": int((g > .99).sum()), "lowest_model": g.idxmin(), "lowest_model_mean": float(g.min()),
                               "min_mean_all_samples": float(d.groupby(["sample", "model"]).digit_mass.mean().min()), "min_single_rating": float(d.digit_mass.min()),
                               "min_single_rating_screening": float(d[d["sample"] == "screening"].digit_mass.min())}
json.dump(out, open(os.path.join(outdir(), "supplementary_values.json"), "w"), indent=1); print("supplementary_values.json written")
