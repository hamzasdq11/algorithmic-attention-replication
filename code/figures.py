import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from core import gaussian_copula_overlap, max_turnover_given_rho
BLUE, ORANGE, GREY, TXT, TXT2, GRID = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 2, "savefig.dpi": 220})
import os; os.makedirs("figures", exist_ok=True)
S = json.load(open("out_screening/results.json")); H = json.load(open("out_held_out/results.json"))
AS = json.load(open("out_screening/addendum.json")); AH = json.load(open("out_held_out/addendum.json"))
NUM = {"fig1_contested_by_models": 1, "fig2_capacity": 2, "fig3_agreement_paradox": 3, "fig4_ensemble_size": 4, "fig5_minimax": 5}
def save(fig, name):
    for ax in fig.axes: ax.set_title("", loc="left")   # captions go in the manuscript text (Springer)
    n = NUM[name]
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight"); fig.savefig(f"figures/{name}.png", bbox_inches="tight")
    fig.savefig(f"figures/Fig{n}.eps", bbox_inches="tight"); fig.savefig(f"figures/Fig{n}.tif", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

# Fig 1 contested share vs number of models
bm = pd.DataFrame(AS["by_M"]); bh = pd.DataFrame(AH["by_M"])
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for c, col, lab in [(0.1, GREY, "10% capacity"), (0.2, BLUE, "20% capacity"), (0.5, ORANGE, "50% capacity")]:
    d = bm[bm.c == c]; ax.plot(d.M, d.contested_mean * 100, color=col)
    ax.text(d.M.iloc[-1] + .4, d.contested_mean.iloc[-1] * 100, lab, color=TXT, va="center", fontsize=8)
d = bh[bh.c == 0.2]; ax.plot(d.M, d.contested_mean * 100, color=BLUE, ls=":", lw=1.5)
ax.text(3, 72, "dotted line: held-out sample (12 models), 20%", color=TXT2, fontsize=8)
ax.set_xlabel("Number of plausible models"); ax.set_ylabel("Contested complaints (% of pool)")
ax.set_title("More plausible models, more complaints whose review depends on the model", loc="left", fontsize=9.5, color=TXT)
ax.set_xlim(2, 37); ax.set_ylim(0, 80); save(fig, "fig1_contested_by_models")

# Fig 2 chance-corrected agreement by capacity
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for R, col, lab, off in [(S, BLUE, "screening, 31 models", -.4), (H, GREY, "held-out, 12 models", .4)]:
    caps = [float(c) for c in R["study2"]["by_capacity"]]
    est = [R["study2"]["by_capacity"][str(c)]["chance_corrected_shared"]["est"] for c in caps]
    lo = [R["study2"]["by_capacity"][str(c)]["chance_corrected_shared"]["ci90"][0] for c in caps]
    hi = [R["study2"]["by_capacity"][str(c)]["chance_corrected_shared"]["ci90"][1] for c in caps]
    x = np.array(caps) * 100 + off
    ax.errorbar(x, est, yerr=[np.array(est) - lo, np.array(hi) - est], fmt="o", color=col, ms=5, capsize=0, lw=1.5, label=lab)
    ax.plot(x, est, color=col, lw=1)
ax.set_xlabel("Review capacity (% of complaints reviewed)"); ax.set_ylabel("Chance-corrected queue agreement")
ax.set_ylim(0, 1); ax.set_xticks([5, 10, 20, 30, 40, 50]); ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("Scarcer review capacity, more model-dependent queues", loc="left", fontsize=9.5, color=TXT)
save(fig, "fig2_capacity")

# Fig 3 rho vs turnover
p = pd.read_csv("out_screening/model_pairs.csv")
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.scatter(p.spearman, (1 - p.shared_20) * 100, s=10, color="#b3b3b3", lw=0, label="model pair (465)")
r = np.linspace(.3, .999, 200)
ax.plot(r, (1 - np.array([gaussian_copula_overlap(v, .2) for v in r])) * 100, color=BLUE, label="Gaussian-copula expectation")
ax.plot(r, max_turnover_given_rho(250, 50, r) / 50 * 100, color=ORANGE, lw=1.5, ls="--", label="largest not excluded (Proposition 1)")
ax.axvline(np.median(p.spearman), color=GREY, lw=.8, ls=":"); ax.text(np.median(p.spearman) - .01, 104, "median \u03c1 = 0.81", ha="right", fontsize=8, color=TXT2)
ax.set_xlabel("Spearman rank correlation between two models"); ax.set_ylabel("Queue turnover at 20% capacity (%)")
ax.set_ylim(0, 110); ax.set_xlim(.3, 1); ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_title("High rank agreement still swaps a third of the review queue", loc="left", fontsize=9.5, color=TXT)
save(fig, "fig3_agreement_paradox")

# Fig 4 ensemble size
e = pd.DataFrame(S["ensemble_size_curve"])
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for kind, col, lab in [("random", BLUE, "any models"), ("diverse", ORANGE, "one model per developer")]:
    d = e[e.kind == kind]; ax.plot(d.ensemble_size, d.turnover_mean * 100, "o-", color=col, ms=4, label=lab)
d = e[e.kind == "random"]; ax.fill_between(d.ensemble_size, d.q05 * 100, d.q95 * 100, color="#dbe8f8", lw=0)
ax.set_xlabel("Models per Borda ensemble"); ax.set_ylabel("Turnover between two disjoint ensembles (%)")
ax.set_ylim(0, 55); ax.legend(frameon=False, fontsize=8)
ax.set_title("Aggregation stabilizes queues, with diminishing returns", loc="left", fontsize=9.5, color=TXT)
save(fig, "fig4_ensemble_size")

# Fig 5 worst case by capacity
caps = [0.05, .1, .2, .3, .4, .5]; a = S["study4_5"]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ser = [("median single model", [a[str(c)]["single_model"]["worst_case_turnover_vs_other_models"]["median"] for c in caps], GREY, "-"),
       ("Borda, in sample", [a[str(c)]["borda"]["worst_case_turnover_vs_models"] for c in caps], ORANGE, "-"),
       ("minimax, in sample (irreducible)", [a[str(c)]["minimax_irreducible_worst_case_turnover"] for c in caps], BLUE, "-"),
       ("minimax, out of sample", [a[str(c)]["minimax"]["oos_worst"]["mean"] for c in caps], BLUE, ":")]
for lab, v, col, ls in ser: ax.plot(np.array(caps) * 100, np.array(v) * 100, ls, color=col, marker="o", ms=3.5, label=lab)
ax.set_xlabel("Review capacity (%)"); ax.set_ylabel("Worst-case turnover vs a plausible model (%)")
ax.set_ylim(0, 90); ax.set_xticks([5, 10, 20, 30, 40, 50]); ax.legend(frameon=False, fontsize=8)
ax.set_title("Minimax protects against tested models, not untested ones", loc="left", fontsize=9.5, color=TXT)
save(fig, "fig5_minimax")
print("ok")
