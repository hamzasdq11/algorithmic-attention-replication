"""Draw Figs. 3, 4 and 5 of the paper from results/ (no data are recomputed).
Usage: python figures/source/data_figures.py [output folder; default reproduced/paper_figures]
Lettering uses the first of TeX Gyre Heros, Helvetica, Arial or Liberation Sans that is installed."""
import json, os, sys
import matplotlib, numpy as np, pandas as pd
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code")); from core import gaussian_copula_overlap, max_turnover_given_rho
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reproduced", "paper_figures"); os.makedirs(OUT, exist_ok=True)
have = {e.name for e in fm.fontManager.ttflist}
FONT = next((n for n in ("TeX Gyre Heros", "Helvetica", "Arial", "Liberation Sans") if n in have), "DejaVu Sans")
BLUE, ORANGE, GREY, TXT, TXT2, GRID = "#1F5FA8", "#C8561B", "#8c8c8c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": FONT, "font.size": 9, "legend.fontsize": 8.5, "axes.edgecolor": GREY, "axes.labelcolor": TXT,
    "xtick.color": TXT, "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 2, "savefig.dpi": 300, "pdf.fonttype": 42})
res = lambda *p: os.path.join(ROOT, "results", *p)
S = json.load(open(res("screening", "results.json")))
AS = json.load(open(res("screening", "addendum.json"))); AH = json.load(open(res("held_out", "addendum.json")))

def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)

# Fig. 3: contested share vs number of models
bm = pd.DataFrame(AS["by_M"]); bh = pd.DataFrame(AH["by_M"])
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for c, col, lab in [(0.1, "#6E6E6E", "10% capacity"), (0.2, BLUE, "20% capacity"), (0.5, ORANGE, "50% capacity")]:
    d = bm[bm.c == c]; ax.plot(d.M, d.contested_mean * 100, color=col)
    ax.text(d.M.iloc[-1] + .4, d.contested_mean.iloc[-1] * 100, lab, color=TXT, va="center", fontsize=8.5)
d = bh[bh.c == 0.2]; ax.plot(d.M, d.contested_mean * 100, ls="", marker="o", ms=4.5, mfc="white", mec=TXT, mew=.9, zorder=5, label="held-out sample (12 models), 20% capacity"); ax.legend(frameon=False, loc="upper left", handletextpad=.2); ax.set_xticks([5,10,15,20,25,30])
ax.set_xlabel("Number of plausible models"); ax.set_ylabel("Contested complaints (% of pool)")
ax.set_xlim(2, 37); ax.set_ylim(0, 85); save(fig, "Fig3")

# Fig. 4: rho vs turnover
p = pd.read_csv(res("screening", "model_pairs.csv"))
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.scatter(p.spearman, (1 - p.shared_20) * 100, s=10, color="#b3b3b3", lw=0, label="model pair (465)")
r = np.linspace(.3, .999, 200)
ax.plot(r, (1 - np.array([gaussian_copula_overlap(v, .2) for v in r])) * 100, color=BLUE, label="Gaussian-copula expectation")
ax.plot(r, max_turnover_given_rho(250, 50, r) / 50 * 100, color=ORANGE, lw=1.5, ls="--", label="largest not excluded (Proposition 1)")
ax.axvline(np.median(p.spearman), color=GREY, lw=.8, ls=":"); ax.text(np.median(p.spearman) - .01, 104, "median \u03c1 = 0.81", ha="right", fontsize=8.5, color=TXT2)
ax.set_xlabel("Spearman rank correlation between two models"); ax.set_ylabel("Queue turnover at 20% capacity (%)")
ax.set_ylim(0, 110); ax.set_xlim(.3, 1); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
save(fig, "Fig4")

# Fig. 5: ensemble size
e = pd.DataFrame(S["ensemble_size_curve"])
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for kind, col, lab in [("random", BLUE, "any models"), ("diverse", ORANGE, "one model per developer")]:
    d = e[e.kind == kind]; ax.plot(d.ensemble_size, d.turnover_mean * 100, "o-", color=col, ms=4, label=lab)
d = e[e.kind == "random"]; ax.fill_between(d.ensemble_size, d.q05 * 100, d.q95 * 100, color="#DCE7F3", lw=0)
ax.set_xlabel("Models per Borda ensemble"); ax.set_ylabel("Turnover between two disjoint ensembles (%)")
ax.set_ylim(0, 55); ax.legend(frameon=False, fontsize=8.5)
save(fig, "Fig5")
print("Figs. 3-5 written to", OUT)
