"""Conceptual model (Fig. 1 of the paper). Usage: python figures/conceptual_model.py OUTDIR"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

W, H = 6.85, 3.98                      # inches, Springer double-column width
BLK, GRY, MID = "#1a1a1a", "#555555", "#8c8c8c"
ACC, ACCL = "#1f5fa8", "#e9f0f8"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42})

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def rect(x, y, w, h, fc="white", ec=BLK, lw=0.8, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, joinstyle="miter"))


def label_box(x, y, w, h, title, lines, fc="white", ec=BLK, lw=0.8, ls="-", tcol=BLK):
    rect(x, y, w, h, fc, ec, lw, ls)
    ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=tcol)
    ax.text(x + w / 2, y + h - 0.32, lines, ha="center", va="top", fontsize=7.1, color=GRY, linespacing=1.3)


def arrow(p, q, ls="-", color=BLK, both=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=("<|-|>" if both else "-|>"), mutation_scale=7,
                                 lw=0.8, color=color, ls=ls, shrinkA=0, shrinkB=0))


def tag(x, y, s, color=BLK, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=6.8, color=color, fontstyle="italic",
            bbox=dict(fc="white", ec="none", pad=0.6))


# column headings
LX, LW = 0.04, 1.76
CX, CW, CY, CH = 2.25, 2.35, 0.92, 2.62
RX, RW = 5.09, 1.70
for x, t in [(LX + LW / 2, "Organizational design choices"), (CX + CW / 2, "Attentional structure"), (RX + RW / 2, "Consequences")]:
    ax.text(x, H - 0.11, t, ha="center", va="top", fontsize=8.0, color=BLK)
ax.plot([0.06, W - 0.06], [H - 0.30, H - 0.30], color=MID, lw=0.5)

# left column: design choices
LH = 0.76
yA, yB, yC = 2.72, 1.84, 0.96
label_box(LX, yA, LW, LH, "Sanctioned configurations", "breadth set by approval rules:\nmodels, prompts, readouts")
label_box(LX, yB, LW, LH, "Review capacity", "share of cases that can\nreach reviewers, k / N")
label_box(LX, yC, LW, LH, "Delegation design", "single model, aggregation, or\nrouting contested cases\nto people")

# centre: focal construct
rect(CX, CY, CW, CH, fc=ACCL, ec=ACC, lw=1.3)
mx = CX + CW / 2
ax.text(mx, CY + CH - 0.13, "Attention contingency", ha="center", va="top", fontsize=9.2, fontweight="bold", color=ACC)
ax.text(mx, CY + CH - 0.37, "dependence of a case's access to\nreview on configuration choices\nthat the organization treats\nas interchangeable",
        ha="center", va="top", fontsize=7.0, color=BLK, fontstyle="italic", linespacing=1.3)
ax.plot([CX + 0.12, CX + CW - 0.12], [CY + 1.62, CY + 1.62], color=ACC, lw=0.5)
ax.text(CX + 0.15, CY + 1.53, "Case level", ha="left", va="top", fontsize=7.2, fontweight="bold", color=BLK)
ax.text(CX + 0.15, CY + 1.34, "selection frequency " r"$A_i(k)$;" "\nexposure " r"$A_i(1-A_i)$", ha="left", va="top", linespacing=1.4, fontsize=7.0, color=BLK)
sx, sw, sy, sh = CX + 0.15, CW - 0.30, CY + 0.84, 0.11
for a_, b_, c in [(0, .28, "#c9ced4"), (.28, .80, "#9dbfe3"), (.80, 1, ACC)]:
    ax.add_patch(Rectangle((sx + a_ * sw, sy), (b_ - a_) * sw - 0.015, sh, fc=c, ec="none"))
for xm, t in [(.14, r"$A_i=0$"), (.54, r"$0<A_i<1$ (contested)"), (.90, r"$A_i=1$")]:
    ax.text(sx + xm * sw, sy - 0.035, t, ha="center", va="top", fontsize=6.5, color=GRY)
ax.text(CX + 0.15, CY + 0.52, "Organization level", ha="left", va="top", fontsize=7.2, fontweight="bold", color=BLK)
ax.text(CX + 0.15, CY + 0.33, "share of contested cases;\nexpected queue turnover (Lemma 1)", ha="left", va="top",
        fontsize=7.0, color=BLK, linespacing=1.3)

# right column: consequences
RH = 0.90
yD, yE = 2.60, 1.24
label_box(RX, yD, RW, RH, "Arbitrary allocation", "access to review settled by\nan incidental configuration\nchoice, not by criteria")
label_box(RX, yE, RW, RH, "Attention robustness", "invariance of the queue\nacross sanctioned choices:\n" r"$\kappa_c$, irreducible" "\nworst-case turnover")

# bottom: governance instrument
GX, GW, GY, GH = CX, CW, 0.04, 0.56
rect(GX, GY, GW, GH, ec=MID, ls=(0, (3, 2)))
ax.text(GX + GW / 2, GY + GH - 0.09, "Agreement statistics used\nfor approval", ha="center", va="top", fontsize=7.4, linespacing=1.15, fontweight="bold", color=BLK)
ax.text(GX + GW / 2, GY + GH - 0.40, r"rank correlation, Kendall's $W$, reliability", ha="center", va="top", fontsize=6.8, color=GRY)

# arrows: design choices -> contingency (horizontal), labels above
gx = (LX + LW + CX) / 2
for y, t in [(yA + LH / 2, "TP1 (+)"), (yB + LH / 2, "TP2 (−)"), (yC + LH / 2, "TP4 (−)")]:
    arrow((LX + LW, y), (CX, y))
    ax.text(gx, y + 0.07, t, ha="center", va="bottom", fontsize=7.4, fontstyle="italic", color=BLK)
ax.text(gx, yC + LH / 2 - 0.07, "bounded", ha="center", va="top", fontsize=6.5, color=GRY)
# contingency -> consequences
hx = (CX + CW + RX) / 2
for y, t in [(yD + RH / 2, "(+)"), (yE + RH / 2, "(−)")]:
    arrow((CX + CW, y), (RX, y))
    ax.text(hx, y + 0.07, t, ha="center", va="bottom", fontsize=7.4, fontstyle="italic", color=BLK)
# agreement statistics <-> contingency (weak correspondence)
arrow((mx, GY + GH), (mx, CY), ls=(0, (2.5, 1.5)), color=MID, both=True)
ax.text(mx + 0.07, (GY + GH + CY) / 2, "TP3: weak correspondence", ha="left", va="center", fontsize=6.9, fontstyle="italic", color=GRY)

if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    fig.savefig(f"{out}/conceptual_model.pdf"); fig.savefig(f"{out}/conceptual_model.png", dpi=300)
    print("ok")
