"""Figure 3 -- Per-problem adaptivity: slack<->cut correlation with bootstrap 95% CI.

Source: paper Sec 6, per-problem adaptivity (N=100 holdout, 2000 bootstraps, math_verify).
  arm  | pooled think-cut | Pearson(slack, cut) [95% CI]
  a25  | -26.7%           | +0.70 [+0.25, +0.85]
  a10  | -16.9%           | +0.59 [+0.24, +0.79]
  constant-cut control (synthetic sanity check): r ~ +0.11, 95% CI spans 0.

The raw N=100 per-problem points live on the run volume, not in this repo,
so we plot the documented point estimates and bootstrap CIs rather than
inventing individual points. The claim the figure makes -- both real arms' CIs exclude 0
while the blunt-cut control straddles it -- reads directly off the intervals.
Layout: a clean interval plot on the left, and a numeric ledger (r [95% CI],
pooled cut) aligned to the same rows on the right, so the numbers do not crowd
the intervals.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import matplotlib.pyplot as plt

S.set_style()
# wide canvas at a modest \includegraphics width shrinks rendered text, so bump fonts
# here (per-figure, not in the shared style) to stay >= 9pt (`small`) on the page.
plt.rcParams.update({"axes.titlesize": 16, "axes.labelsize": 16,
                     "xtick.labelsize": 16, "ytick.labelsize": 16})

# (y, r, ci_lo, ci_hi, colour, pooled-cut)
arms = [
    (2, 0.70, 0.25, 0.85, S.OURS,    "-26.7%"),
    (1, 0.59, 0.24, 0.79, S.OURS_LT, "-16.9%"),
]
CTRL_R = 0.11  # constant-cut control; exact CI bounds not reported, only "spans 0"

fig, (axL, axR) = plt.subplots(
    1, 2, figsize=(7.8, 2.5),
    gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.05}, sharey=True)

# ---- LEFT: the interval plot (intervals only; numbers live in the ledger) ----
axL.axvspan(-0.35, 0.0, color=S.CTRL, alpha=0.07, zorder=0)
axL.axvline(0.0, ls="--", c=S.INK, lw=1.1, alpha=0.7, zorder=1)
axL.text(-0.18, 1.0, "no adaptivity", fontsize=14, c=S.CTRL,
         ha="center", va="center", rotation=90)
for y, r, lo, hi, col, cut in arms:
    axL.errorbar(r, y, xerr=[[r - lo], [hi - r]], fmt="o", ms=11, color=col,
                 ecolor=col, elinewidth=2.4, capsize=6, capthick=2.4, zorder=4)
axL.scatter([CTRL_R], [0], s=95, facecolors="none", edgecolors=S.BASE,
            linewidths=1.8, zorder=4)
axL.set_yticks([2, 1, 0])
axL.set_yticklabels(["halt\n" + r"$\alpha$=25", "halt\n" + r"$\alpha$=10",
                     "constant-cut\ncontrol"])
axL.set_ylim(-0.6, 3.0)
axL.set_xlim(-0.35, 1.0)
axL.set_xticks([0.0, 0.5, 1.0])
axL.set_xlabel("slack-to-cut correlation")
axL.grid(axis="y", visible=False)

# ---- RIGHT: the numeric ledger, row-aligned to the plot (sharey) ----
axR.axis("off")
axR.set_xlim(0, 1)
axR.text(0.02, 2.80, "Pearson r  [95% CI]", fontsize=14, fontweight="bold",
         c=S.INK, va="center")
for y, r, lo, hi, col, cut in arms:
    axR.text(0.02, y + 0.20, f"r = {r:+.2f}   [{lo:+.2f}, {hi:+.2f}]",
             fontsize=15, fontweight="bold", c=col, va="center")
    axR.text(0.02, y - 0.28, f"pooled cut {cut}", fontsize=14, c=S.BASE, va="center")
axR.text(0.02, 0 + 0.20, r"r $\approx$ +0.11", fontsize=15, c=S.BASE, va="center")
axR.text(0.02, 0 - 0.28, "95% CI spans 0", fontsize=14, c=S.BASE, va="center")

fig.suptitle("Per-problem adaptive, not a global cut", x=0.02, y=0.99,
             ha="left", fontsize=16, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.93])
S.save(fig, "fig3_adaptivity.png")
