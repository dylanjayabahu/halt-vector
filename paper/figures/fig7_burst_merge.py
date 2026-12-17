"""Figure 7 -- Burst-merge scales the data safely (think-cut vs number of merged bursts).

Source: paper Sec 7 burst-merge table (each burst = 24 disjoint problems, LoRA patches averaged
in weight space; n=8, math_verify).
  bursts | problems | holdout think-cut (acc) | AMC think-cut (acc)
    1    |    24    | 22.0% (0.819)           | 24.2% (0.822)
    2    |    48    | 24.2% (0.811)           | 26.6% (0.809)
    3    |    72    | 24.3% (0.824)           | 25.8% (0.839)
    4    |    96    | 23.8% (0.816)           | 26.1% (0.809)
    5    |   120    | 24.7% (0.805)           | 23.8% (0.810)
    6    |   144    | 24.9% (0.825)           | 26.2% (0.815)
Reference: the ERODED single run (150 problems, 12 epochs) runs 0.2% LONGER than base, a -0.2% think-cut
(Sec 7, erosion). Burst-merge stays flat and robust out to 144 problems -- a demonstration
that more data can be used safely, not a rising scaling law.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import matplotlib.pyplot as plt

S.set_style()

bursts = [1, 2, 3, 4, 5, 6]
probs = [24, 48, 72, 96, 120, 144]
holdout = [22.0, 24.2, 24.3, 23.8, 24.7, 24.9]
amc = [24.2, 26.6, 25.8, 26.1, 23.8, 26.2]
ERODED = -0.2  # 150-problem single run, 12 epochs; n=4 holdout read, 6631 vs base 6617 think-tokens (0.2% longer)

fig, ax = plt.subplots(figsize=(5.2, 3.2))

# robust band (visual guide around the sustained ~24% level)
ax.axhspan(22, 27, color=S.BAND, alpha=0.06, zorder=0)

ax.plot(bursts, holdout, "-o", c=S.OURS, ms=8, zorder=4, label="holdout")
ax.plot(bursts, amc, "-s", c=S.OURS_LT, ms=7, zorder=4, label="AMC")

# eroded single-run reference
ax.axhline(ERODED, ls=(0, (5, 3)), c=S.CTRL, lw=1.6, zorder=3)
ax.annotate("eroded single run (150 problems, 12 epochs): \u22120.2%",
            (6, ERODED), fontsize=9.5, c=S.CTRL, fontweight="bold",
            ha="right", va="bottom", xytext=(0, 3), textcoords="offset points")

# secondary x labels: problems
ax.set_xticks(bursts)
ax.set_xticklabels([str(b) for b in bursts])
ax.set_xlim(0.6, 6.4)
ax.set_ylim(-1.5, 30)
ax.set_xlabel("number of merged 24-problem bursts")
ax.set_ylabel("think-cut at held accuracy (%)")
ax.set_title("Burst-merge scales data safely", loc="left", fontsize=12)
ax.legend(loc="center right")
ax.grid(axis="x", visible=False)
fig.tight_layout()
S.save(fig, "fig7_burst_merge.png")
