"""Figure 4 -- Generalization board: think-reduction at held accuracy, 5 benchmarks x 2 strengths.

Source: paper Table 2 (alpha25 headline; alpha10 gentle endpoints).
  benchmark                     | alpha10 cut | alpha25 cut | alpha25 Dacc (pp)
  unseen goldilocks holdout     |     16%     |     24%     |  -1.0
  AMC (cross-benchmark)         |     13%     |     24%     |  +0.9
  AIME24                        |     15%     |     24%     |  -2.0
  AIME25                        |     11%     |     22%     |  +2.7
  MATH500                       |     11%     |     20%     |  -0.4
All at held accuracy (see Table 2); |Dacc| <= 2pp except AIME25 (+2.7, accuracy UP).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import matplotlib.pyplot as plt
import numpy as np

S.set_style()

benches = ["goldilocks\nholdout", "AMC", "AIME24", "AIME25", "MATH500"]
a10 = [16, 13, 15, 11, 11]
a25 = [24, 24, 24, 22, 20]

x = np.arange(len(benches))
w = 0.38

fig, ax = plt.subplots(figsize=(7.8, 4.7))
b1 = ax.bar(x - w / 2, a10, w, color=S.OURS_LT, edgecolor=S.OURS, linewidth=0.8,
            label=r"gentle  ($\alpha$=10)")
b2 = ax.bar(x + w / 2, a25, w, color=S.OURS, edgecolor=S.OURS, linewidth=0.8,
            label=r"headline ($\alpha$=25)")

for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{int(r.get_height())}%", (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 2),
                    textcoords="offset points", color=S.INK)

ax.set_xticks(x)
ax.set_xticklabels(benches)
ax.set_ylim(0, 29)
ax.set_ylabel("think-token reduction (%)")
ax.set_title("Zero-shot generalization: 20 to 24% cut at held accuracy on five unseen benchmarks",
             loc="left", fontsize=11.5)
ax.legend(loc="upper right", ncol=2)
ax.grid(axis="x", visible=False)
fig.tight_layout()
S.save(fig, "fig4_generalization.png")
