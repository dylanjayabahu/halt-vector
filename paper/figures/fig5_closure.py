"""Figure 5 -- The halt closes a termination pathology (non-termination %, base vs ours).

Source: paper Sec 6.4 table (16k cap). Non-termination = fraction that never emits </think>.
  benchmark                | base non-term | ours non-term
  MATH500                  |      3%       |     1%
  train-24 (goldilocks)    |      5%       |     1%
  goldilocks holdout       |      7%       |     2%
  AMC                      |     11%       |     2%
  AIME24                   |     31%       |     6%
  AIME25                   |     38%       |     9%
Ordered by difficulty (ascending base non-termination). The gap grows with difficulty and
the halt closes it everywhere -- most on the two AIME sets (31-38% -> 6-9%).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import matplotlib.pyplot as plt
import numpy as np

S.set_style()
# wide canvas at a modest \includegraphics width shrinks rendered text, so bump fonts
# here (per-figure, not in the shared style) to stay >= 9pt (`small`) on the page.
plt.rcParams.update({"axes.titlesize": 16, "axes.labelsize": 16,
                     "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16})

benches = ["MATH500", "train-24", "goldi. holdout", "AMC", "AIME24", "AIME25"]
base = [3, 5, 7, 11, 31, 38]
ours = [1, 1, 2, 2, 6, 9]

x = np.arange(len(benches))
w = 0.38

fig, ax = plt.subplots(figsize=(7.6, 3.2))
b1 = ax.bar(x - w / 2, base, w, color=S.CTRL, alpha=0.85, edgecolor=S.CTRL, linewidth=0.8,
            label="base model")
b2 = ax.bar(x + w / 2, ours, w, color=S.OURS, edgecolor=S.OURS, linewidth=0.8,
            label="reconstruction (ours)")

# Nudge each pair's labels outward (base left, ours right) so the numbers on the
# short low-difficulty groups do not crowd each other.
for bars, dx in ((b1, -4), (b2, 4)):
    for r in bars:
        ax.annotate(f"{int(r.get_height())}%", (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha="center", va="bottom", fontsize=16, xytext=(dx, 2),
                    textcoords="offset points", color=S.INK)

ax.set_xticks(x)
ax.set_xticklabels(benches, rotation=18, ha="right")
ax.set_ylim(0, 42)
ax.set_ylabel("non-termination (%)")
ax.set_title("Halt fixes non-termination, worst on hard sets", loc="left")
ax.text(0.0, 40.5, "harder benchmarks " + r"$\longrightarrow$", fontsize=16, c=S.BASE, va="top")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90))
ax.grid(axis="x", visible=False)
fig.tight_layout()
S.save(fig, "fig5_closure.png")
