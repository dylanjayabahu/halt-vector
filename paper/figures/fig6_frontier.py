"""Figure 6 -- Efficiency frontier: recon (ours) vs length-penalty RL and DEER.

All on DeepSeek-R1-Distill-Qwen-7B. x = think-token reduction % (more right = more compression);
y = accuracy change (pp) vs each method's OWN base; grey band = +/-2pp held accuracy.

One operating point per method-benchmark (recon at its headline alpha=25; the alpha sweep / tunability
lives in Figures 2 and 4, so it is not repeated here). "goldi. holdout" is the disjoint held-out
goldilocks set; the other four are public benchmarks. Because AMC/AIME24/MATH500/holdout appear in both
the recon and DEER series, the same-benchmark accuracy-at-equal-compression comparison reads directly.

Sources (no jobs; hardcoded):
  - recon (ours): paper Table 2 (alpha=25 headline operating point per benchmark).
  - length-penalty RL (Arora & Zanette, 2025): published own-eval numbers.
  - DEER: in-house replication, same math_verify grader, greedy/n=1, base lambda=0.95,
    fair Delta vs a greedy never-exit base.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import matplotlib.pyplot as plt

S.set_style()

# recon (ours), headline alpha=25 operating point per held-out benchmark: (think_cut%, dacc_pp)
recon = {
    "AMC":            (24, 0.9),
    "AIME24":         (24, -2.0),
    "AIME25":         (22, 2.7),
    "MATH500":        (20, -0.4),
    "goldi. holdout": (24, -1.0),
}
recon_off = {"AMC": (11, 4), "AIME24": (11, -9), "AIME25": (0, 13),
             "MATH500": (-3, -15), "goldi. holdout": (11, -2)}
recon_ha = {"AMC": "left", "AIME24": "left", "AIME25": "center",
            "MATH500": "right", "goldi. holdout": "left"}
lenrl = [("MATH", 36, -2.2), ("AIME24", 27, -4.0)]
deer = [("goldi. holdout", 64.0, 5.0), ("MATH500", 54.1, -4.0), ("AMC", 40.2, -8.4), ("AIME24", 26.2, -6.7)]

fig, ax = plt.subplots(figsize=(6.2, 3.7))

# held-accuracy band + zero line
ax.axhspan(-2, 2, color=S.BAND, alpha=0.07, zorder=0)
ax.axhline(0, ls="--", c=S.INK, lw=1.0, alpha=0.6, zorder=1)
ax.text(69.5, 1.85, r"$\pm$2pp: held accuracy", fontsize=11, c=S.OURS, ha="right", va="top")

# recon (ours), one headline point per benchmark
rx = [p[0] for p in recon.values()]; ry = [p[1] for p in recon.values()]
ax.scatter(rx, ry, s=100, c=S.OURS, zorder=5, label="reconstruction (ours)")
for bench, (x, y) in recon.items():
    dx, dy = recon_off[bench]
    ax.annotate(bench, (x, y), fontsize=11, c=S.OURS, fontweight="bold",
                xytext=(dx, dy), textcoords="offset points", ha=recon_ha[bench])

# length-penalty RL (published)
ax.scatter([p[1] for p in lenrl], [p[2] for p in lenrl], marker="^", s=110, c=S.LENRL,
           zorder=5, label="length-penalty RL")
for lbl, x, y in lenrl:
    ax.annotate(lbl, (x, y), fontsize=11, c=S.LENRL, xytext=(7, -3), textcoords="offset points")

# DEER (in-house, same grader)
ax.scatter([p[1] for p in deer], [p[2] for p in deer], marker="D", s=90, c=S.DEER,
           zorder=5, label="DEER (same grader)")
for lbl, x, y in deer:
    ax.annotate(lbl, (x, y), fontsize=11, c=S.DEER, fontweight="bold",
                xytext=(7, 3), textcoords="offset points")

ax.set_xlim(8, 82)
ax.set_ylim(-9.8, 8.4)
ax.set_xlabel("think-token reduction (%)")
ax.set_ylabel(r"$\Delta$acc vs own base (pp)")
ax.set_title("Efficiency frontier", loc="left", fontsize=15)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
          frameon=False, prop={"size": 12}, handletextpad=0.4, columnspacing=1.1)
fig.tight_layout()
S.save(fig, "fig6_frontier.png")
