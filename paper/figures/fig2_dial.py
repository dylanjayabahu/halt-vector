"""Figure 2 -- The steering-strength dial (accuracy vs think-reduction, comp + anchor).

Source: paper Sec 6, the tunable dial (alpha in {10,25,40,50}, hold/attn, both sets).
  compressible base 0.812 acc / 6516 think; anchor base 0.719 acc / 4812 think.
  alpha | comp acc | comp think-cut | anchor acc | anchor think-cut
   10   | 0.833    | -11%           | 0.719      | +2%  (i.e. -2% reduction)
   25   | 0.792    | -25%           | 0.750      | -13%
   40   | 0.781    | -27%           | 0.812      | -19%
   50   | 0.740    | -31%           | 0.750      | -21%

Why alpha=25 is the headline operating point (the honest story):
  - PRIMARY (the elbow): compression returns saturate at alpha=25. Stronger settings buy at most
    6 more points of think-reduction (alpha40 adds only +2, alpha50 +6) while accuracy keeps sliding.
  - GUARDRAIL: as a conservative check we take the most aggressive setting whose accuracy stays within
    ~2pp of base, which is on the order of the cross-seed accuracy sd (2.6pp over 3 seeds).
  - CAVEAT: these accuracy differences are NOT statistically resolvable at n = 24 x 4 = 96 (binomial
    sampling SE ~4pp, the dominant noise source), so alpha=25 is a conservative choice, not a claim that
    stronger settings significantly hurt accuracy. There is no accuracy "knee"; the curve is monotonic.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import matplotlib.pyplot as plt

S.set_style()

# (steering strength, think-reduction %, accuracy)
comp = [(10, 11, 0.833), (25, 25, 0.792), (40, 27, 0.781), (50, 31, 0.740)]
anch = [(10, -2, 0.719), (25, 13, 0.750), (40, 19, 0.812), (50, 21, 0.750)]
COMP_BASE, ANCH_BASE = 0.812, 0.719
GUARD = 0.02  # +/-2pp conservative guardrail (~1 cross-seed sd), NOT the definition of the knee

fig, ax = plt.subplots(figsize=(7.6, 5.2))

# +/-2pp guardrail band around the compressible base
ax.axhspan(COMP_BASE - GUARD, COMP_BASE + GUARD, color=S.OURS, alpha=0.06, zorder=0)
ax.text(34.6, COMP_BASE + GUARD, r"$\pm$2pp guardrail", fontsize=8, c=S.OURS,
        ha="right", va="bottom", alpha=0.85)

# base reference lines
ax.axhline(COMP_BASE, ls=(0, (5, 4)), lw=1.1, c=S.OURS, alpha=0.55)
ax.axhline(ANCH_BASE, ls=(0, (5, 4)), lw=1.1, c=S.BASE, alpha=0.7)
ax.text(34.6, COMP_BASE - 0.001, "compressible base", fontsize=8, c=S.OURS,
        ha="right", va="top", alpha=0.8)
ax.text(34.6, ANCH_BASE + 0.003, "anchor base", fontsize=8, c=S.BASE,
        ha="right", va="bottom", alpha=0.9)

# compressible trade-off curve (the halt firing where there is slack)
cx = [p[1] for p in comp]; cy = [p[2] for p in comp]
ax.plot(cx, cy, "-", c=S.OURS, lw=1.8, zorder=3)
ax.scatter(cx, cy, s=70, c=S.OURS, zorder=4, label="compressible set (early answer)")

# anchor curve (problems with no early answer point -- should not be cut); dashed = noisy reference
ax_ = [p[1] for p in anch]; ay = [p[2] for p in anch]
ax.plot(ax_, ay, ls=(0, (4, 3)), c=S.BASE, lw=1.4, alpha=0.7, zorder=3)
ax.scatter(ax_, ay, s=60, c="white", edgecolors=S.BASE, linewidths=1.6, zorder=4,
           marker="s", label="anchor set (no early answer)")

# alpha labels; alpha=25 is the headline operating point (a simple inline label, no leader line).
# The elbow and guardrail arguments live in the caption; the figure just marks the point.
comp_txt = {10: r"$\alpha$=10", 25: r"$\alpha$=25 (headline)", 40: r"$\alpha$=40", 50: r"$\alpha$=50"}
comp_off = {10: (0, 10), 25: (8, 12), 40: (-10, -11), 50: (10, -3)}
comp_ha = {10: "center", 25: "left", 40: "right", 50: "left"}
for a, x, y in comp:
    ax.annotate(comp_txt[a], (x, y), fontsize=8.5, c=S.OURS, fontweight="bold",
                ha=comp_ha[a], xytext=comp_off[a], textcoords="offset points")
anch_off = {10: (0, -16), 25: (0, -16), 40: (0, 12), 50: (0, -16)}
for a, x, y in anch:
    ax.annotate(fr"$\alpha$={a}", (x, y), fontsize=8.5, c=S.BASE, ha="center",
                xytext=anch_off[a], textcoords="offset points")

ax.set_xlim(-6, 35)
ax.set_ylim(0.70, 0.855)
ax.set_xlabel("think-token reduction (%)")
ax.set_ylabel("accuracy")
ax.set_title("Steering strength is a compression dial", loc="left")
ax.legend(loc="upper left", handletextpad=0.5)
fig.tight_layout()
S.save(fig, "fig2_dial.png")
