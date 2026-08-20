"""Figure 1 -- Off-axis drift separates the reconstruction and scalar-projection objectives.

DATA-BACKED (was conceptual before the camera-ready). Each point is one trained arm, measured
teacher-forced on think tokens at layer 18 with the adapter on and with it off. Because LoRA sits
on layers 0..18 only, the adapter-off layer-18 activation IS the base activation, so the pair is
exact and needs no generation.

  x = achieved on-axis movement, p50, in units of alpha/100
  y = off-axis drift ||h_perp - h_perp_base||, p50, per unit steer magnitude (alpha/100)*||h_bar||

The two rays are lines of constant drift/on-axis ratio, computed from the points themselves: the
reconstruction family's worst (champion) and the scalar family's best (m15), so the wedge between
them is empty by construction. That is the claim the figure makes, and it is comparative: it does
NOT claim scalar arms leave the base model's natural
off-axis range. Under z-normalisation every arm including the worst sits below the base model's own
mean off-axis dispersion (max z = -1.17), so the failure is relative disturbance of the frozen
reader, not a grossly out-of-distribution activation.

The random-direction arm is deliberately absent: it was measured against the halt axis rather than
its own, so its drift is its entire edit counted as drift and it is not comparable here.

Numbers hardcoded from the drift measurement; mirrored in Table tab:drift (appendix app:drift).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import matplotlib.pyplot as plt

S.set_style()

# arm, on-axis (alpha/100 units), off-axis drift (per unit steer magnitude)
RECON = [("reconmlp", 0.1292, 0.272),
         ("champion", 0.0828, 0.303)]
SCALAR = [("m50",       0.0754, 0.465),
          ("m30",       0.0996, 0.569),
          ("m50lam2",   0.1257, 0.718),
          ("m15",       0.1474, 0.769),
          ("m50lam8",   0.1453, 0.840),
          ("m50lam4",   0.1491, 0.848),
          ("rawmlpm30", 0.1541, 0.949),
          ("mlpm50",    0.1882, 1.188)]
NULL = ("null", 0.0000, 0.000)

# drift/on-axis bounds are COMPUTED from the plotted points, not hardcoded to the rounded
# values: m15's true ratio is 5.2171, so a ray drawn at a rounded 5.22 would leave the point
# a hair inside the wedge and make the "empty wedge" claim false. Computed bounds put the
# boundary arms exactly on their rays, so the wedge interior is empty by construction.
R_RECON_MAX = max(d / o for _, o, d in RECON)      # champion, 3.6594 -> displays as 3.66
R_SCALAR_MIN = min(d / o for _, o, d in SCALAR)    # m15,      5.2171 -> displays as 5.22

plt.rcParams.update({"xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.labelsize": 12.5, "legend.fontsize": 11})

fig, ax = plt.subplots(figsize=(6.6, 3.5))
XMAX, YMAX = 0.212, 1.34

# the empty wedge between the two families' ratio bounds
xs = [0, XMAX]
ax.fill_between(xs, [0, R_RECON_MAX * XMAX], [0, R_SCALAR_MIN * XMAX],
                color=S.BASE, alpha=0.13, lw=0, zorder=0)
# The rays are labelled in the legend, not inline: they pass straight through the
# point cloud on the right, so any inline label collides with a mark.
for r, c, lab in ((R_SCALAR_MIN, S.CTRL, rf"scalar floor, drift/on-axis $={R_SCALAR_MIN:.2f}$"),
                  (R_RECON_MAX, S.OURS, rf"reconstruction ceiling $={R_RECON_MAX:.2f}$")):
    ax.plot(xs, [0, r * XMAX], ls=(0, (5, 4)), c=c, lw=1.3, alpha=0.85, zorder=1,
            label=lab)

# marks: filled circles = reconstruction, open squares = scalar (hue plus shape, not hue alone)
ax.scatter([a[1] for a in SCALAR], [a[2] for a in SCALAR], s=95, marker="s",
           facecolors="none", edgecolors=S.CTRL, linewidths=1.9, zorder=6,
           label="scalar-projection target")
ax.scatter([a[1] for a in RECON], [a[2] for a in RECON], s=95, marker="o",
           c=S.OURS, zorder=7, edgecolors="white", linewidths=1.4,
           label="full-vector reconstruction (ours)")
ax.scatter([NULL[1]], [NULL[2]], s=70, marker="D", c=S.BASE, zorder=5,
           edgecolors="white", linewidths=1.2, label="null control (no edit)")

# selective direct labels only: the two recon arms and the worst scalar
for name, x, y, dx, dy, ha, va in [
        ("champion", 0.0828, 0.303,  0.005, -0.045, "left",  "top"),
        ("reconmlp", 0.1292, 0.272,  0.005, -0.045, "left",  "top"),
        ("mlpm50",   0.1882, 1.188, -0.008,  0.000, "right", "center")]:
    ax.text(x + dx, y + dy, name, fontsize=11, c=S.INK, ha=ha, va=va)
# m15 sits inside a cluster and defines the scalar floor, so it gets a leader into
# the empty part of the wedge
ax.annotate("m15", xy=(0.1474, 0.769), xytext=(0.172, 0.715), fontsize=11, c=S.INK,
            ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=S.INK, lw=0.8, shrinkA=2, shrinkB=5))

ax.set_xlim(-0.005, XMAX)
ax.set_ylim(-0.035, YMAX)
ax.set_xlabel(r"achieved on-axis movement  (units of $\alpha/100$)")
ax.set_ylabel("off-axis drift\n(per unit steer magnitude)")
ax.legend(loc="upper left", handletextpad=0.6, borderaxespad=0.3, labelspacing=0.4,
          fontsize=10.5)
fig.tight_layout()
S.save(fig, "fig1_mechanism.png")
