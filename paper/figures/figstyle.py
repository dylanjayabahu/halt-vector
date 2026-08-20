"""Shared house style for all paper figures (import this from every figN_*.py).

One consistent look across the figure suite: serif type to match a paper body,
a fixed colour palette with stable role assignments (ours = blue, base/reference
= grey, controls/negatives = red, DEER = green, length-RL = purple), despined
axes, a light grid, and 300-dpi PNG output. Each figure script does:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle as S
    S.set_style()
    ...
    S.save(fig, "figN_name.png")

so it runs from anywhere (`python paper/figures/figN.py`).
No jobs, no network: every number is hardcoded from a cited repo writeup, listed
in each script's header. Regenerate the whole suite with:

    for f in paper/figures/fig*.py; do python "$f"; done
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- palette: colourblind-safe, roles fixed across the suite ----
INK     = "#1a1a1a"   # text and axes
OURS    = "#1f5f9e"   # reconstruction (ours) / aggressive alpha25 -- blue
OURS_LT = "#8fb4d9"   # gentle alpha10 / secondary blue
BASE    = "#8c8c8c"   # base / reference / frozen -- grey
BASE_LT = "#c9c9c9"   # lighter grey fills
CTRL    = "#c0453b"   # controls, negatives, failure -- muted red
DEER    = "#4f9d5d"   # DEER series -- green
LENRL   = "#7d6bb0"   # length-penalty RL series -- purple
GRID    = "#dcdcdc"
BAND    = "#1f5f9e"   # held-accuracy band tint (OURS at low alpha)


def set_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 14,
        "axes.titlesize": 15.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 8,
        "axes.labelsize": 14.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 7,
        "patch.linewidth": 0.8,
    })


HERE = os.path.dirname(os.path.abspath(__file__))


def save(fig, name):
    """Write both a vector PDF (used by the paper) and a preview PNG next to this
    module (i.e. into figures/), and report the paths. The paper includes the PDF."""
    png = os.path.join(HERE, name)
    pdf = os.path.splitext(png)[0] + ".pdf"
    fig.savefig(pdf)   # vector, fonts embedded -- this is what LaTeX includes
    fig.savefig(png)   # raster preview
    plt.close(fig)
    print(f"wrote {pdf} and {png}")
    return pdf
