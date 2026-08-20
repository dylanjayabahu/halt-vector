#!/usr/bin/env python
"""PER-PROBLEM ADAPTIVITY figure.

Turns the thin 8-anchor adaptivity claim into an at-scale (N>=100) result: for each held-out
goldilocks problem, does the trained-in self-halt cut MORE where the problem has more compressible
slack (a late-relative forced-answer point => long post-answer tail) and LESS where it doesn't?
The model never sees `B_end` at inference, so a per-problem correlation between realized length cut
and each problem's own (hidden) forced-answer slack is evidence the halt is PER-PROBLEM ADAPTIVE,
not a blunt global shift.

Inputs are all already on the volume - NO new GPU jobs, NO re-grading: `run_eval.py` already
writes `tokens_think` + `correct` into every probe_results.jsonl row, and `make_overfit_filter.py`
already writes each problem's `B_end`/`B_start` into the filter json. So this is a pure JSON join.

Per problem (test_idx `t`):
  base_med   = median think tokens over base rollouts             (the "full" length)
  arm_med    = median think tokens over an arm's rollouts
  reduction  = 1 - arm_med / base_med                            (realized length cut)
  b_end      = forced-answer point (tokens) from the filter json
  bend_frac  = b_end / base_med           (forced point as a fraction of full; low => early)
  slack      = 1 - bend_frac              (post-forced-point tail = theoretically-cuttable fraction)
ADAPTIVE  => reduction rises with slack (positive corr).  BLUNT/global => flat (corr ~ 0).

Also emits bootstrap-over-problems 95% CIs for the headline reduction / held-accuracy, and both
Pearson and Spearman correlations with CIs.

Run modes:
  (job) env-driven join + stats + optional figure:
     BASE_DIR=/vol/holdout_base_n16 \
     ARMS="a25=/vol/holdout_a25_n16,a10=/vol/holdout_a10_n16" \
     FILTER_JSON=/vol/value_axis/overfit100.filter.json \
     OUT_DIR=/vol/adaptivity  python analyze_adaptivity_scatter.py
  (local) re-plot from the tiny points json (no data dirs needed):
     python analyze_adaptivity_scatter.py --replot adaptivity_points.json out.png
"""
from __future__ import annotations
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 17
N_BOOT = 2000


# ---------- small stdlib stats (no scipy/numpy required for the join) ----------
def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _rank(xs):
    """Average ranks (ties shared) - for Spearman."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0                       # 1-based average rank
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    d = math.sqrt(sxx * syy)
    return sxy / d if d > 0 else float("nan")


def spearman(xs, ys):
    if len(xs) < 3:
        return float("nan")
    return pearson(_rank(xs), _rank(ys))


def pctile(xs, q):
    s = sorted(xs)
    if not s:
        return float("nan")
    idx = q / 100.0 * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def ci95(xs):
    return (pctile(xs, 2.5), pctile(xs, 97.5))


# ---------- data load ----------
def load_probe(dirpath):
    """-> {test_idx: {"think":[...ints], "correct":[...bools], "closed":[...bools]}}."""
    f = Path(dirpath) / "probe_results.jsonl"
    if not f.exists():
        raise SystemExit(f"missing {f}")
    per = defaultdict(lambda: {"think": [], "correct": [], "closed": []})
    for line in f.open():
        if not line.strip():
            continue
        r = json.loads(line)
        tid = r.get("test_idx")
        if tid is None:
            continue
        tt = r.get("tokens_think")
        if tt is None:                                  # older rows: fall back to total
            tt = r.get("tokens_total", 0)
        d = per[int(tid)]
        d["think"].append(int(tt))
        d["correct"].append(bool(r.get("correct", r.get("correct_mathverify", False))))
        d["closed"].append(bool(r.get("closed_think", False)))
    return per


def load_bend(filter_json):
    j = json.loads(Path(filter_json).read_text())
    be = {int(k): int(v) for k, v in j.get("b_end", {}).items()}
    bs = {int(k): int(v) for k, v in j.get("b_start", {}).items()}
    comp = set(int(x) for x in j.get("compressible_indices", []))
    anch = set(int(x) for x in j.get("anchor_indices", []))
    return be, bs, comp, anch


# ---------- core join ----------
def build_points(base_dir, arm_dirs, filter_json):
    base = load_probe(base_dir)
    bend, bstart, comp_set, anch_set = load_bend(filter_json)
    arms = {}
    for label, d in arm_dirs.items():
        if not (Path(d) / "probe_results.jsonl").exists():
            print(f"[warn] arm {label}: missing {d}/probe_results.jsonl - skipping this arm")
            continue
        arms[label] = load_probe(d)

    points = []
    for tid in sorted(base):
        if tid not in bend:
            continue                                    # only problems with a known forced point
        bmed = median(base[tid]["think"])
        if not bmed or bmed <= 0:
            continue
        rec = {
            "test_idx": tid,
            "b_end": bend[tid],
            "b_start": bstart.get(tid),
            "base_med": bmed,
            "base_acc": mean(base[tid]["correct"]),
            "base_closed": mean(base[tid]["closed"]),
            "base_n": len(base[tid]["think"]),
            "bend_frac": bend[tid] / bmed,              # forced point / full  (low => early/compressible)
            "slack": 1.0 - bend[tid] / bmed,            # cuttable tail fraction
            "is_anchor": tid in anch_set,
            "arms": {},
        }
        for label, ad in arms.items():
            if tid not in ad:
                continue
            amed = median(ad[tid]["think"])
            rec["arms"][label] = {
                "arm_med": amed,
                "arm_acc": mean(ad[tid]["correct"]),
                "arm_closed": mean(ad[tid]["closed"]),
                "arm_n": len(ad[tid]["think"]),
                "reduction": 1.0 - amed / bmed if bmed > 0 else float("nan"),
            }
        points.append(rec)
    return points


def summarize(points, arm_labels):
    rng = random.Random(SEED)
    out = {"n_problems": len(points), "arms": {}}
    for label in arm_labels:
        pts = [p for p in points if label in p["arms"]]
        if len(pts) < 3:
            continue
        slack = [p["slack"] for p in pts]
        bendf = [p["bend_frac"] for p in pts]
        red = [p["arms"][label]["reduction"] for p in pts]
        base_med = [p["base_med"] for p in pts]
        arm_med = [p["arms"][label]["arm_med"] for p in pts]
        base_acc = [p["base_acc"] for p in pts]
        arm_acc = [p["arms"][label]["arm_acc"] for p in pts]

        # bootstrap over problems
        boot_pooled, boot_medred, boot_pear, boot_spear, boot_dacc = [], [], [], [], []
        n = len(pts)
        idxs = list(range(n))
        for _ in range(N_BOOT):
            samp = [rng.choice(idxs) for _ in range(n)]
            bm = [base_med[i] for i in samp]
            am = [arm_med[i] for i in samp]
            sl = [slack[i] for i in samp]
            rd = [red[i] for i in samp]
            boot_pooled.append(1.0 - sum(am) / sum(bm) if sum(bm) > 0 else float("nan"))
            boot_medred.append(median(rd))
            boot_pear.append(pearson(sl, rd))
            boot_spear.append(spearman(sl, rd))
            boot_dacc.append(mean([arm_acc[i] for i in samp]) - mean([base_acc[i] for i in samp]))

        out["arms"][label] = {
            "n": n,
            "pooled_reduction": 1.0 - sum(arm_med) / sum(base_med),
            "pooled_reduction_ci95": ci95(boot_pooled),
            "median_per_problem_reduction": median(red),
            "median_per_problem_reduction_ci95": ci95(boot_medred),
            "held_acc_base": mean(base_acc),
            "held_acc_arm": mean(arm_acc),
            "delta_acc": mean(arm_acc) - mean(base_acc),
            "delta_acc_ci95": ci95(boot_dacc),
            "corr_slack_reduction_pearson": pearson(slack, red),
            "corr_slack_reduction_pearson_ci95": ci95(boot_pear),
            "corr_slack_reduction_spearman": spearman(slack, red),
            "corr_slack_reduction_spearman_ci95": ci95(boot_spear),
            "corr_bendfrac_reduction_pearson": pearson(bendf, red),
        }
    return out


# ---------- figure ----------
def plot(points, summary, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot] matplotlib unavailable ({e}); skipping PNG (points/summary json still written)")
        return False

    arm_labels = [l for l in summary["arms"]]
    ncol = max(1, len(arm_labels))
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.6), squeeze=False)
    for ax, label in zip(axes[0], arm_labels):
        pts = [p for p in points if label in p["arms"]]
        x = [100 * p["slack"] for p in pts]                     # cuttable-tail %
        y = [100 * p["arms"][label]["reduction"] for p in pts]  # realized cut %
        c = [p["base_acc"] for p in pts]
        sc = ax.scatter(x, y, c=c, cmap="viridis", s=28, alpha=0.85,
                        edgecolors="k", linewidths=0.3, vmin=0, vmax=1)
        # y=x reference (cut all the slack) + zero line
        lo = min([0] + x + y)
        hi = max([1] + x + y)
        ax.plot([0, hi], [0, hi], ls="--", c="grey", lw=1, alpha=0.7, label="cut = all slack")
        ax.axhline(0, c="k", lw=0.6, alpha=0.5)
        s = summary["arms"][label]
        r = s["corr_slack_reduction_pearson"]
        rlo, rhi = s["corr_slack_reduction_pearson_ci95"]
        red = 100 * s["pooled_reduction"]
        rclo, rchi = [100 * v for v in s["pooled_reduction_ci95"]]
        ax.set_title(f"{label}: pooled −{red:.0f}% think  (CI [{-rchi:.0f},{-rclo:.0f}])\n"
                     f"Pearson(slack, cut) r={r:.2f}  CI [{rlo:.2f},{rhi:.2f}]  n={s['n']}",
                     fontsize=9)
        ax.set_xlabel("compressible slack  100·(1 − B_end/full)  [%]")
        ax.set_ylabel("realized think reduction  [%]")
        ax.legend(fontsize=7, loc="lower right")
    cb = fig.colorbar(sc, ax=axes[0].tolist(), fraction=0.025, pad=0.01)
    cb.set_label("base accuracy", fontsize=8)
    fig.suptitle("Per-problem adaptivity - the trained-in halt cuts more where there is more slack",
                 fontsize=11)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"[plot] wrote {out_png}")
    return True


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--replot":
        points_json, out_png = sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "adaptivity_scatter.png")
        blob = json.loads(Path(points_json).read_text())
        plot(blob["points"], blob["summary"], out_png)
        return

    base_dir = os.environ["BASE_DIR"]
    filter_json = os.environ["FILTER_JSON"]
    out_dir = Path(os.environ.get("OUT_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)
    # ARMS="label=/abs/dir,label2=/abs/dir2"
    arm_dirs = {}
    for tok in os.environ.get("ARMS", "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        label, d = tok.split("=", 1)
        arm_dirs[label.strip()] = d.strip()
    if not arm_dirs:
        raise SystemExit("set ARMS='a25=/vol/<dir>[,a10=/vol/<dir>]'")

    print(f"BASE_DIR={base_dir}\nARMS={arm_dirs}\nFILTER_JSON={filter_json}\n")
    points = build_points(base_dir, arm_dirs, filter_json)
    summary = summarize(points, list(arm_dirs))

    (out_dir / "adaptivity_points.json").write_text(
        json.dumps({"points": points, "summary": summary}, indent=2))
    (out_dir / "adaptivity_summary.json").write_text(json.dumps(summary, indent=2))

    # console board
    print(f"=== ADAPTIVITY ({summary['n_problems']} problems with a forced point) ===")
    for label, s in summary["arms"].items():
        print(f"\nARM {label}  (n={s['n']})")
        print(f"  pooled think reduction : {100*s['pooled_reduction']:+.1f}%  "
              f"CI[{100*s['pooled_reduction_ci95'][0]:+.1f},{100*s['pooled_reduction_ci95'][1]:+.1f}]")
        print(f"  median per-problem cut : {100*s['median_per_problem_reduction']:+.1f}%")
        print(f"  held accuracy          : base {s['held_acc_base']:.3f} -> arm {s['held_acc_arm']:.3f}  "
              f"(Δ {s['delta_acc']:+.3f}  CI[{s['delta_acc_ci95'][0]:+.3f},{s['delta_acc_ci95'][1]:+.3f}])")
        print(f"  ADAPTIVITY Pearson(slack,cut) = {s['corr_slack_reduction_pearson']:+.2f}  "
              f"CI[{s['corr_slack_reduction_pearson_ci95'][0]:+.2f},"
              f"{s['corr_slack_reduction_pearson_ci95'][1]:+.2f}]  "
              f"Spearman = {s['corr_slack_reduction_spearman']:+.2f}")
        print(f"    (POSITIVE, CI excludes 0 => per-problem adaptive; ~0 => blunt global cut)")

    plot(points, summary, str(out_dir / "adaptivity_scatter.png"))
    print(f"\nwrote adaptivity_points.json + adaptivity_summary.json + adaptivity_scatter.png -> {out_dir}")


if __name__ == "__main__":
    main()
