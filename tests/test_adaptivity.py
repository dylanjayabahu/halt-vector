"""Unit tests for src/selfhalt/analyze_adaptivity_scatter.py.

Covers the pure statistics behind the headline per-problem-adaptivity result
(Pearson 0.70 with a bootstrap 95% CI that excludes zero, versus a constant-cut
control that straddles zero): the correlation, rank, percentile, and bootstrap
machinery, plus an end-to-end `summarize` check on synthetic points that
reproduces the adaptive-vs-blunt contrast the paper claims. The data join
(`build_points`) reads run-volume JSONL and is not unit-tested here.

Run two ways:
    python tests/test_adaptivity.py     # direct, no pytest needed
    pytest tests/test_adaptivity.py     # if pytest is installed
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

# Make `src/` importable when invoked directly (pytest handles this via rootdir).
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.selfhalt.analyze_adaptivity_scatter import (
    ci95,
    mean,
    median,
    pctile,
    pearson,
    spearman,
    summarize,
    _rank,
)


# ---------------------------------------------------------------------------
# Point estimators
# ---------------------------------------------------------------------------
def test_median_odd_even_empty():
    assert median([3, 1, 2]) == 2
    assert median([1, 2, 3, 4]) == 2.5
    assert math.isnan(median([]))


def test_mean_basic():
    assert mean([1, 2, 3]) == 2.0
    assert math.isnan(mean([]))


def test_pearson_perfect_positive_and_negative():
    assert abs(pearson([1, 2, 3, 4], [2, 4, 6, 8]) - 1.0) < 1e-12
    assert abs(pearson([1, 2, 3, 4], [8, 6, 4, 2]) + 1.0) < 1e-12


def test_pearson_degenerate_returns_nan():
    assert math.isnan(pearson([1, 2], [1, 2]))          # n < 3
    assert math.isnan(pearson([1, 1, 1], [1, 2, 3]))    # zero variance in x


def test_spearman_captures_monotone_nonlinear():
    xs = [1, 2, 3, 4, 5]
    ys = [1, 4, 9, 16, 25]                               # monotone but convex
    assert abs(spearman(xs, ys) - 1.0) < 1e-12          # perfect rank correlation
    assert pearson(xs, ys) < 0.99                       # ...while Pearson is not 1


def test_rank_averages_ties():
    assert _rank([10, 10, 20]) == [1.5, 1.5, 3.0]
    assert _rank([5, 1, 3]) == [3.0, 1.0, 2.0]


def test_pctile_and_ci95():
    xs = [1, 2, 3, 4, 5]
    assert pctile(xs, 50) == 3
    assert pctile(xs, 0) == 1
    assert pctile(xs, 100) == 5
    lo, hi = ci95(xs)
    assert lo == pctile(xs, 2.5)
    assert hi == pctile(xs, 97.5)


# ---------------------------------------------------------------------------
# End-to-end: the adaptive-vs-blunt contrast (the paper's core claim shape)
# ---------------------------------------------------------------------------
def _synthetic_points(n=24):
    """Each point carries two arms: 'a25' whose cut tracks slack (adaptive) and
    'blunt' whose cut is ~constant and uncorrelated with slack (global cut)."""
    pts = []
    for i in range(n):
        slack = 0.05 + 0.85 * i / (n - 1)               # 0.05..0.90, monotone in i
        alt = 0.02 if i % 2 == 0 else -0.02             # break perfect collinearity
        red_adaptive = slack + alt                       # rises with slack
        red_blunt = 0.25 + alt                           # flat vs slack
        pts.append({
            "test_idx": i,
            "slack": slack,
            "bend_frac": 1.0 - slack,
            "base_med": 6000.0,
            "base_acc": 0.80,
            "arms": {
                "a25":   {"reduction": red_adaptive,
                          "arm_med": 6000.0 * (1 - red_adaptive), "arm_acc": 0.80},
                "blunt": {"reduction": red_blunt,
                          "arm_med": 6000.0 * (1 - red_blunt), "arm_acc": 0.80},
            },
        })
    return pts


def test_summarize_adaptive_ci_excludes_zero():
    s = summarize(_synthetic_points(), ["a25", "blunt"])
    a = s["arms"]["a25"]
    assert a["corr_slack_reduction_pearson"] > 0.8       # strongly adaptive
    lo, hi = a["corr_slack_reduction_pearson_ci95"]
    assert lo > 0.0                                       # CI excludes zero


def test_summarize_blunt_control_straddles_zero():
    s = summarize(_synthetic_points(), ["a25", "blunt"])
    b = s["arms"]["blunt"]
    assert abs(b["corr_slack_reduction_pearson"]) < 0.4  # near zero
    lo, hi = b["corr_slack_reduction_pearson_ci95"]
    assert lo < 0.0 < hi                                  # CI includes zero


def test_summarize_reports_held_accuracy_and_pooled_cut():
    s = summarize(_synthetic_points(), ["a25"])
    a = s["arms"]["a25"]
    assert a["n"] == 24
    assert abs(a["delta_acc"]) < 1e-9                     # base_acc == arm_acc
    assert 0.0 < a["pooled_reduction"] < 1.0             # a real, bounded cut


# ---------------------------------------------------------------------------
# Direct runner - lets `python tests/test_adaptivity.py` work without pytest.
# ---------------------------------------------------------------------------
def _main():
    import inspect
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and inspect.isfunction(fn)]
    passed, failed = 0, []
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  ✓ {name}")
        except AssertionError as e:
            failed.append((name, str(e) or "assertion failed"))
            print(f"  ✗ {name}: {e}")
    print("-" * 60)
    if failed:
        print(f"FAILED  {len(failed)} / {len(tests)}")
        for name, msg in failed:
            print(f"  - {name}: {msg}")
        sys.exit(1)
    print(f"all {passed} tests passed")


if __name__ == "__main__":
    _main()
