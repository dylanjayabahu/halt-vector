"""Unit tests for src/selfhalt/value_axis_core.py.

Covers the pure, model-free building blocks of the halt vector: the
difference-of-means axis (Eq. 1), unit-normalization, cosine projection
(Eq. 2), rank-based AUROC validation, and the token/char-span helpers. The
model-dependent pieces (`all_layer_hidden`, `n_layers_of`) need a GPU forward
and are exercised by the in-job smokes, not here.

Run two ways:
    python tests/test_value_axis.py     # direct, no pytest needed
    pytest tests/test_value_axis.py     # if pytest is installed
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Make `src/` importable when invoked directly (pytest handles this via rootdir).
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.selfhalt.value_axis_core import (
    accumulate_axis,
    auroc,
    auroc_by_layer,
    best_layer,
    cosine_between,
    per_item_diff,
    project_tokens,
    split_indices_at,
    token_indices_in_char_span,
    unit,
)


# ---------------------------------------------------------------------------
# Difference-of-means axis (Eq. 1)
# ---------------------------------------------------------------------------
def test_per_item_diff_is_mean_post_minus_mean_pre():
    # two layers, seq=4, hidden=3
    layer0 = np.array([[0, 0, 0], [2, 2, 2], [0, 0, 0], [4, 4, 4]], dtype=float)
    layer1 = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=float)
    d = per_item_diff([layer0, layer1], pos_idx=[1, 3], neg_idx=[0, 2])
    assert d.shape == (2, 3)
    # layer0: mean(pos)=[3,3,3] - mean(neg)=[0,0,0]
    assert np.allclose(d[0], [3, 3, 3])
    # layer1: identical rows -> zero diff
    assert np.allclose(d[1], [0, 0, 0])


def test_per_item_diff_none_when_a_side_empty():
    layer0 = np.ones((3, 2), dtype=float)
    assert per_item_diff([layer0], pos_idx=[], neg_idx=[0]) is None
    assert per_item_diff([layer0], pos_idx=[1], neg_idx=[]) is None


def test_accumulate_axis_averages_items_and_skips_none():
    d1 = np.array([[2.0, 0.0]])
    d2 = np.array([[4.0, 0.0]])
    axis = accumulate_axis([d1, None, d2])
    assert axis.shape == (1, 2)
    assert np.allclose(axis[0], [3.0, 0.0])   # mean of 2 and 4, None dropped


# ---------------------------------------------------------------------------
# Unit-normalization
# ---------------------------------------------------------------------------
def test_unit_normalizes_to_norm_one():
    v = np.array([3.0, 4.0])
    u = unit(v)
    assert np.allclose(u, [0.6, 0.8])
    assert abs(np.linalg.norm(u) - 1.0) < 1e-9


def test_unit_zero_vector_is_safe():
    z = np.zeros(3)
    u = unit(z)                                # eps guard -> no div-by-zero
    assert np.all(np.isfinite(u))
    assert np.allclose(u, 0.0)


# ---------------------------------------------------------------------------
# Cosine projection (Eq. 2)
# ---------------------------------------------------------------------------
def test_project_tokens_cosine_values():
    axis_unit = np.array([1.0, 0.0, 0.0])
    hidden = np.array([
        [2.0, 0.0, 0.0],    # aligned  -> +1
        [0.0, 5.0, 0.0],    # orthogonal -> 0
        [-3.0, 0.0, 0.0],   # anti     -> -1
        [1.0, 1.0, 0.0],    # 45 deg   -> 1/sqrt(2)
    ])
    proj = project_tokens(hidden, axis_unit)
    assert np.allclose(proj, [1.0, 0.0, -1.0, 1.0 / math.sqrt(2)])


def test_cosine_between():
    assert abs(cosine_between(np.array([1.0, 0.0]), np.array([2.0, 0.0])) - 1.0) < 1e-9
    assert abs(cosine_between(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-9
    assert abs(cosine_between(np.array([1.0, 1.0]), np.array([-1.0, -1.0])) + 1.0) < 1e-9
    assert math.isnan(cosine_between(np.zeros(2), np.array([1.0, 0.0])))


# ---------------------------------------------------------------------------
# AUROC validation (Fig 2a) + best-layer pick
# ---------------------------------------------------------------------------
def test_auroc_perfect_and_reversed():
    scores = [0.1, 0.2, 0.9, 0.8]
    assert auroc(scores, [0, 0, 1, 1]) == 1.0        # positives rank above
    assert auroc(scores, [1, 1, 0, 0]) == 0.0        # reversed


def test_auroc_tie_is_half_and_empty_class_is_nan():
    assert abs(auroc([0.5, 0.5], [1, 0]) - 0.5) < 1e-9   # tie -> 0.5
    assert math.isnan(auroc([0.1, 0.2, 0.3], [0, 0, 0]))  # one class empty


def test_auroc_handles_float32_scores():
    # numpy-native scores must not be silently dropped (see the docstring note)
    scores = np.array([0.1, 0.2, 0.9, 0.8], dtype=np.float32)
    assert auroc(scores, [0, 0, 1, 1]) == 1.0


def test_best_layer_furthest_from_half():
    assert best_layer([0.5, 0.8, 0.4, 0.5]) == 1        # |0.8-0.5| largest
    assert best_layer([0.5, 0.2, 0.5]) == 1             # 0.2 is furthest (below .5)
    assert best_layer([0.5, float("nan"), 0.9]) == 2    # nan treated as -1


def test_auroc_by_layer_maps_over_layers():
    scores_by_layer = [[0.1, 0.9], [0.9, 0.1]]
    labels = [0, 1]
    assert auroc_by_layer(scores_by_layer, labels) == [1.0, 0.0]


# ---------------------------------------------------------------------------
# Token / char-span helpers
# ---------------------------------------------------------------------------
def test_token_indices_in_char_span_skips_special():
    offsets = [(0, 0), (0, 3), (3, 6), (6, 9)]           # (0,0) = special token
    assert token_indices_in_char_span(offsets, 0, 6) == [1, 2]
    assert token_indices_in_char_span(offsets, 3, 9) == [2, 3]


def test_split_indices_at_partitions_pre_post():
    offsets = [(0, 0), (0, 3), (3, 6), (6, 9)]
    pre, post = split_indices_at(offsets, char_lo=0, char_hi=9, split_char=6)
    assert pre == [1, 2]                                  # tokens starting before 6
    assert post == [3]                                    # tokens at/after 6


# ---------------------------------------------------------------------------
# Direct runner - lets `python tests/test_value_axis.py` work without pytest.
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
