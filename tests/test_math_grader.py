"""Regression test for MATH gold parsing in the grader.

math_verify.parse() needs the GOLD answer wrapped as a math expression. A bare
string ("\\sqrt{51}", "x^3+3x-6") parses as plain text, so verify() returns
False for every prediction - silently flooring MATH accuracy. The grader wraps
gold in $...$ (see `_wrap_gold` in run_eval.py).

This test pins the library behaviour the grader depends on, so a math_verify
upgrade or a regression to bare-gold parsing fails loudly. The answer
side (full completion vs last-\\boxed) is deliberately NOT the variable here -
it made no measured difference; the gold wrap is the load-bearing part.

Run two ways:
    python tests/test_math_grader.py    # direct, no pytest needed
    pytest tests/test_math_grader.py    # if pytest is installed

`math_verify` is a pipeline dependency present in the pinned job env but not in a
bare local checkout. When it is absent both runners SKIP (they do not fail).
"""
from __future__ import annotations

import sys

try:
    from math_verify import parse as mv_parse, verify as mv_verify
    _HAVE_MV = True
except ImportError:
    _HAVE_MV = False

# Under pytest, skip the whole module cleanly when the dep is missing; done
# without a hard top-level `import pytest` so the direct runner still works.
try:
    import pytest
    pytestmark = pytest.mark.skipif(not _HAVE_MV, reason="math_verify not installed")
except ImportError:
    pytestmark = None


class _Skipped(Exception):
    """Signals the direct runner to count a test as skipped, not passed."""


def _require_mv():
    if not _HAVE_MV:
        raise _Skipped("math_verify not installed (pipeline dep; present in the pinned job env)")


def _wrap_gold(gt):
    s = str(gt).strip()
    if s.startswith("$") or s.startswith("\\boxed"):
        return s
    return f"${s}$"


# (gold, a genuinely-correct prediction completion) pairs that the bare-gold
# grader scored WRONG at 16k but are obviously correct.
CORRECT_CASES = [
    ("\\sqrt{51}", "...so the answer is $\\boxed{\\sqrt{51}}$."),
    ("x^3+3x-6", "Final answer: $\\boxed{x^3 + 3x - 6}$"),
    ("(a+5)(b+2)", "Thus \\boxed{(a + 5)(b + 2)}."),
    ("\\frac{1}{2}", "the answer is \\boxed{0.5}"),
    ("9", "\\boxed{9}"),
]


def test_wrapped_gold_grades_correct():
    """The shipped grader (wrapped gold + full-completion answer) marks every
    genuinely-correct prediction correct."""
    _require_mv()
    for gt, completion in CORRECT_CASES:
        assert mv_verify(mv_parse(_wrap_gold(gt)), mv_parse(completion)) is True, (
            f"wrapped gold should grade correct: gold={gt!r} completion={completion!r}"
        )


def test_bare_gold_regression_is_real():
    """Document the bug: at least one CORRECT case is scored WRONG when the gold
    is parsed bare. If math_verify ever starts handling bare gold this assertion
    flips and we can simplify - but until then the $...$ wrap is required."""
    _require_mv()
    bare_failures = [
        c for gt, c in CORRECT_CASES
        if not mv_verify(mv_parse(str(gt)), mv_parse(c))
    ]
    assert bare_failures, (
        "bare-gold parsing no longer false-negatives - re-check whether the "
        "$...$ wrap is still needed"
    )


# ---------------------------------------------------------------------------
# Direct runner - lets `python tests/test_math_grader.py` work without pytest.
# ---------------------------------------------------------------------------
def _main():
    import inspect
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and inspect.isfunction(fn)]
    passed, skipped, failed = 0, 0, []
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  ✓ {name}")
        except _Skipped as e:
            skipped += 1
            print(f"  ⊘ {name}  (skipped: {e})")
        except AssertionError as e:
            failed.append((name, str(e) or "assertion failed"))
            print(f"  ✗ {name}: {e}")
    print("-" * 60)
    if failed:
        print(f"FAILED  {len(failed)} / {len(tests)}")
        for name, msg in failed:
            print(f"  - {name}: {msg}")
        sys.exit(1)
    tail = f", {skipped} skipped" if skipped else ""
    print(f"all {passed} tests passed{tail}")


if __name__ == "__main__":
    _main()
