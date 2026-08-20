"""Unit tests for src/selfhalt/rewards.py.

Covers every pure reward function (no model needed). The headline
reward `saturation_budget_mult_clip_reward` gets extra coverage here
because it has no counterpart in the in-module `_run_tests()` block.

Run two ways:
    python tests/test_rewards.py        # direct, no pytest needed
    pytest tests/test_rewards.py        # if pytest is installed
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make `src/` importable when invoked directly (pytest handles this via rootdir).
# rewards.py is now the vendored live copy under src/selfhalt/ (the active pipeline).
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.selfhalt.rewards import (
    DEFAULT_ALPHA,
    DEFAULT_L_TARGET,
    correctness_reward,
    extract_boxed_number,
    is_correct,
    length_penalty_reward,
    n_tokens,
    saturation_budget_mult_clip_reward,
    saturation_budget_mult_reward,
    saturation_budget_reward,
    split_think,
    split_thinking_into_chunks,
)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def test_extract_boxed_number_basic():
    assert extract_boxed_number("the answer is \\boxed{42}.") == "42"

def test_extract_boxed_number_uses_last():
    assert extract_boxed_number("first \\boxed{1} then \\boxed{2}") == "2"

def test_extract_boxed_number_no_box():
    assert extract_boxed_number("no box here") is None

def test_extract_boxed_number_no_number_inside():
    assert extract_boxed_number("\\boxed{abc}") is None

def test_extract_boxed_number_negative_and_decimal():
    assert extract_boxed_number("\\boxed{ -3.5 }") == "-3.5"

def test_is_correct():
    assert is_correct("\\boxed{42}", 42)
    assert is_correct("\\boxed{42.0}", 42)
    assert not is_correct("\\boxed{41}", 42)
    assert not is_correct("no box", 42)


# ---------------------------------------------------------------------------
# Think split + chunker
# ---------------------------------------------------------------------------

def test_split_think_with_close():
    t, p = split_think("<think>reasoning</think>final")
    assert t == "reasoning"
    assert p == "final"

def test_split_think_no_close():
    t, p = split_think("<think>still thinking")
    assert t == "still thinking"
    assert p == ""

def test_split_think_no_tags():
    t, p = split_think("no tags at all")
    assert t == "no tags at all"
    assert p == ""

def test_split_thinking_into_chunks_basic():
    chunks = split_thinking_into_chunks("First sentence. Second sentence. Third one.")
    assert len(chunks) == 3
    assert chunks[0] == "First sentence."

def test_split_thinking_into_chunks_empty():
    assert split_thinking_into_chunks("") == []

def test_split_thinking_into_chunks_no_terminal_punct():
    assert split_thinking_into_chunks("just one no-end punct") == ["just one no-end punct"]


# ---------------------------------------------------------------------------
# Token counting fallback
# ---------------------------------------------------------------------------

def test_n_tokens_no_tokenizer_uses_whitespace():
    assert n_tokens("a b c d", tokenizer=None) == 4
    assert n_tokens("", tokenizer=None) == 0


# ---------------------------------------------------------------------------
# correctness_reward + length_penalty_reward
# ---------------------------------------------------------------------------

def test_correctness_reward():
    assert correctness_reward("<think>x</think>\\boxed{7}", 7) == 1.0
    assert correctness_reward("<think>x</think>\\boxed{8}", 7) == 0.0

def test_length_penalty_short_correct():
    short = "\\boxed{7}"
    assert length_penalty_reward(short, 7, tokenizer=None) == 1.0

def test_length_penalty_long_correct():
    long_text = "word " * 500 + "\\boxed{7}"
    L = len(long_text.split())
    expected = 1.0 - DEFAULT_ALPHA * max(0, L - DEFAULT_L_TARGET)
    assert abs(length_penalty_reward(long_text, 7) - expected) < 1e-9

def test_length_penalty_long_wrong():
    wrong_long = "word " * 500 + "\\boxed{8}"
    Lw = len(wrong_long.split())
    expected = 0.0 - DEFAULT_ALPHA * max(0, Lw - DEFAULT_L_TARGET)
    assert abs(length_penalty_reward(wrong_long, 7) - expected) < 1e-9


# ---------------------------------------------------------------------------
# saturation_budget_reward (subtractive, with floor)
# ---------------------------------------------------------------------------

def test_sat_budget_short_correct_full_credit():
    assert saturation_budget_reward("\\boxed{7}", 7, budget=100) == 1.0

def test_sat_budget_at_budget_full_credit():
    at_budget = "word " * 99 + "\\boxed{7}"
    assert saturation_budget_reward(at_budget, 7, budget=100) == 1.0

def test_sat_budget_2x_over():
    over_2x = "word " * 199 + "\\boxed{7}"
    # γ=0.15, overrun_frac = 1.0 → reward = 1 - 0.15·1 = 0.85
    assert abs(saturation_budget_reward(over_2x, 7, budget=100) - 0.85) < 1e-9

def test_sat_budget_5x_over():
    over_5x = "word " * 499 + "\\boxed{7}"
    # overrun_frac = 4.0 → reward = 1 - 0.15·4 = 0.4
    assert abs(saturation_budget_reward(over_5x, 7, budget=100) - 0.4) < 1e-9

def test_sat_budget_10x_over_hits_eps_floor():
    over_10x = "word " * 999 + "\\boxed{7}"
    # raw: 1 - 0.15·9 = -0.35 → floored to eps=0.1
    assert abs(saturation_budget_reward(over_10x, 7, budget=100) - 0.1) < 1e-9

def test_sat_budget_correctness_gate():
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_reward(wrong_over, 7, budget=100) == 0.0

def test_sat_budget_correct_strictly_dominates_wrong():
    over_10x = "word " * 999 + "\\boxed{7}"
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_reward(over_10x, 7, budget=100) > \
           saturation_budget_reward(wrong_over, 7, budget=100)

def test_sat_budget_none_budget_falls_back():
    over_5x = "word " * 499 + "\\boxed{7}"
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_reward(over_5x, 7, budget=None) == 1.0
    assert saturation_budget_reward(wrong_over, 7, budget=None) == 0.0

def test_sat_budget_eps_zero_recovers_strict_clamp():
    over_10x = "word " * 999 + "\\boxed{7}"
    over_5x = "word " * 499 + "\\boxed{7}"
    assert saturation_budget_reward(over_10x, 7, budget=100, eps=0.0) == 0.0
    assert saturation_budget_reward(over_5x, 7, budget=100, gamma=1.0, eps=0.0) == 0.0


# ---------------------------------------------------------------------------
# saturation_budget_mult_reward (multiplicative, no floor beyond gate)
# ---------------------------------------------------------------------------

def test_sat_mult_short_correct():
    assert saturation_budget_mult_reward("\\boxed{7}", 7, budget=100) == 1.0

def test_sat_mult_at_budget():
    at_budget = "word " * 99 + "\\boxed{7}"
    assert saturation_budget_mult_reward(at_budget, 7, budget=100) == 1.0

def test_sat_mult_2x_over():
    over_2x = "word " * 199 + "\\boxed{7}"
    # 100/200 = 0.5
    assert abs(saturation_budget_mult_reward(over_2x, 7, budget=100) - 0.5) < 1e-9

def test_sat_mult_5x_over():
    over_5x = "word " * 499 + "\\boxed{7}"
    # 100/500 = 0.2
    assert abs(saturation_budget_mult_reward(over_5x, 7, budget=100) - 0.2) < 1e-9

def test_sat_mult_10x_over():
    over_10x = "word " * 999 + "\\boxed{7}"
    # 100/1000 = 0.1
    assert abs(saturation_budget_mult_reward(over_10x, 7, budget=100) - 0.1) < 1e-9

def test_sat_mult_correctness_gate():
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_mult_reward(wrong_over, 7, budget=100) == 0.0

def test_sat_mult_correct_strictly_dominates_wrong():
    over_10x = "word " * 999 + "\\boxed{7}"
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_mult_reward(over_10x, 7, budget=100) > \
           saturation_budget_mult_reward(wrong_over, 7, budget=100)

def test_sat_mult_none_budget():
    over_5x = "word " * 499 + "\\boxed{7}"
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_mult_reward(over_5x, 7, budget=None) == 1.0
    assert saturation_budget_mult_reward(wrong_over, 7, budget=None) == 0.0


# ---------------------------------------------------------------------------
# saturation_budget_mult_clip_reward - the HEADLINE reward
# Shape: c · max(α, min(1, budget/L)). With α=0.7 (default), the deadband
# begins at L = budget/α ≈ 1.43·budget. Past that, R = c·α (constant).
# ---------------------------------------------------------------------------

def test_sat_clip_short_correct_full_credit():
    """L well under budget → R = c = 1.0."""
    assert saturation_budget_mult_clip_reward("\\boxed{7}", 7, budget=100) == 1.0

def test_sat_clip_at_budget_full_credit():
    """L == budget → R = c = 1.0 (still in flat top region)."""
    at_budget = "word " * 99 + "\\boxed{7}"
    assert saturation_budget_mult_clip_reward(at_budget, 7, budget=100) == 1.0

def test_sat_clip_just_over_budget_slope_active():
    """budget < L < budget/α → R = c·(budget/L), sloped region."""
    # L=125 with budget=100, α=0.7 → budget/L=0.8 > α, slope binds
    over = "word " * 124 + "\\boxed{7}"
    expected = 100 / 125  # 0.8
    assert abs(saturation_budget_mult_clip_reward(over, 7, budget=100) - expected) < 1e-9

def test_sat_clip_deadband_start_threshold():
    """L ≈ budget/α ≈ 143 → budget/L ≈ α; reward equals α at the boundary."""
    # L=143 with budget=100, α=0.7: budget/L = 100/143 ≈ 0.6993 < 0.7 → floor binds → 0.7
    near_boundary = "word " * 142 + "\\boxed{7}"
    r = saturation_budget_mult_clip_reward(near_boundary, 7, budget=100)
    assert abs(r - 0.7) < 1e-9

def test_sat_clip_2x_over_floored_at_alpha():
    """L = 2·budget, default α=0.7: budget/L=0.5 < α → floor binds, R = 0.7."""
    over_2x = "word " * 199 + "\\boxed{7}"
    assert abs(saturation_budget_mult_clip_reward(over_2x, 7, budget=100) - 0.7) < 1e-9

def test_sat_clip_10x_over_still_at_alpha_floor():
    """L = 10·budget → still floored at c·α, NO further decay."""
    over_10x = "word " * 999 + "\\boxed{7}"
    assert abs(saturation_budget_mult_clip_reward(over_10x, 7, budget=100) - 0.7) < 1e-9

def test_sat_clip_correctness_gate():
    """Wrong rollouts return 0 regardless of length."""
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_mult_clip_reward(wrong_over, 7, budget=100) == 0.0
    wrong_short = "\\boxed{8}"
    assert saturation_budget_mult_clip_reward(wrong_short, 7, budget=100) == 0.0

def test_sat_clip_correct_strictly_dominates_wrong():
    """Correct rollout at any length > wrong at any length (gap = c·α floor)."""
    over_10x = "word " * 999 + "\\boxed{7}"
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_mult_clip_reward(over_10x, 7, budget=100) > \
           saturation_budget_mult_clip_reward(wrong_over, 7, budget=100)

def test_sat_clip_none_budget_falls_back_to_correctness():
    over_5x = "word " * 499 + "\\boxed{7}"
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_mult_clip_reward(over_5x, 7, budget=None) == 1.0
    assert saturation_budget_mult_clip_reward(wrong_over, 7, budget=None) == 0.0

def test_sat_clip_alpha_zero_collapses_to_mult():
    """α=0.0 disables the floor → equals saturation_budget_mult_reward."""
    over_2x = "word " * 199 + "\\boxed{7}"
    over_5x = "word " * 499 + "\\boxed{7}"
    over_10x = "word " * 999 + "\\boxed{7}"
    for completion in (over_2x, over_5x, over_10x):
        clip = saturation_budget_mult_clip_reward(completion, 7, budget=100, alpha=0.0)
        mult = saturation_budget_mult_reward(completion, 7, budget=100)
        assert abs(clip - mult) < 1e-9, f"alpha=0.0 should equal mult; got clip={clip}, mult={mult}"

def test_sat_clip_alpha_one_collapses_to_correctness():
    """α=1.0 makes the floor coincide with the cap → always full credit (no compression).

    This is the boundary case: max(1.0, budget/L) = 1.0 since budget/L ≤ 1 when
    L > budget. The penalty arm is dead. Don't use α=1.0 in practice - it
    eliminates the compression signal entirely.
    """
    for L_text_count in (200, 500, 1000):
        completion = "word " * (L_text_count - 1) + "\\boxed{7}"
        r = saturation_budget_mult_clip_reward(completion, 7, budget=100, alpha=1.0)
        assert abs(r - 1.0) < 1e-9, f"alpha=1.0 should always return c=1.0 for correct; got {r}"

def test_sat_clip_alpha_half_threshold():
    """α=0.5 → deadband begins at L = 2·budget; at L=2·budget reward equals 0.5."""
    over_2x = "word " * 199 + "\\boxed{7}"
    # budget/L = 100/200 = 0.5 == α, so max(α, 0.5) = 0.5
    assert abs(saturation_budget_mult_clip_reward(over_2x, 7, budget=100, alpha=0.5) - 0.5) < 1e-9
    # Further: at L=5·budget, budget/L=0.2 < α=0.5, so floor binds at 0.5
    over_5x = "word " * 499 + "\\boxed{7}"
    assert abs(saturation_budget_mult_clip_reward(over_5x, 7, budget=100, alpha=0.5) - 0.5) < 1e-9

def test_sat_clip_monotone_nonincreasing_above_budget():
    """For correct rollouts, reward is non-increasing as L grows past budget."""
    lengths = [50, 100, 125, 150, 200, 500, 1000]
    completions = [("word " * (n - 1) + "\\boxed{7}") for n in lengths]
    rewards = [saturation_budget_mult_clip_reward(c, 7, budget=100) for c in completions]
    for a, b in zip(rewards, rewards[1:]):
        assert a + 1e-12 >= b, f"reward should be non-increasing in length, got {rewards}"


# ---------------------------------------------------------------------------
# Direct runner - lets `python tests/test_rewards.py` work without pytest.
# ---------------------------------------------------------------------------

def _main():
    import inspect
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and inspect.isfunction(fn)]
    passed = 0
    failed = []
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
