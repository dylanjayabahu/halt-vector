"""Reward functions for the RL experiments.

Three rewards: `correctness_reward` (baseline), `length_penalty_reward`
(the length-penalty RL counterpart), and `saturation_reward` (correctness-gated;
the halt objective).

The first two are pure Python and tested standalone. `saturation_reward`
requires a HuggingFace model + tokenizer at call time to score
P(\\boxed{gt_answer}) at each chunk boundary - the actual scoring lives
in `SaturationScorer`.

This module is import-clean: it does NOT load a model on import. The
scorer takes an already-loaded model+tokenizer so the trainer can hold
exactly one copy of the 7B model on GPU.

Run `python rewards.py` to exercise the
self-tests (no model needed for the non-saturation pieces).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

# ---------------------------------------------------------------------------
# Constants for answer parsing and the forced-answer scaffold.
# ---------------------------------------------------------------------------

BOXED_RE = re.compile(r"\\boxed\s*{([^{}]*)}")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

# The forced-answer scaffold appended when scoring P(gt); it must stay in sync
# with the eval prompt so the answer-position alignment is correct.
SCAFFOLD_SUFFIX = "\n</think>\n\n**Final answer:** $\\boxed{"
SCAFFOLD_CLOSER = "}$"

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

DEFAULT_TAU = 0.9        # saturation threshold on P(gt_answer)
DEFAULT_L_TARGET = 385   # 0.46 × ~836 (saturation base mean) - see README
DEFAULT_ALPHA = 1 / 500  # tokens above L_target → penalty units (0.83 at 800 tok)
DEFAULT_BETA = 0.5       # saturation bonus weight (saturated-correct = 1.5)
DEFAULT_GAMMA = 0.15     # sat_budget over-budget penalty weight (normalized overrun).
                         # Reward is floored at eps·c (default eps=0.1) - correct rollouts
                         # always score ≥ 0.1 even at extreme overruns, so GRPO retains a
                         # positive advantage for "correct vs wrong" everywhere. With the
                         # original 0-clamp the policy got stuck in a dead zone at init
                         # (rollouts ~7× over median budget → penalty exceeded 1.0 →
                         # every correct rollout clamped to 0 → no within-group variance →
                         # zero gradient).
DEFAULT_EPS = 0.1        # sat_budget correctness floor (multiplier on c). Set to 0.0 to
                         # recover the original strict-clamp behavior.


# ---------------------------------------------------------------------------
# 1. Answer parsing (last \boxed{...} number + correctness)
# ---------------------------------------------------------------------------

def extract_boxed_number(text: str) -> str | None:
    """Pull the last \\boxed{...} numeric content out of a completion.

    Returns None if no boxed expression exists OR if the content has no number.
    """
    matches = BOXED_RE.findall(text)
    if not matches:
        return None
    candidate = matches[-1]
    num = NUM_RE.search(candidate)
    return num.group(0) if num else None


def is_correct(completion: str, gt_answer) -> bool:
    """True if the completion's last boxed answer parses to gt_answer as float."""
    pred = extract_boxed_number(completion)
    if pred is None:
        return False
    try:
        return float(pred) == float(gt_answer)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# 2. Think/post split + chunker
# ---------------------------------------------------------------------------

def split_think(completion: str) -> tuple[str, str]:
    """Return (think_text, post_text). If no </think>, post is empty.

    The think section excludes both the opening and closing tags so downstream
    chunking sees only the reasoning content.
    """
    if THINK_OPEN in completion:
        completion = completion.split(THINK_OPEN, 1)[1]
    end = completion.find(THINK_CLOSE)
    if end == -1:
        return completion, ""
    return completion[:end], completion[end + len(THINK_CLOSE):]


def format_bonus(completion: str) -> float:
    """Small format-shaping signal in [0, 1], OFF by default in training.

    0.5 for closing the reasoning (</think> present) + 0.5 for emitting a
    \\boxed{...}. Format-only by construction, so it never rewards a short WRONG
    answer over a long one - it only nudges the policy to finish and box. The
    difficulty filter already guarantees nonzero group variance, so this is an
    ablation knob (train_grpo.py --dense-coef), not the dead-group fix.
    """
    score = 0.0
    if THINK_CLOSE in (completion or ""):
        score += 0.5
    if BOXED_RE.search(completion or ""):
        score += 0.5
    return score


_SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\\$])")

def split_thinking_into_chunks(thinking: str) -> list[str]:
    """Split a thinking string into sentence-ish chunks.

    Lighter than the NLTK splitter used offline; the exact chunk
    boundaries don't need to match the offline dataset because RL operates
    on fresh rollouts. What matters is that the boundaries are stable
    across calls so the per-chunk P(answer) trajectory is well-defined.

    Returns a list of non-empty chunks; each chunk's `.strip()` is preserved
    on the inside but trailing whitespace between chunks is dropped at the
    join site (so chunk text doesn't end in spaces).
    """
    thinking = thinking.strip()
    if not thinking:
        return []
    parts = _SENT_END_RE.split(thinking)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# 3. Token-counting helper (length penalty)
# ---------------------------------------------------------------------------

def n_tokens(completion: str, tokenizer) -> int:
    """Count tokens in a completion. Used for length-penalty reward.

    If `tokenizer` is None (test mode), fall back to whitespace-tokenization
    so the reward function is still exercisable without a real tokenizer.
    """
    if tokenizer is None:
        return len(completion.split())
    return len(tokenizer.encode(completion, add_special_tokens=False))


# ---------------------------------------------------------------------------
# 4. Pure reward functions (no model needed)
# ---------------------------------------------------------------------------

def correctness_reward(completion: str, gt_answer) -> float:
    """1.0 if completion's boxed answer matches gt; else 0.0."""
    return 1.0 if is_correct(completion, gt_answer) else 0.0


def length_penalty_reward(
    completion: str,
    gt_answer,
    tokenizer=None,
    L_target: int = DEFAULT_L_TARGET,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """R = correctness - α · max(0, length - L_target).

    Length is counted on the full completion (think + post). α is in
    units of "reward per token over budget."
    """
    c = correctness_reward(completion, gt_answer)
    L = n_tokens(completion, tokenizer)
    overrun = max(0, L - L_target)
    return c - alpha * overrun


# ---------------------------------------------------------------------------
# 5. Saturation scorer - needs a model.
# ---------------------------------------------------------------------------

@dataclass
class SaturationScore:
    """Result of scoring a single rollout for saturation.

    saturation_chunk: int | None  - first chunk index where first_prob ≥ τ,
                                    or None if τ was never reached.
    n_chunks:         int         - total chunks scored.
    per_chunk_probs:  list[float] - P(first answer token) at each chunk boundary.
    """
    saturation_chunk: int | None
    n_chunks: int
    per_chunk_probs: list[float]


class SaturationScorer:
    """Compute P(\\boxed{gt_answer}) at each chunk boundary of a rollout.

    Holds references to a model + tokenizer (caller-provided) but does NOT
    own them. Built around a single forward pass per chunk; total cost is
    O(n_chunks) per rollout. For a typical 10-chunk rollout that's 10
    forward passes - significant overhead vs pure outcome reward, but
    tractable inside a GRPO training loop with 8 rollouts/step.

    Usage:
        scorer = SaturationScorer(model, tokenizer, tau=0.9)
        score = scorer.score(rollout_completion, problem_text, gt_answer)
        if score.saturation_chunk is not None and is_correct(rollout, gt):
            bonus = 1.0
    """

    def __init__(self, model, tokenizer, tau: float = DEFAULT_TAU):
        self.model = model
        self.tokenizer = tokenizer
        self.tau = tau

    def _build_chat_prefix(self, problem_text: str) -> str:
        """Build the chat prefix (user message + generation prompt) for scoring."""
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": problem_text}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _answer_logprobs(self, chat_prefix: str, thinking: str, gt_answer: str):
        """Shared forward for the answer-position scorers.

        Returns (log_probs, first_token_id) where log_probs is the
        full-vocab log-softmax distribution over the FIRST answer token
        given `chat_prefix + thinking + scaffold`, and first_token_id is the
        first token of gt_answer in that sequence. Returns (None, None) for
        malformed states (empty/degenerate answer position).

        Both `_score_one_state` (label-dependent P(gt)) and `_score_one_state_full`
        (adds the label-FREE max-prob / entropy proxies) read this one forward,
        so the scaffold/token-alignment logic lives in a single place.
        """
        import torch
        import torch.nn.functional as F

        scaffold_text = thinking + SCAFFOLD_SUFFIX
        full_text = chat_prefix + scaffold_text + gt_answer + SCAFFOLD_CLOSER

        before_ids = self.tokenizer.encode(chat_prefix + scaffold_text, add_special_tokens=False)
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)

        # Advance past the common prefix; the first divergent index is where
        # the answer's first token starts in the full sequence.
        i = 0
        while i < len(before_ids) and i < len(full_ids) and before_ids[i] == full_ids[i]:
            i += 1
        answer_start = i
        if answer_start >= len(full_ids) - 1:
            return None, None

        device = next(self.model.parameters()).device
        inp = torch.tensor([full_ids], device=device)
        with torch.no_grad():
            out = self.model(inp)
        logits = out.logits[0]  # [seq_len, V]
        # logits[t] predicts token at position t+1, so the distribution over
        # the first answer token is at logits[answer_start - 1].
        first_logits = logits[answer_start - 1].float()
        log_probs = F.log_softmax(first_logits, dim=-1)
        return log_probs, full_ids[answer_start]

    def _score_one_state(self, chat_prefix: str, thinking: str, gt_answer: str) -> float:
        """Return P(first token of gt_answer | chat_prefix + thinking + scaffold).

        Uses log-softmax of the answer-position logits to get a single-token conditional.

        Returns float('nan') for malformed inputs (empty answer, etc.).
        """
        log_probs, first_token_id = self._answer_logprobs(chat_prefix, thinking, gt_answer)
        if log_probs is None:
            return float("nan")
        return float(log_probs[first_token_id].exp().item())

    def _score_one_state_full(self, chat_prefix: str, thinking: str, gt_answer: str) -> dict:
        """Like `_score_one_state` but returns the full answer-position summary
        from the SAME single forward:

            {p_gt, ans_max_prob, ans_entropy, ans_top_is_gt}

        - p_gt:         P(first gt token)             - label-DEPENDENT (the canonical signal)
        - ans_max_prob: max over vocab of P(·)        - label-FREE proxy A (model's confidence
                                                          in its OWN top answer token)
        - ans_entropy:  entropy of P(·) in nats       - label-FREE proxy A (low ⇒ committed)
        - ans_top_is_gt: whether argmax == gt token   - diagnostic for proxy calibration

        The label-free fields need the boxed scaffold but NOT the gold answer,
        so a threshold on `ans_max_prob` (or `ans_entropy`) is usable as an
        inference-time stopping rule. Returns NaNs / False for malformed states.
        """
        log_probs, first_token_id = self._answer_logprobs(chat_prefix, thinking, gt_answer)
        if log_probs is None:
            return {"p_gt": float("nan"), "ans_max_prob": float("nan"),
                    "ans_entropy": float("nan"), "ans_top_is_gt": False}
        probs = log_probs.exp()
        max_prob, top_id = probs.max(dim=-1)
        entropy = float(-(probs * log_probs).sum().item())
        return {
            "p_gt": float(probs[first_token_id].item()),
            "ans_max_prob": float(max_prob.item()),
            "ans_entropy": entropy,
            "ans_top_is_gt": int(top_id.item()) == int(first_token_id),
        }

    def _generation_confidence(self, chat_prefix: str, thinking: str):
        """Label-free, scaffold-free generation-time confidence (proxy B).

        One forward over `chat_prefix + thinking` (NO boxed scaffold, NO gold).
        For each thinking-token position, returns the max-prob and entropy
        (nats) of the next-token distribution that token was drawn from. On the
        diverse-base partition the rollouts were sampled by the base model, so
        re-scoring under base reconstructs the true generation-time
        distribution (teacher-forced on the model's own samples) - this is the
        ~free signal vLLM could emit directly from logprobs at sampling time.

        Returns (think_token_ids, max_probs, entropies), aligned: max_probs[j]
        / entropies[j] summarize the distribution that produced
        think_token_ids[j]. Empty lists if the thinking is empty. Note: the
        thinking-token boundary is recovered by retokenizing `chat_prefix`
        alone, which can shift by a token or two vs the in-context
        tokenization - fine for per-chunk aggregates (the consumer buckets
        these into chunks).
        """
        import torch
        import torch.nn.functional as F

        prefix_ids = self.tokenizer.encode(chat_prefix, add_special_tokens=False)
        full_ids = self.tokenizer.encode(chat_prefix + thinking, add_special_tokens=False)
        start = len(prefix_ids)
        if start < 1 or len(full_ids) - start < 1:
            return [], [], []

        device = next(self.model.parameters()).device
        inp = torch.tensor([full_ids], device=device)
        with torch.no_grad():
            out = self.model(inp)
        # Row p-1 predicts the token at position p. We want predictions for the
        # thinking-token positions start..len-1, i.e. rows start-1..len-2.
        rows = out.logits[0][start - 1: len(full_ids) - 1].float()  # [n_think, V]
        log_probs = F.log_softmax(rows, dim=-1)
        probs = log_probs.exp()
        max_probs = probs.max(dim=-1).values
        entropies = -(probs * log_probs).sum(dim=-1)
        return full_ids[start:], max_probs.tolist(), entropies.tolist()

    def score(self, completion: str, problem_text: str, gt_answer) -> SaturationScore:
        thinking, _post = split_think(completion)
        chunks = split_thinking_into_chunks(thinking)
        if not chunks:
            return SaturationScore(saturation_chunk=None, n_chunks=0, per_chunk_probs=[])

        chat_prefix = self._build_chat_prefix(problem_text)
        gt_str = str(gt_answer)

        per_chunk_probs: list[float] = []
        saturation_chunk: int | None = None
        # State k = thinking content up to and INCLUDING chunk k (i.e. after
        # the model has emitted chunks [0..k]). Score n states, one per chunk
        # boundary.
        running = ""
        for k, ch in enumerate(chunks):
            running = (running + " " + ch).strip() if running else ch
            p = self._score_one_state(chat_prefix, running, gt_str)
            per_chunk_probs.append(p)
            if saturation_chunk is None and p == p and p >= self.tau:  # p==p excludes NaN
                saturation_chunk = k

        return SaturationScore(
            saturation_chunk=saturation_chunk,
            n_chunks=len(chunks),
            per_chunk_probs=per_chunk_probs,
        )


def saturation_reward(
    completion: str,
    gt_answer,
    scorer: SaturationScorer,
    problem_text: str,
    beta: float = DEFAULT_BETA,
) -> float:
    """R = correctness + β · saturation_bonus, correctness-gated.

    saturation_bonus = 1.0 if (a) the rollout is correct AND (b) saturation
    was reached (P(gt) >= τ at some chunk boundary), else 0.0. The
    correctness gate prevents the model from learning to be confidently wrong
    (see wrong-problem findings).
    """
    c = correctness_reward(completion, gt_answer)
    if c < 1.0:
        return c
    score = scorer.score(completion, problem_text, gt_answer)
    bonus = 1.0 if score.saturation_chunk is not None else 0.0
    return c + beta * bonus


def saturation_reward_delta(
    completion: str,
    gt_answer,
    scorer: SaturationScorer,
    problem_text: str,
    beta: float = DEFAULT_BETA,
) -> float:
    """R = correctness + β · Σ max(0, P_k − P_{k-1}), correctness-gated.

    Per-step shaped variant of `saturation_reward`. Rewards each chunk by
    the positive jump in P(gt) it produced; steps that didn't move P (or
    moved it down) contribute 0. Total bonus is bounded in [0, 1] because
    P ∈ [0, 1] and only positive jumps are summed - same scale as the
    binary version, so β=0.5 keeps reward magnitudes comparable.

    Correctness-gated, same anti-confidently-wrong defense as the binary
    version. NaN per-chunk probs (from malformed scoring states) are
    skipped without crashing the reward.
    """
    c = correctness_reward(completion, gt_answer)
    if c < 1.0:
        return c
    score = scorer.score(completion, problem_text, gt_answer)
    if score.n_chunks < 2:
        return c
    probs = score.per_chunk_probs
    bonus = 0.0
    for k in range(1, len(probs)):
        d = probs[k] - probs[k - 1]
        if d == d and d > 0:  # d == d filters NaN
            bonus += d
    return c + beta * bonus


def saturation_budget_mult_reward(
    completion: str,
    gt_answer,
    budget: int | None,
    tokenizer=None,
) -> float:
    """R = correctness × min(1, budget / max(1, L)), correctness-gated.

    Multiplicative budget reward. Unlike the subtractive saturation_budget_reward, this can NEVER
    dead-zone: for any L > budget, R is strictly positive and strictly
    decreasing in L. The gradient w.r.t. length is non-zero everywhere above
    budget, so GRPO always has within-group variance for compression signal.

    Wrong rollouts return 0 (correctness gate, anti-confidently-wrong). When
    `budget` is None (problem never saturated in offline profile), falls
    back to pure correctness.

    No clamps, no floor, no special cases. The reward shape is the diagnostic.
    """
    c = correctness_reward(completion, gt_answer)
    if c < 1.0:
        return c
    if budget is None or budget <= 0:
        return c
    L = n_tokens(completion, tokenizer)
    if L <= budget:
        return c
    return c * (budget / L)


def saturation_budget_mult_clip_reward(
    completion: str,
    gt_answer,
    budget: int | None,
    tokenizer=None,
    alpha: float = 0.7,
) -> float:
    """R = correctness × max(alpha, min(1, budget / max(1, L))), correctness-gated.

    Asymmetric clipped variant of saturation_budget_mult. Same flat-then-sloped
    shape up to L = budget/alpha; beyond that, R is floored at c·alpha - no
    further dR/dL signal. Eliminates the overshoot pattern where the
    multiplicative reward kept pulling L down past the answerable threshold.

    Hyperparameter: alpha ∈ [0, 1]. With alpha=0.7 the deadband starts at
    L ≈ 1.43·budget; with alpha=0.5 at L = 2·budget. alpha=0.0 collapses to
    saturation_budget_mult_reward (the floor never binds). alpha=1.0 makes
    the floor coincide with the cap → reward is just c (pure correctness, no
    compression signal at all).

    Wrong rollouts return 0 (correctness gate). When budget is None or
    non-positive, falls back to pure correctness.
    """
    c = correctness_reward(completion, gt_answer)
    if c < 1.0:
        return c
    if budget is None or budget <= 0:
        return c
    L = n_tokens(completion, tokenizer)
    if L <= budget:
        return c
    return c * max(alpha, budget / L)


def saturation_budget_reward(
    completion: str,
    gt_answer,
    budget: int | None,
    tokenizer=None,
    gamma: float = DEFAULT_GAMMA,
    eps: float = DEFAULT_EPS,
) -> float:
    """R = max(eps·c, c − γ · max(0, L − budget) / budget), correctness-gated.

    Uses an offline per-problem token budget pre-computed from the saturation
    profile (first chunk where P(gt) ≥ τ). The penalty is
    normalized by budget so it's scale-free across easy/hard problems - a
    2× overrun is the same penalty everywhere.

    Correctness-gated like saturation_reward: wrong rollouts get 0 with no
    length penalty (anti-confidently-wrong). If `budget` is None (problem
    never saturated in the offline profile), we have no signal so we fall
    back to pure correctness.

    Floor at eps·c (eps=0.1 by default): every correct rollout retains a
    minimum reward of 0.1 no matter how far over budget. This preserves a
    positive advantage for "correct vs wrong" in every group, including the
    dead-zone regime where the penalty exceeds c. The compression gradient
    is intact for overrun_frac ∈ [0, (1-eps)/γ]; beyond that the floor binds
    and the reward is locally flat, but the model still receives a clean
    correctness signal there. Set eps=0.0 to recover the original strict
    clamp (caused the dead-zone failure in the first sat_budget run).
    """
    c = correctness_reward(completion, gt_answer)
    if c < 1.0:
        return c
    if budget is None or budget <= 0:
        return c
    L = n_tokens(completion, tokenizer)
    overrun_frac = max(0, L - budget) / budget
    return max(eps * c, c - gamma * overrun_frac)


# ---------------------------------------------------------------------------
# 6. math_verify gate + LIVE saturation reward
# ---------------------------------------------------------------------------
# Power sat_live_clip (the live per-rollout reward) and the len baseline on
# hard/symbolic benchmarks. The gates above use is_correct (numeric float match,
# GSM8K) which returns False on symbolic answers like \sqrt{51}. math_verify
# needs the gold WRAPPED ($...$) or every comparison is False.

def _wrap_gold(gt) -> str:
    s = str(gt).strip()
    return s if (s.startswith("$") or s.startswith("\\boxed")) else f"${s}$"


_MV = None  # cached (parse, verify) after first import; False if unavailable

def is_correct_mathverify(completion: str, gt_answer) -> bool:
    """Correctness via math_verify with the wrapped-gold fix.
    Answer side = full completion. Falls back to numeric is_correct if
    math_verify is unavailable (so the self-tests still run)."""
    global _MV
    if completion is None or gt_answer is None:
        return False
    if _MV is None:
        try:
            from math_verify import parse as _p, verify as _v
            _MV = (_p, _v)
        except Exception:
            _MV = False
    if _MV is False:
        return is_correct(completion, gt_answer)
    parse, verify = _MV
    try:
        return bool(verify(parse(_wrap_gold(gt_answer)), parse(str(completion))))
    except Exception:
        return False


def first_saturation(scorer: "SaturationScorer", completion: str,
                     problem_text: str, gt_answer, tokenizer=None,
                     max_chunks: int = 24):
    """LIVE early-exit saturation under the CURRENT policy (scorer.model): scan
    thinking chunks computing P(gt), STOP at the first chunk with P(gt) >= tau.
    Returns (saturation_chunk_idx, s_live_tokens), or (None, None) if it never
    saturates within `max_chunks`.

    `max_chunks` BOUNDS the per-rollout cost (one forward/chunk on the policy
    model). Early-exit alone is cheap only when a rollout saturates early
    (median chunk 0-1); but a hard rollout that never commits would
    otherwise be scanned to its full length (~68 chunks at 8k → minutes/step).
    Capping at 24 captures essentially all real early-commit signals while
    keeping the scorer overhead bounded regardless of completion length; a
    rollout that only "saturates" past chunk 24 is treated as non-saturating
    (gets pure-correctness reward, no compression pressure)."""
    thinking, _ = split_think(completion)
    chunks = split_thinking_into_chunks(thinking)
    if not chunks:
        return None, None
    chat_prefix = scorer._build_chat_prefix(problem_text)
    gt_str = str(gt_answer)
    running = ""
    for k, ch in enumerate(chunks[:max_chunks]):
        running = (running + " " + ch).strip() if running else ch
        p = scorer._score_one_state(chat_prefix, running, gt_str)
        if p == p and p >= scorer.tau:   # p==p excludes NaN
            return k, n_tokens(running, tokenizer)
    return None, None


def saturation_live_clip_reward(
    completion: str,
    gt_answer,
    scorer: "SaturationScorer",
    problem_text: str,
    tokenizer=None,
    alpha: float = 0.7,
    curriculum_mult: float = 1.0,
    max_chunks: int = 24,
) -> float:
    """R = c · max(alpha, min(1, S_live / L)), gated by math_verify.

    LIVE analog of saturation_budget_mult_clip_reward: S_live is measured ON
    THIS ROLLOUT under the current policy (first chunk where P(gt) >= tau, in
    tokens) - not a frozen offline budget. Orthogonal to length and learnable
    by construction. Design choices: L = total tokens, curriculum
    scales S_live, clip math reused.

      wrong (c=0)                   -> 0.0   (anti-confidently-wrong)
      correct but never saturates   -> c     (pure correctness, no pressure)
      correct and saturates         -> c · max(alpha, min(1, S_eff / L))
    """
    c = 1.0 if is_correct_mathverify(completion, gt_answer) else 0.0
    if c < 1.0:
        return 0.0
    sat_chunk, s_live = first_saturation(scorer, completion, problem_text,
                                         gt_answer, tokenizer, max_chunks=max_chunks)
    if sat_chunk is None or s_live is None:
        return c
    s_eff = max(1, int(round(s_live * curriculum_mult)))
    L = n_tokens(completion, tokenizer)
    if L <= s_eff:
        return c
    return c * max(alpha, s_eff / L)


def _commit_blend(c: float, s_live: int | None, L: int,
                  alpha: float, beta: float, curriculum_mult: float = 1.0) -> float:
    """Pure arithmetic core of saturation_commit_reward (model-free, unit-testable).

    R = c + beta · commit, where commit fires on SATURATION (not final correctness):
      commit = max(alpha, min(1, S_eff / L))   if the rollout saturated (s_live not None)
               0.0                             if it never saturated
    S_eff = round(s_live · curriculum_mult). When L <= S_eff, commit clamps to 1.0.
    """
    if s_live is None:
        return c                                  # never had it -> base correctness only
    s_eff = max(1, int(round(s_live * curriculum_mult)))
    commit = 1.0 if L <= s_eff else max(alpha, s_eff / L)
    return c + beta * commit


def saturation_commit_reward(
    completion: str,
    gt_answer,
    scorer: "SaturationScorer",
    problem_text: str,
    tokenizer=None,
    alpha: float = 0.5,
    beta: float = 0.5,
    curriculum_mult: float = 1.0,
    max_chunks: int = 24,
) -> float:
    """R = c + beta · commit - saturation term DECOUPLED from final correctness.

    The fix for the talk-out null (sat_live_clip gates the saturation term on final
    correctness `c`, so it is inert on every wrong-final rollout - exactly the
    talk-out pool it was meant to rescue). Here `commit` keys off SATURATION
    (P(gt) >= tau reached on this rollout), so it produces gradient on wrong-final
    rollouts too, rewarding "commit at saturation, drop the post-saturation tail".

      c      = 1 if final answer correct (math_verify, wrapped gold) else 0
      commit = max(alpha, min(1, S_eff / L))  if saturated, else 0

    Ordering (alpha=0.5, beta=0.5): correct+commit 1.50 > correct+ramble 1.25 >
    correct+no-sat 1.00 > talk-out commit 0.50 > talk-out ramble 0.25 > genuine-fail 0.
    Correctness strictly dominates (any correct >= 1.0 > any wrong <= 0.5+beta·0... i.e.
    <= beta), so the policy cannot trade accuracy for commitment. The saturation label
    uses P(gt) (training-time gold), so commit credit is given only when the model
    genuinely had high P on the gold answer at some chunk.
    """
    c = 1.0 if is_correct_mathverify(completion, gt_answer) else 0.0
    _sat_chunk, s_live = first_saturation(scorer, completion, problem_text,
                                          gt_answer, tokenizer, max_chunks=max_chunks)
    L = n_tokens(completion, tokenizer)
    return _commit_blend(c, s_live, L, alpha, beta, curriculum_mult)


def length_penalty_reward_mv(
    completion: str,
    gt_answer,
    tokenizer=None,
    L_target: int = DEFAULT_L_TARGET,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """math_verify-gated length penalty - the tuned-len BASELINE on hard math.
    R = c - alpha · max(0, L - L_target); c via math_verify (wrapped gold)."""
    c = 1.0 if is_correct_mathverify(completion, gt_answer) else 0.0
    L = n_tokens(completion, tokenizer)
    return c - alpha * max(0, L - L_target)


# ---------------------------------------------------------------------------
# Self-tests (run with `python rewards.py`)
# ---------------------------------------------------------------------------

def _run_tests() -> None:
    print("rewards.py self-tests")
    print("-" * 60)

    # extract_boxed_number
    assert extract_boxed_number("the answer is \\boxed{42}.") == "42"
    assert extract_boxed_number("first \\boxed{1} then \\boxed{2}") == "2", "uses last"
    assert extract_boxed_number("no box here") is None
    assert extract_boxed_number("\\boxed{abc}") is None, "no number inside"
    assert extract_boxed_number("\\boxed{ -3.5 }") == "-3.5"
    print("  ✓ extract_boxed_number")

    # is_correct
    assert is_correct("\\boxed{42}", 42)
    assert is_correct("\\boxed{42.0}", 42)
    assert not is_correct("\\boxed{41}", 42)
    assert not is_correct("no box", 42)
    print("  ✓ is_correct")

    # split_think
    t, p = split_think("<think>reasoning</think>final")
    assert t == "reasoning" and p == "final"
    t, p = split_think("<think>still thinking")
    assert t == "still thinking" and p == ""
    t, p = split_think("no tags at all")
    assert t == "no tags at all" and p == ""
    print("  ✓ split_think")

    # split_thinking_into_chunks
    chunks = split_thinking_into_chunks("First sentence. Second sentence. Third one.")
    assert len(chunks) == 3, chunks
    assert chunks[0] == "First sentence."
    chunks = split_thinking_into_chunks("")
    assert chunks == []
    chunks = split_thinking_into_chunks("just one no-end punct")
    assert chunks == ["just one no-end punct"]
    print("  ✓ split_thinking_into_chunks")

    # correctness_reward
    assert correctness_reward("<think>x</think>\\boxed{7}", 7) == 1.0
    assert correctness_reward("<think>x</think>\\boxed{8}", 7) == 0.0
    print("  ✓ correctness_reward")

    # length_penalty_reward (whitespace tokenizer fallback)
    # Build a completion: 1 reward (correct) minus alpha * overrun
    short = "\\boxed{7}"  # 1 wsp-token, well under L_target
    assert length_penalty_reward(short, 7, tokenizer=None) == 1.0
    long = "word " * 500 + "\\boxed{7}"  # ~501 wsp-tokens
    L = len(long.split())
    expected = 1.0 - DEFAULT_ALPHA * max(0, L - DEFAULT_L_TARGET)
    assert abs(length_penalty_reward(long, 7) - expected) < 1e-9
    # Wrong answer + long: starts at 0, then gets penalized further
    wrong_long = "word " * 500 + "\\boxed{8}"
    Lw = len(wrong_long.split())
    expected_wrong = 0.0 - DEFAULT_ALPHA * max(0, Lw - DEFAULT_L_TARGET)
    assert abs(length_penalty_reward(wrong_long, 7) - expected_wrong) < 1e-9
    print("  ✓ length_penalty_reward (whitespace tokenizer fallback)")

    # saturation_budget_reward (whitespace tokenizer fallback)
    # Default γ=0.15, eps=0.1: correct rollouts never drop below 0.1·c=0.1.
    short_correct = "\\boxed{7}"  # 1 wsp-token, well under budget
    assert saturation_budget_reward(short_correct, 7, budget=100) == 1.0
    # Correct, exactly at budget → no penalty
    at_budget = "word " * 99 + "\\boxed{7}"  # 100 wsp-tokens
    assert saturation_budget_reward(at_budget, 7, budget=100) == 1.0
    # Correct, 2× over budget → reward = 1 - 0.15·1 = 0.85 (above floor)
    over_2x = "word " * 199 + "\\boxed{7}"  # 200 wsp-tokens
    assert abs(saturation_budget_reward(over_2x, 7, budget=100) - 0.85) < 1e-9
    # Correct, 5× over → reward = 1 - 0.15·4 = 0.4 (above floor)
    over_5x = "word " * 499 + "\\boxed{7}"  # 500 wsp-tokens
    assert abs(saturation_budget_reward(over_5x, 7, budget=100) - 0.4) < 1e-9
    # Correct, 10× over → 1 - 1.35 = -0.35, floored to eps=0.1 (NOT 0.0)
    over_10x = "word " * 999 + "\\boxed{7}"
    assert abs(saturation_budget_reward(over_10x, 7, budget=100) - 0.1) < 1e-9
    # Wrong over budget → correctness gate, reward 0.0 (no negative tail, no floor)
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_reward(wrong_over, 7, budget=100) == 0.0
    # Invariant: correct (any length) > wrong (any length) - strict, by eps·c
    assert saturation_budget_reward(over_10x, 7, budget=100) > saturation_budget_reward(wrong_over, 7, budget=100)
    # budget=None (unsaturated problem) → pure correctness, no floor path
    assert saturation_budget_reward(over_5x, 7, budget=None) == 1.0
    assert saturation_budget_reward(wrong_over, 7, budget=None) == 0.0
    # eps=0.0 recovers the original strict-clamp behavior
    assert saturation_budget_reward(over_10x, 7, budget=100, eps=0.0) == 0.0
    assert saturation_budget_reward(over_5x, 7, budget=100, gamma=1.0, eps=0.0) == 0.0  # 1 - 4 → clamped
    # γ override + floor
    assert abs(saturation_budget_reward(over_2x, 7, budget=100, gamma=0.5) - 0.5) < 1e-9
    assert abs(saturation_budget_reward(over_5x, 7, budget=100, gamma=1.0) - 0.1) < 1e-9  # 1-4 → floor
    print("  ✓ saturation_budget_reward (whitespace tokenizer fallback)")

    # saturation_budget_mult_reward (multiplicative shape)
    short_correct = "\\boxed{7}"
    assert saturation_budget_mult_reward(short_correct, 7, budget=100) == 1.0
    at_budget = "word " * 99 + "\\boxed{7}"  # 100 wsp-tokens
    assert saturation_budget_mult_reward(at_budget, 7, budget=100) == 1.0
    over_2x = "word " * 199 + "\\boxed{7}"   # 200 wsp-tokens
    assert abs(saturation_budget_mult_reward(over_2x, 7, budget=100) - 0.5) < 1e-9
    over_5x = "word " * 499 + "\\boxed{7}"   # 500 wsp-tokens
    assert abs(saturation_budget_mult_reward(over_5x, 7, budget=100) - 0.2) < 1e-9
    over_10x = "word " * 999 + "\\boxed{7}"  # 1000 wsp-tokens
    assert abs(saturation_budget_mult_reward(over_10x, 7, budget=100) - 0.1) < 1e-9
    wrong_over = "word " * 199 + "\\boxed{8}"
    assert saturation_budget_mult_reward(wrong_over, 7, budget=100) == 0.0
    # Correctness strictly dominates wrong at any length
    assert saturation_budget_mult_reward(over_10x, 7, budget=100) > saturation_budget_mult_reward(wrong_over, 7, budget=100)
    # Below budget → full credit (no bonus for going lower)
    short_correct2 = "\\boxed{7}"  # 1 wsp-token
    assert saturation_budget_mult_reward(short_correct2, 7, budget=100) == 1.0
    # budget=None → pure correctness
    assert saturation_budget_mult_reward(over_5x, 7, budget=None) == 1.0
    assert saturation_budget_mult_reward(wrong_over, 7, budget=None) == 0.0
    print("  ✓ saturation_budget_mult_reward (whitespace tokenizer fallback)")

    # _commit_blend - the model-free core of saturation_commit_reward.
    # Ordering at alpha=0.5, beta=0.5 (see saturation_commit_reward docstring).
    cb = _commit_blend
    # correct, committed at saturation (L <= s_eff) -> 1 + 0.5·1 = 1.5
    assert abs(cb(1.0, s_live=100, L=100, alpha=0.5, beta=0.5) - 1.5) < 1e-9
    assert abs(cb(1.0, s_live=100, L=80,  alpha=0.5, beta=0.5) - 1.5) < 1e-9  # L<s_eff clamps to 1
    # correct, saturated with a 2x tail -> commit=max(0.5, 0.5)=0.5 -> 1.25
    assert abs(cb(1.0, s_live=100, L=200, alpha=0.5, beta=0.5) - 1.25) < 1e-9
    # correct, saturated with a 10x tail -> commit floored at alpha=0.5 -> 1.25
    assert abs(cb(1.0, s_live=100, L=1000, alpha=0.5, beta=0.5) - 1.25) < 1e-9
    # correct, never saturated -> base correctness only, no commit credit
    assert abs(cb(1.0, s_live=None, L=500, alpha=0.5, beta=0.5) - 1.0) < 1e-9
    # TALK-OUT (wrong-final but saturated): now NON-ZERO gradient
    assert abs(cb(0.0, s_live=100, L=100, alpha=0.5, beta=0.5) - 0.5) < 1e-9   # committed short
    assert abs(cb(0.0, s_live=100, L=1000, alpha=0.5, beta=0.5) - 0.25) < 1e-9  # long ramble (floored)
    # genuine-fail (wrong, never saturated) -> 0
    assert cb(0.0, s_live=None, L=500, alpha=0.5, beta=0.5) == 0.0
    # Invariants: correctness strictly dominates; commit monotone in tightness; talk-out > genuine-fail
    assert cb(1.0, 100, 1000, 0.5, 0.5) > cb(0.0, 100, 100, 0.5, 0.5)            # any correct > any wrong
    assert cb(0.0, 100, 100, 0.5, 0.5) > cb(0.0, 100, 1000, 0.5, 0.5)           # tighter commit better
    assert cb(0.0, 100, 1000, 0.5, 0.5) > cb(0.0, None, 1000, 0.5, 0.5)         # talk-out > genuine-fail
    # alpha=0.3 lets the tail penalty bite harder; beta scales the commit term
    assert abs(cb(1.0, 100, 1000, 0.3, 0.5) - (1.0 + 0.5 * 0.3)) < 1e-9
    assert abs(cb(0.0, 100, 100, 0.5, 1.0) - 1.0) < 1e-9                        # beta=1.0 commit-short
    # curriculum_mult scales s_eff: mult=2 -> s_eff=200, L=200 -> commit clamps to 1.0
    assert abs(cb(1.0, 100, 200, 0.5, 0.5, curriculum_mult=2.0) - 1.5) < 1e-9
    print("  ✓ _commit_blend (saturation_commit_reward core)")

    # saturation_reward / saturation_commit_reward with scorer: skipped (needs a model)
    print("  ⊘ saturation_reward (needs model - exercised in the GRPO trainer sanity check)")

    print("-" * 60)
    print("all tests passed")


if __name__ == "__main__":
    _run_tests()
