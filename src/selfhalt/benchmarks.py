"""Benchmark loader (AMC / AIME / hard-MATH / MATH-500).

Returns a uniform list of problem dicts regardless of the source schema:

    {"source_idx": int, "problem_text": str, "gt_answer": str,
     "level": int|None, "subject": str|None, "benchmark": str}

Schemas differ across HF datasets (problem/Problem/question; answer/Answer), so
column names are auto-detected from candidate lists rather than hard-coded - this
keeps the loader robust if a dataset id is swapped for an equivalent one.

`gt_answer` is kept as a string; the grader wraps it (`$...$`) before math_verify
(the load-bearing grader fix). AIME/AMC answers are integers
(0-999), which wrap and parse fine.

NOTE: the HF dataset ids below are best-guess canonical sources - CONFIRM /
override before a real run (see README "TO CONFIRM"). Override per-call with
`hf_id=`.
"""
from __future__ import annotations

# benchmark -> (hf_id, config, split, level_filter)
#   level_filter: keep only these MATH levels (None = all / N/A)
BENCHMARKS = {
    "math500":   ("HuggingFaceH4/MATH-500", None, "test", None),
    "math_hard": ("HuggingFaceH4/MATH-500", None, "test", (4, 5)),
    "amc":       ("AI-MO/aimo-validation-amc", None, "train", None),   # ~83 AMC12 problems
    "aime24":    ("Maxwell-Jia/AIME_2024", None, "train", None),       # 30 problems
    "aime25":    ("yentinglin/aime_2025", None, "train", None),        # CONFIRM id/split
    # --- training pools (hard math RL data; used by train_grpo.py) ---
    # DeepScaleR: ~40k hard competition problems (AIME pre-2024, AMC, Omni-MATH,
    # MATH) curated for RL. CONTAMINATION: pre-2024, so disjoint from the AIME24/
    # AIME25 eval (clean headline); may overlap AMC23 (treat AMC eval as secondary).
    "deepscaler": ("agentica-org/DeepScaleR-Preview-Dataset", None, "train", None),
}

_PROBLEM_COLS = ("problem", "Problem", "question", "Question", "prompt")
_ANSWER_COLS = ("answer", "Answer", "gt", "solution_answer", "expected_answer")
_LEVEL_COLS = ("level", "Level")
_SUBJECT_COLS = ("subject", "Subject", "type", "category", "url")


def _pick(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


def load_benchmark(benchmark: str, hf_id: str | None = None,
                   split: str | None = None, limit: int | None = None,
                   filter_json: str | None = None):
    """Load `benchmark` into the uniform problem-dict list. `hf_id`/`split`
    override the registry (for a quick swap to an equivalent dataset).
    `filter_json`: path to a JSON with `kept_source_indices` (e.g. filter_goldilocks.json) -
    subset to exactly those dataset indices (for in-distribution eval on a trained pool)."""
    import json as _json
    from datasets import load_dataset

    if benchmark not in BENCHMARKS and hf_id is None:
        raise SystemExit(f"unknown benchmark {benchmark!r}; known: {list(BENCHMARKS)} "
                         f"(or pass hf_id=)")
    reg_id, config, reg_split, level_filter = BENCHMARKS.get(
        benchmark, (hf_id, None, "test", None))
    reg_id = hf_id or reg_id
    use_split = split or reg_split

    ds = load_dataset(reg_id, config, split=use_split) if config \
        else load_dataset(reg_id, split=use_split)
    cols = set(ds.column_names)
    pcol = _pick(cols, _PROBLEM_COLS)
    acol = _pick(cols, _ANSWER_COLS)
    if pcol is None or acol is None:
        raise SystemExit(
            f"{reg_id}: could not auto-detect problem/answer columns from {sorted(cols)}; "
            f"problem candidates={_PROBLEM_COLS}, answer candidates={_ANSWER_COLS}")
    lcol = _pick(cols, _LEVEL_COLS)
    scol = _pick(cols, _SUBJECT_COLS)

    out = []
    for i in range(len(ds)):
        item = ds[i]
        gt = str(item.get(acol, "")).strip()
        if not gt:
            continue
        lvl = None
        if lcol is not None and item.get(lcol) is not None:
            try:
                lvl = int(item[lcol])
            except (TypeError, ValueError):
                lvl = None
        if level_filter and lvl not in level_filter:
            continue
        out.append({
            "source_idx": i,
            "problem_text": item[pcol],
            "gt_answer": gt,
            "level": lvl,
            "subject": (item.get(scol) if scol else None),
            "benchmark": benchmark,
        })
    n_pre_filter = len(out)
    if filter_json:
        kept = set(_json.load(open(filter_json))["kept_source_indices"])
        out = [p for p in out if p["source_idx"] in kept]
        print(f"[load_benchmark] filter_json={filter_json}: kept {len(out)}/{n_pre_filter} "
              f"(requested {len(kept)} source indices)")
    if limit:
        out = out[:limit]
    return out, {"hf_id": reg_id, "split": use_split, "problem_col": pcol,
                 "answer_col": acol, "level_col": lcol, "n": len(out),
                 "filtered_from": n_pre_filter if filter_json else None}
