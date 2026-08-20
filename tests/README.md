# tests/

Unit tests for the load-bearing, pure-Python code that paper numbers depend on:
the answer grader, the reward/utility helpers, the halt-vector (value-axis)
construction, and the per-problem-adaptivity statistics. Heavy paths (remote
training/eval jobs, vLLM rollouts, the GPU saturation scorer) are exercised by
the in-job smoke checks under `src/selfhalt/` instead of here.

## Running

Each test file is self-contained and runs two ways:

```bash
python tests/test_rewards.py          # direct (no pytest dependency)
pytest tests/                         # or auto-discover test_* functions
```

Run the whole suite directly (the pinned environment has no pytest):

```bash
for f in tests/test_*.py; do python "$f" || break; done
```

## What's covered (live)

- `tests/test_rewards.py`, all pure reward functions in
  `src/selfhalt/rewards.py`, incl. `saturation_budget_mult_clip_reward`,
  `saturation_live_clip_reward`, `saturation_commit_reward`, plus the
  boxed-answer parsing and trace-splitting helpers used across every eval and
  data-builder (47 cases).
- `tests/test_value_axis.py`, the pure building blocks of the halt vector in
  `src/selfhalt/value_axis_core.py`: difference-of-means axis (Eq. 1),
  unit-normalization, cosine projection (Eq. 2), rank-based AUROC (with the
  float32 guard), best-layer pick, and the token/char-span helpers (14 cases).
- `tests/test_adaptivity.py`, the statistics behind the headline adaptivity
  result in `src/selfhalt/analyze_adaptivity_scatter.py`: Pearson/Spearman,
  ranking, percentile/CI, and an end-to-end `summarize` check on synthetic points
  that reproduces the adaptive-vs-blunt contrast (adaptive CI excludes zero; the
  constant-cut control straddles zero) (10 cases).
- `tests/test_math_grader.py`, the MATH gold-parse grader regression (the
  `$...$` gold wrap). Needs `math_verify`, which lives in the pinned job env but
  not a bare local checkout; when it is absent both runners **skip** these two
  tests rather than fail (2 cases).

## What's NOT unit-tested

- `SaturationScorer` and the live saturation scan, need a model on GPU; exercised
  by the in-job smokes (`SMOKE=1`) in `src/selfhalt/`.
- The model-dependent value-axis pieces (`all_layer_hidden`, `n_layers_of`) and
  the run-volume JSON join (`build_points`), the pure math around them is tested;
  the IO/GPU wrappers are covered by per-run smoke completions.
- Remote job entrypoints, covered by per-run smoke completions.
