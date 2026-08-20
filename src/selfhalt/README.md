# selfhalt, the halt-vector self-halt pipeline

The active pipeline for teaching `DeepSeek-R1-Distill-Qwen-7B` to halt its own
overthinking. A difference-of-means **halt vector at layer 18** is a causal stop knob;
`train_reptarget.py` internalizes that steering intervention into the weights via
**steered-activation reconstruction** (the recon self-halt). This folder also holds the eval
harness, the `B_end`/steering scan, and the prior-objective **baselines** (GRPO / SFT / DPO).
Full account: the paper (`../../paper/main.pdf`).

**Self-contained by design.** The scripts flat-import their siblings (`import rewards`,
`import value_axis_core`, `from benchmarks import …`), and the reward/scan core
(`rewards.py`, `analyze_saturation_scan.py`) is vendored here, so the whole folder uploads as
one unit. Keep it self-contained, don't add cross-folder imports.

## Running on Modal

Every training / evaluation job runs on Modal (H200 GPUs) through `modal_app.py`, which pins the
heavy stack in the image and uploads this folder to run remotely. Artifacts persist to the
`halt-vector-vol` Modal Volume (mounted at `/vol`).

```bash
pip install modal && modal setup            # once
modal run modal_app.py::make_overfit        # build the 24-problem train/holdout splits + B_end
modal run modal_app.py::build_value_axis --source math_lockon
modal run modal_app.py::steer_scan          # the causal knob: steer the halt vector, measure length
modal run modal_app.py::train_recon --out-tag champ_a25   # internalize it (the headline)
modal run modal_app.py::eval --benchmark amc --adapter /vol/champ_a25/adapter
modal run modal_app.py::deer --benchmark amc --threshold 0.95   # the DEER baseline
```

Every training/eval stage has a `modal_app.py` entrypoint (see the entrypoints at the bottom of
that file). The model and datasets are public, so no token is required; on rate limits, add a
Modal Secret named `huggingface` carrying `HF_TOKEN`.

## Benchmarks (the headline set)
- **AMC**, the first prize-check arena (the model is competent, so talk-outs stay in-band).
- **AIME (2024+2025)**, the headline hard set (needs avg@k ≥ 16 at N=30/yr).
- **hard-MATH (MATH-500 L4–L5)** and **MATH-500**, cheap breadth points.

## Files
| file | what |
|---|---|
| `modal_app.py` | ⭐ Modal entrypoints for every stage (train / eval / steer / build / analyze) |
| `train_reptarget.py` | ⭐ recon self-halt trainer (`--target-shape recon`, `--steer-alpha`, freeze-above-L18 LoRA) |
| `make_overfit_filter.py` | build compressible-goldilocks train/holdout splits (+ per-problem `B_end`) |
| `run_eval.py` | vLLM eval → `probe_results.jsonl` + `probe_summary.json`; `--adapter-path`, `--filter-json` |
| `analyze_adaptivity_scatter.py` | per-problem adaptivity figure (length-reduction vs `B_end`/full, bootstrap CIs) |
| `steer_scan.py` / `analyze_steer.py` | inference steering knob + `B_end` scan (the causal-knob provenance) |
| `build_value_axis.py` / `value_axis_core.py` / `make_random_axis.py` | build / apply the L18 halt vector (+ random control) |
| `build_steer_distill.py` | steering-distillation baseline data-gen |
| `benchmarks.py` | benchmark loader (AMC/AIME24/25/MATH500/DeepScaleR), robust column auto-detect |
| `saturation_scan.py` / `analyze_saturation_scan.py` | uncapped P(gt) scan → talk-out vs genuine-fail |
| `deer_decode.py` | in-house DEER replication (decoding-time confidence hook baseline) |
| `rewards.py` | reward fns + `SaturationScorer` + chunking/`split_think` (vendored core; unit-tested) |
| baselines | `train_grpo.py` (RL), `train_sft.py` (halt-SFT), `train_dpo.py` + `build_*` |

## Dependency pins (the frozen image)
torch 2.5.1 · transformers 4.48.3 · accelerate 1.2.1 · peft 0.14.0 · trl 0.15.2 ·
vllm 0.6.6 · `math-verify[antlr4_13_2]` 0.8.0 · datasets · numpy · pandas, pinned in
`modal_app.py`'s image so every arm runs the identical stack.
