"""Public, reproducible heavy-compute runner (Modal).

Every training / evaluation job in this project runs on Modal (H200 GPUs). The heavy stack is pinned in
the image below, and the same ``src/selfhalt`` code is uploaded and run remotely, so anyone with a Modal
account can reproduce a run. Artifacts persist to the ``halt-vector-vol`` Modal Volume (mounted at
``/vol``); pass paths on that volume to the entrypoints.

    # build the compressible train/holdout splits + per-problem B_end
    modal run src/selfhalt/modal_app.py::make_overfit

    # the causal knob (Section 4): steer the halt vector and measure length
    modal run src/selfhalt/modal_app.py::build_value_axis --source math_lockon
    modal run src/selfhalt/modal_app.py::steer_scan

    # the headline: internalize the steered activation into the weights (Section 5)
    modal run src/selfhalt/modal_app.py::train_recon --out-tag champ_a25

    # evaluate an adapter zero-shot on a held-out benchmark (Section 6)
    modal run src/selfhalt/modal_app.py::eval --benchmark amc --adapter /vol/champ_a25/adapter

    # the DEER decoding-time baseline (Section 8)
    modal run src/selfhalt/modal_app.py::deer --benchmark amc --threshold 0.95

The model (``deepseek-ai/DeepSeek-R1-Distill-Qwen-7B``) and all datasets are public, so no token is
required; if you hit HuggingFace rate limits, create a Modal Secret named ``huggingface`` carrying
``HF_TOKEN`` and add ``secrets=SECRETS`` to the affected functions.
"""
import pathlib
import subprocess

import modal

app = modal.App("halt-vector")

# The frozen stack the results were produced with (kept identical across every arm).
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")  # math-verify's antlr extra needs a compiler
    .pip_install(
        "torch==2.5.1",
        "transformers==4.48.3",
        "accelerate==1.2.1",
        "peft==0.14.0",
        "trl==0.15.2",
        "vllm==0.6.6",
        "math-verify[antlr4_13_2]==0.8.0",
        "datasets",
        "numpy",
        "pandas",
        "scikit-learn",
    )
    .add_local_dir(str(pathlib.Path(__file__).parent), remote_path="/root/selfhalt")
)

vol = modal.Volume.from_name("halt-vector-vol", create_if_missing=True)
CODE = "/root/selfhalt"       # the uploaded pipeline
VOL = "/vol"                  # the persistent volume mount
GPU = "H200"                  # a 7B model + LoRA / vLLM fits one H200 (141GB)
GPU4 = "H200:4"               # eval / saturation-scan shard across four
TIMEOUT = 12 * 60 * 60
SECRETS = [modal.Secret.from_name("huggingface")]  # optional; see module docstring
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"


def _sh(cmd, env=None):
    """Run one pipeline command inside the container (cwd on the uploaded code so flat imports resolve)."""
    import os

    e = dict(os.environ, MODEL_NAME=os.environ.get("MODEL_NAME", MODEL))
    if env:
        e.update(env)
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=CODE, env=e, check=True)


# --- generic remote runners (single-command stages import the uploaded scripts as CLIs) -------------
@app.function(image=image, gpu=GPU, volumes={VOL: vol}, timeout=TIMEOUT)
def _gpu(argv, env=None):
    _sh(argv, env)
    vol.commit()


@app.function(image=image, cpu=4.0, volumes={VOL: vol}, timeout=2 * 60 * 60)
def _cpu(argv, env=None):
    _sh(argv, env)
    vol.commit()


# --- multi-step remote functions --------------------------------------------------------------------
@app.function(image=image, gpu=GPU4, volumes={VOL: vol}, timeout=TIMEOUT)
def _eval(benchmark, run_tag, n_samples, tp, max_new_tokens, adapter, filter_json, limit,
          run_scan, build_filter):
    out = f"{VOL}/{run_tag}"
    cmd = ["python", "run_eval.py", "--benchmark", benchmark, "--out-dir", out,
           "--max-new-tokens", str(max_new_tokens), "--n-samples", str(n_samples),
           "--tensor-parallel-size", str(tp)]
    if adapter:
        cmd += ["--adapter-path", adapter]
    if filter_json:
        cmd += ["--filter-json", filter_json]
    if limit:
        cmd += ["--limit", str(limit)]
    _sh(cmd)
    if build_filter:
        _sh(["python", "build_difficulty_filter.py", "--in", f"{out}/probe_results.jsonl",
             "--out", build_filter])
    if run_scan:
        # uncapped saturation scan, then the talk-out / genuine-fail gate readout
        _sh(["python", "saturation_scan.py", "--in-dir", out, "--num-shards", "1", "--shard-id", "0"])
        _concat_shards(out)
        _sh(["python", "analyze_saturation_scan.py", f"{out}/sat_scan.jsonl",
             f"{out}/probe_results.jsonl"])
    vol.commit()


@app.function(image=image, gpu=GPU4, volumes={VOL: vol}, timeout=TIMEOUT)
def _scan(in_dir, max_chunks, tau):
    _sh(["python", "saturation_scan.py", "--in-dir", in_dir, "--num-shards", "1", "--shard-id", "0",
         "--max-chunks", str(max_chunks), "--tau", str(tau)])
    _concat_shards(in_dir)
    _sh(["python", "analyze_saturation_scan.py", f"{in_dir}/sat_scan.jsonl",
         f"{in_dir}/probe_results.jsonl"])
    vol.commit()


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, timeout=TIMEOUT)
def _steer_distill(in_dir, axis_dir, out_dir, filter_json, budget_json, source, layer, alphas,
                   gate, n_samples, n_problems, max_new, temperature, max_per_problem):
    tag = "gated" if gate == "bend" else "uniform"
    stem = f"steer_{source}_L{layer}_{tag}"
    cmd = ["python", "steer_scan.py", "--in-dir", in_dir, "--axis-dir", axis_dir, "--source", source,
           "--out-dir", out_dir, "--out-stem", stem, f"--layer={layer}", f"--alphas={alphas}",
           "--filter-json", filter_json, "--n-problems", str(n_problems), "--n-samples", str(n_samples),
           "--max-new", str(max_new), "--temperature", str(temperature),
           "--save-completions", "--user-template", "eval"]
    cmd += (["--gate", "bend", "--budget-json", budget_json] if gate == "bend" else ["--gate", "none"])
    _sh(cmd)
    _sh(["python", "build_steer_distill.py", "--steer-dir", out_dir, "--steer-stem", stem,
         "--out", f"{out_dir}/distill_{tag}.jsonl", "--max-per-problem", str(max_per_problem)])
    vol.commit()


def _concat_shards(out):
    import glob
    shards = sorted(glob.glob(f"{out}/sat_scan.shard*.jsonl"))
    with open(f"{out}/sat_scan.jsonl", "w") as w:
        for s in shards:
            with open(s) as r:
                w.write(r.read())


# ======================================================================================================
# Local entrypoints (`modal run modal_app.py::<name> --flag value`). Defaults reproduce the paper's arms.
# ======================================================================================================

# --- data prep ---------------------------------------------------------------------------------------
@app.local_entrypoint()
def make_overfit(in_dir: str = f"{VOL}/deepscaler_filter_k8",
                 budget_json: str = f"{VOL}/budgets/budget_ref.json",
                 filter_json: str = f"{VOL}/budgets/filter_goldilocks.json",
                 out_dir: str = f"{VOL}/value_axis",
                 n_problems: int = 24, offset: int = 0, n_anchors: int = 0,
                 min_correct: int = 2, max_per_problem: int = 2,
                 margin: int = 512, floor: int = 512, truncate_lm: bool = False):
    """Build the compressible-goldilocks train/holdout splits + per-problem B_end (offset -> disjoint splits)."""
    argv = ["python", "make_overfit_filter.py", "--in-dir", in_dir, "--budget-json", budget_json,
            "--filter-json", filter_json, "--out-dir", out_dir, "--n-problems", str(n_problems),
            "--offset", str(offset), "--n-anchors", str(n_anchors), "--min-correct", str(min_correct),
            "--max-per-problem", str(max_per_problem), "--margin", str(margin), "--floor", str(floor)]
    if truncate_lm:
        argv.append("--truncate-lm")
    _cpu.remote(argv)


@app.local_entrypoint()
def build_value_axis(source: str = "game", in_path: str = f"{VOL}/value_axis/icrl_conversations.jsonl",
                     out: str = f"{VOL}/value_axis", scan: str = "", budget_ref: str = "",
                     contrast_window: int = 0, kind: str = "all", limit: int = 0):
    """Build a difference-of-means direction (game = value-axis control; math_lockon = the halt vector)."""
    argv = ["python", "build_value_axis.py", "--source", source, "--in", in_path, "--out", out,
            "--contrast-window", str(contrast_window), "--kind", kind]
    if scan:
        argv += ["--scan", scan]
    if budget_ref:
        argv += ["--budget-ref", budget_ref]
    if limit:
        argv += ["--limit", str(limit)]
    _gpu.remote(argv)


@app.local_entrypoint()
def random_axis(out: str = f"{VOL}/value_axis/axis_random.npy",
                ref_axis: str = f"{VOL}/value_axis/axis_math_lockon.npy", seed: int = 17):
    """Magnitude-matched random-direction control for the direction-specificity ablation (Section 6.2)."""
    _cpu.remote(["python", "make_random_axis.py", "--out", out, "--ref-axis", ref_axis, "--seed", str(seed)])


# --- the causal knob (Section 4) ---------------------------------------------------------------------
@app.local_entrypoint()
def steer_scan(in_dir: str = f"{VOL}/deepscaler_filter_k8", axis_dir: str = f"{VOL}/value_axis",
               filter_json: str = f"{VOL}/budgets/filter_goldilocks.json",
               source: str = "math_lockon", alphas: str = "-100,-50,-25,0,25,50,100",
               layer: int = -1, n_problems: int = 128, max_new: int = 12288, temperature: float = 0.0,
               num_shards: int = 1, shard_id: int = 0):
    """Steer the halt vector across an alpha sweep and record think-length (the causal stop knob)."""
    stem = f"steer_{source}_L{layer}"
    _gpu.remote(["python", "steer_scan.py", "--in-dir", in_dir, "--axis-dir", axis_dir,
                 "--source", source, "--out-dir", axis_dir, "--out-stem", stem, f"--layer={layer}",
                 "--filter-json", filter_json, f"--alphas={alphas}", "--n-problems", str(n_problems),
                 "--max-new", str(max_new), "--temperature", str(temperature),
                 "--num-shards", str(num_shards), "--shard-id", str(shard_id)])


@app.local_entrypoint()
def steer_distill(in_dir: str = f"{VOL}/deepscaler_filter_k8", axis_dir: str = f"{VOL}/value_axis",
                  out_dir: str = f"{VOL}/value_axis",
                  filter_json: str = f"{VOL}/value_axis/overfit24.filter.json",
                  budget_json: str = f"{VOL}/budgets/budget_ref.json",
                  source: str = "math_lockon", layer: int = 18, alphas: str = "10", gate: str = "none",
                  n_samples: int = 6, n_problems: int = 64, max_new: int = 16384,
                  temperature: float = 0.6, max_per_problem: int = 4):
    """Steering-distillation baseline: generate steered short-but-correct traces, then imitate them."""
    _steer_distill.remote(in_dir, axis_dir, out_dir, filter_json, budget_json, source, layer, alphas,
                          gate, n_samples, n_problems, max_new, temperature, max_per_problem)


# --- internalizing the knob (Section 5) + baselines --------------------------------------------------
@app.local_entrypoint()
def train_recon(data: str = f"{VOL}/value_axis/overfit24_reptarget.jsonl",
                axis_path: str = f"{VOL}/value_axis/axis_math_lockon.npy", out_tag: str = "champ_a25",
                layer: int = 18, target_m: float = 0.15, lambda_aux: float = 1.0, proj_mode: str = "cosine",
                target_shape: str = "recon", steer_alpha: int = 25, recon_sched: str = "hold",
                release_frac: float = 1.0, lora_mlp: bool = False, post_bend_lm_weight: float = 1.0,
                seed: int = 17, epochs: int = 12, lr: str = "1e-4", max_seq_len: int = 10240,
                bsz: int = 1, grad_accum: int = 8, smoke: bool = False):
    """Reconstruct the whole steered L18 activation into the weights (the headline recon self-halt).

    Defaults are the headline recipe (recon / hold / alpha 25 / attention-only LoRA on layers 0-18).
    Set post_bend_lm_weight < 1 for the soft-truncation ablation (Appendix C).
    """
    argv = ["python", "train_reptarget.py", "--data", data, "--out-dir", f"{VOL}/{out_tag}",
            "--axis-path", axis_path, "--layer", str(layer), "--target-m", str(target_m),
            "--lambda-aux", str(lambda_aux), "--proj-mode", proj_mode, "--target-shape", target_shape,
            "--steer-alpha", str(steer_alpha), "--recon-sched", recon_sched,
            "--release-frac", str(release_frac), "--post-bend-lm-weight", str(post_bend_lm_weight),
            "--seed", str(seed), "--epochs", str(epochs), "--lr", lr, "--max-seq-len", str(max_seq_len),
            "--bsz", str(bsz), "--grad-accum", str(grad_accum)]
    if lora_mlp:
        argv.append("--lora-mlp")
    if smoke:
        argv.append("--smoke")
    _gpu.remote(argv)


@app.local_entrypoint()
def train_grpo(reward: str = "sat_live_clip", out_tag: str = "sat_live_x1", train_bench: str = "deepscaler",
               steps: int = 300, n_train: int = 1000, max_completion: int = 8192, num_gen: int = 8,
               vllm_mem: float = 0.18, seed: int = 17, alpha: float = 0.7, beta: float = 0.5,
               len_alpha: float = 0.0002, len_target: int = 1024, filter_json: str = "",
               budget_json: str = "", anneal_ramp: int = 200, bend_floor: int = 0, dense_coef: float = 0.0,
               smoke: bool = False):
    """Outcome-RL baseline (Appendix A): GRPO with a length / saturation-budget reward."""
    argv = ["python", "train_grpo.py", "--reward", reward, "--out-dir", f"{VOL}/{out_tag}",
            "--train-benchmark", train_bench, "--steps", str(steps), "--n-train", str(n_train),
            "--max-completion-len", str(max_completion), "--num-generations", str(num_gen),
            "--vllm-gpu-mem", str(vllm_mem), "--seed", str(seed), "--alpha", str(alpha),
            "--beta", str(beta), "--len-alpha", str(len_alpha), "--len-target", str(len_target),
            "--dense-coef", str(dense_coef)]
    if filter_json:
        argv += ["--filter-json", filter_json]
    if budget_json:
        argv += ["--budget-json", budget_json, "--anneal-ramp", str(anneal_ramp),
                 "--b-end-floor", str(bend_floor)]
    if smoke:
        argv.append("--smoke")
    _gpu.remote(argv)


@app.local_entrypoint()
def train_sft(data: str = f"{VOL}/sft_corrections/deepscaler_corrections.jsonl", out_tag: str = "sft_corr_s17",
              seed: int = 17, epochs: int = 2, lr: str = "1e-4", max_seq_len: int = 8192, bsz: int = 1,
              grad_accum: int = 8, boundary_weight: float = 1.0, boundary_tokens: int = 128,
              smoke: bool = False):
    """Imitation / boundary-weighted SFT baseline (Appendix A). boundary_weight > 1 up-weights the stop tokens."""
    argv = ["python", "train_sft.py", "--data", data, "--out-dir", f"{VOL}/{out_tag}",
            "--seed", str(seed), "--epochs", str(epochs), "--lr", lr, "--max-seq-len", str(max_seq_len),
            "--bsz", str(bsz), "--grad-accum", str(grad_accum), "--boundary-weight", str(boundary_weight),
            "--boundary-tokens", str(boundary_tokens)]
    if smoke:
        argv.append("--smoke")
    _gpu.remote(argv)


@app.local_entrypoint()
def train_dpo(pairs: str = f"{VOL}/dpo_pairs/deepscaler_talkout.jsonl", out_tag: str = "simpo_s17",
              seed: int = 17, epochs: int = 1, lr: str = "1e-5", algo: str = "simpo", dpo_beta: float = 0.1,
              rpo_alpha: float = 0.0, beta: float = 2.0, simpo_gamma: float = 1.0, cpo_alpha: float = 0.05,
              max_length: int = 9216, max_prompt_length: int = 1024, bsz: int = 1, grad_accum: int = 8,
              talkout_only: bool = False, smoke: bool = False):
    """Preference baseline (Appendix A): SimPO (length-normalized) or vanilla DPO (sum-logp) on halt pairs."""
    argv = ["python", "train_dpo.py", "--pairs", pairs, "--out-dir", f"{VOL}/{out_tag}",
            "--seed", str(seed), "--epochs", str(epochs), "--lr", lr, "--algo", algo,
            "--dpo-beta", str(dpo_beta), "--rpo-alpha", str(rpo_alpha), "--beta", str(beta),
            "--simpo-gamma", str(simpo_gamma), "--cpo-alpha", str(cpo_alpha), "--max-length", str(max_length),
            "--max-prompt-length", str(max_prompt_length), "--bsz", str(bsz), "--grad-accum", str(grad_accum)]
    if talkout_only:
        argv.append("--talkout-only")
    if smoke:
        argv.append("--smoke")
    _gpu.remote(argv)


# --- evaluation + comparison (Sections 6, 8) ---------------------------------------------------------
@app.local_entrypoint()
def eval(benchmark: str = "amc", run_tag: str = "amc_base", n_samples: int = 8, tp: int = 4,
         max_new_tokens: int = 16384, adapter: str = "", filter_json: str = "", limit: int = 0,
         run_scan: bool = False, build_filter: str = ""):
    """vLLM eval at a 16k cap (math_verify). --adapter for a trained arm, --filter-json for in-distribution."""
    _eval.remote(benchmark, run_tag, n_samples, tp, max_new_tokens, adapter, filter_json, limit,
                 run_scan, build_filter)


@app.local_entrypoint()
def scan(in_dir: str = f"{VOL}/deepscaler_filter_k8", max_chunks: int = 24, tau: float = 0.9):
    """Standalone saturation scan + talk-out gate readout over cached rollouts (Appendix A)."""
    _scan.remote(in_dir, max_chunks, tau)


@app.local_entrypoint()
def deer(benchmark: str = "amc", run_tag: str = "deer_base_l95_amc", threshold: float = 0.95,
         max_think_tokens: int = 16384, n_samples: int = 1, adapter: str = "", filter_json: str = "",
         limit: int = 0, chunk_tokens: int = 256, trial_max_tokens: int = 32):
    """In-house DEER replication (Section 8): decoding-time confidence hook, same grader, greedy n=1."""
    argv = ["python", "deer_decode.py", "--benchmark", benchmark, "--out-dir", f"{VOL}/{run_tag}",
            "--run-tag", run_tag, "--threshold", str(threshold), "--max-think-tokens", str(max_think_tokens),
            "--n-samples", str(n_samples), "--chunk-tokens", str(chunk_tokens),
            "--trial-max-tokens", str(trial_max_tokens)]
    if adapter:
        argv += ["--adapter", adapter]
    if filter_json:
        argv += ["--filter-json", filter_json]
    if limit:
        argv += ["--limit", str(limit)]
    _gpu.remote(argv)


# --- preference / SFT dataset builders (CPU, Appendix A) ---------------------------------------------
@app.local_entrypoint()
def build_dpo_pairs(in_dir: str = f"{VOL}/deepscaler_filter_k8",
                    out: str = f"{VOL}/dpo_pairs/deepscaler_talkout.jsonl",
                    ramble_margin: int = 512, max_pairs_per_problem: int = 2):
    """Mine talk-out / compression preference pairs from cached rollouts + the saturation scan."""
    _cpu.remote(["python", "build_dpo_pairs.py", "--in-dir", in_dir, "--out", out,
                 "--ramble-margin", str(ramble_margin), "--max-pairs-per-problem", str(max_pairs_per_problem)])


@app.local_entrypoint()
def build_correction_sft(in_dir: str = f"{VOL}/deepscaler_filter_k8",
                         out: str = f"{VOL}/sft_corrections/deepscaler_corrections.jsonl",
                         ramble_margin: int = 512, max_per_problem: int = 2, hard_cap: int = 2000):
    """Build the surgical correction-SFT dataset (talk-out -> commit gold; hard -> keep full anchor)."""
    _cpu.remote(["python", "build_correction_sft.py", "--in-dir", in_dir, "--out", out,
                 "--ramble-margin", str(ramble_margin), "--max-per-problem", str(max_per_problem),
                 "--hard-cap", str(hard_cap)])


@app.local_entrypoint()
def build_halt_sft(in_dir: str = f"{VOL}/deepscaler_filter_k8",
                   budget_json: str = f"{VOL}/budgets/budget_ref.json",
                   filter_json: str = f"{VOL}/budgets/filter_goldilocks.json",
                   out: str = f"{VOL}/halt_sft/deepscaler_halt.jsonl",
                   margin: int = 512, floor: int = 512, min_gain: int = 512,
                   max_per_problem: int = 2, anchor_cap: int = 400):
    """Build the halt-SFT dataset: correct rollouts truncated at B_end (+ full-length anchors)."""
    _cpu.remote(["python", "build_halt_sft.py", "--in-dir", in_dir, "--budget-json", budget_json,
                 "--filter-json", filter_json, "--out", out, "--margin", str(margin), "--floor", str(floor),
                 "--min-gain", str(min_gain), "--max-per-problem", str(max_per_problem),
                 "--anchor-cap", str(anchor_cap)])


@app.local_entrypoint()
def build_halt_dpo_pairs(in_dir: str = f"{VOL}/deepscaler_filter_k8",
                         budget_json: str = f"{VOL}/budgets/budget_ref.json",
                         filter_json: str = f"{VOL}/budgets/filter_goldilocks.json",
                         out: str = f"{VOL}/halt_dpo/deepscaler_halt_pairs.jsonl",
                         margin: int = 512, floor: int = 512, min_gain: int = 512, max_per_problem: int = 2):
    """Build halt DPO pairs: chosen = thinking cut at B_end, rejected = full thinking, same gold answer."""
    _cpu.remote(["python", "build_halt_dpo_pairs.py", "--in-dir", in_dir, "--budget-json", budget_json,
                 "--filter-json", filter_json, "--out", out, "--margin", str(margin), "--floor", str(floor),
                 "--min-gain", str(min_gain), "--max-per-problem", str(max_per_problem)])


@app.local_entrypoint()
def build_trunc_pairs(in_dir: str = f"{VOL}/deepscaler_filter_k8",
                      out: str = f"{VOL}/dpo_pairs/trunc_sat.jsonl", mode: str = "sat",
                      flat_chunks: int = 0, ramble_margin: int = 512, max_pairs_per_problem: int = 2):
    """A/B probe: saturation-cut vs flat-length-cut preference pairs (run --mode sat, then --mode flat)."""
    argv = ["python", "build_dpo_trunc_pairs.py", "--in-dir", in_dir, "--out", out, "--mode", mode,
            "--ramble-margin", str(ramble_margin), "--max-pairs-per-problem", str(max_pairs_per_problem)]
    if flat_chunks:
        argv += ["--flat-chunks", str(flat_chunks)]
    _cpu.remote(argv)


@app.local_entrypoint()
def build_difficulty_filter(in_json: str = f"{VOL}/amc_base/probe_results.jsonl",
                            out: str = f"{VOL}/filters/deepscaler_k8.json", pmin: float = 0.0, pmax: float = 1.0):
    """Keep problems with pmin < pass_rate < pmax so every GRPO group has a live advantage signal."""
    _cpu.remote(["python", "build_difficulty_filter.py", "--in", in_json, "--out", out,
                 "--pmin", str(pmin), "--pmax", str(pmax)])


# --- analysis (CPU) ----------------------------------------------------------------------------------
@app.local_entrypoint()
def analyze_steer(steer_dir: str = f"{VOL}/value_axis", sources: str = "math_lockon,game",
                  out_json: str = f"{VOL}/value_axis/steer_summary.json"):
    """Aggregate the steer scan: rho(alpha, think-tokens) per direction (the causal-knob readout)."""
    _cpu.remote(["python", "analyze_steer.py", "--dir", steer_dir, "--sources", sources,
                 "--out-json", out_json])


@app.local_entrypoint()
def adaptivity(base_dir: str = f"{VOL}", arms: str = "", filter_json: str = "",
               out_dir: str = f"{VOL}/adaptivity"):
    """Per-problem adaptivity figure: realized cut vs each problem's slack (1 - B_end/full), bootstrap CIs."""
    env = {"BASE_DIR": base_dir, "ARMS": arms, "FILTER_JSON": filter_json, "OUT_DIR": out_dir}
    _cpu.remote(["python", "analyze_adaptivity_scatter.py"], env)
