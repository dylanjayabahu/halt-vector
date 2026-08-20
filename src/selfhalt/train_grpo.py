#!/usr/bin/env python
"""GRPO trainer - sat_live_clip vs tuned len.

A plain-CLI GRPO trainer (wrapped for Modal by modal_app.py), trimmed to two rewards:

  sat_live_clip : R = c · max(alpha, min(1, S_live / L))   (THE METHOD)
                  S_live = first chunk where P(gt) >= tau, measured LIVE on each
                  rollout under the CURRENT policy (no offline budget). Gated by
                  math_verify (wrapped gold). Curriculum anneals S_live 4x->1x
                  over the ramp; GRPO sampled at low temp 0.7.
  len           : R = c - alpha · max(0, L - L_target)     (THE BASELINE)
                  tuned flat length penalty, also math_verify-gated.

Key properties:
  * NO offline budget file - sat_live_clip scores saturation online.
  * math_verify correctness gate (symbolic AIME/MATH answers).
  * hard training mix (default DeepScaleR).
  * 8k completion budget (default).
  * chat-templated prompts (match run_eval).

SINGLE GPU (co-located): policy+optimizer AND vLLM rollouts share cuda:0. The
scorer does its P(gt) forwards on the policy model (cuda:0), early-exit. Co-locating
policy and vLLM on one GPU keeps both busy - a 2-GPU split leaves one idle at all
times (policy idle during vLLM decode, vLLM idle during training) - and halves the
footprint.
vLLM gets a small KV slice (`--vllm-gpu-mem`, ~0.18) so the training forward keeps
the rest; vllm_device="auto" resolves to cuda:0 when only one GPU is visible.

Usage (pod):
  # SMOKE FIRST (≈10 steps, tiny - proves the whole path end-to-end):
  python train_grpo.py --reward sat_live_clip --out-dir /vol/smoke --smoke
  # Real run:
  python train_grpo.py --reward sat_live_clip --out-dir /vol/sat_live_x1 \
      --steps 300 --n-train 1000 --max-completion-len 8192 --seed 17
  # Baseline (separate job, in parallel):
  python train_grpo.py --reward len --out-dir /vol/len_x1 \
      --steps 300 --n-train 1000 --max-completion-len 8192 --len-alpha 0.0002 --len-target 1024
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))          # self-contained package dir
import rewards as R
from benchmarks import load_benchmark

import os; MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
# GRPO group size. G=4 was historically forced by the [G, ~8k, 152k] logits OOM
# on cuda:0. The chunked-lm_head patch installed in main() (gated
# by LMHEAD_PATCH) removes that wall - the full logits are never materialized - so
# G=8 (or 16) now fits at full 8k completions. Default stays 4; override via
# --num-generations / NUM_GEN env. Larger G = lower-variance advantage but ~linear
# step-time cost (G rollouts/step). See the patch comment below.
NUM_GENERATIONS = 4
LEARNING_RATE = 1e-5
TAU = 0.9
LOWTEMP = 0.7
# curriculum: anneal S_live 4x -> 1x over CURR_RAMP steps, then hold at 1x.
CURR_START, CURR_END, CURR_RAMP = 4.0, 1.0, 100
SCORER_MAX_CHUNKS = 24   # bound live-scorer forwards/rollout (training cost)


# ---------------------------------------------------------------------------
# Live training-regime diagnostics (env REGIME_LOG=1).
# ---------------------------------------------------------------------------
# Per step, judge whether the GRPO groups carry a usable COMPRESSION gradient or are
# degenerate, using the SAME advantage math as the trainer. This is the "what regime are
# we in" instrument: it lets us WATCH training health (is the budget too aggressive ->
# floored/dead? is there a shorter-correct-gets-more-reward gradient?) instead of guessing
# from offline numbers.
def regime_diagnostics(rewards, completions, gts, g, tokenizer, alpha,
                       dead_std=0.05, eps=1e-4):
    """Return a flat dict of per-step GRPO health metrics, or None if the batch isn't G-aligned.

    Groups the step's completions into consecutive blocks of g (== num_generations, TRL's
    grouping). Recomputes correctness (math_verify) and lengths so it is self-contained.

      acc                         fraction correct (math_verify)
      mean_think_len/total_len    mean reasoning / full-completion token lengths
      mean_reward, reward_std_mean
      frac_dead                   groups with reward std < dead_std (no gradient at all)
      frac_useful                 groups with >=2 correct of DIFFERENT length AND not dead
      frac_floored_correct        CORRECT completions whose reward sits at/below the floor (<= alpha)
                                  -> the "budget too aggressive, gradient flattened" signal
      corr_adv_thinklen_correct   corr(within-group advantage, think-len) over CORRECT completions;
                                  want strongly NEGATIVE = shorter-correct earns higher advantage
    """
    import math
    import statistics as _st
    n = len(rewards)
    if n < g or n % g != 0:
        return None

    def gstd(v):
        return _st.stdev(v) if len(v) >= 2 else 0.0

    corrects = [1 if R.is_correct_mathverify(c, gts[i]) else 0 for i, c in enumerate(completions)]
    think_len = [R.n_tokens(R.split_think(c)[0], tokenizer) for c in completions]
    total_len = [R.n_tokens(c, tokenizer) for c in completions]

    n_groups = n // g
    dead = useful = floored = n_corr = 0
    AA, LL, std_sum = [], [], 0.0
    for gi in range(n_groups):
        sl = slice(gi * g, (gi + 1) * g)
        Rg, cg, Lg = rewards[sl], corrects[sl], think_len[sl]
        m = sum(Rg) / g; s = gstd(Rg); std_sum += s
        if s < dead_std:
            dead += 1
        cl = [Lg[j] for j in range(g) if cg[j] == 1]
        if len(cl) >= 2 and gstd(cl) > 0 and s >= dead_std:
            useful += 1
        for j in range(g):
            if cg[j] == 1:
                n_corr += 1
                AA.append((Rg[j] - m) / (s + eps)); LL.append(Lg[j])
                if Rg[j] <= alpha + 1e-3:
                    floored += 1

    def pearson(xs, ys):
        k = len(xs)
        if k < 2:
            return None
        mx, my = sum(xs) / k, sum(ys) / k
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys)
        return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None

    return {
        "n_groups": n_groups, "n_samples": n,
        "acc": sum(corrects) / n,
        "mean_think_len": sum(think_len) / n, "mean_total_len": sum(total_len) / n,
        "mean_reward": sum(rewards) / n, "reward_std_mean": std_sum / n_groups,
        "frac_dead": dead / n_groups, "frac_useful": useful / n_groups,
        "frac_floored_correct": (floored / n_corr) if n_corr else None,
        "corr_adv_thinklen_correct": pearson(AA, LL),
    }
PROMPT_TMPL = ("Solve this math problem step by step. "
               "You MUST put your final answer in \\boxed{{}}. Problem: {problem_text}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reward", required=True,
                    choices=("sat_live_clip", "sat_commit", "len", "budget_anneal"))
    # budget_anneal: per-problem budget B(step) annealed B_start -> B_end (forced-answer
    # saturation point) over --anneal-ramp steps; reward = c*max(alpha, min(1, B/L)). No live scorer.
    ap.add_argument("--budget-json", default=None,
                    help="budget_ref.json {source_idx: {B_start, B_end}} (required for --reward budget_anneal)")
    ap.add_argument("--anneal-ramp", type=int, default=200,
                    help="steps to interpolate B_start -> B_end, then hold (budget_anneal)")
    ap.add_argument("--b-end-floor", type=int, default=0,
                    help="budget_anneal: floor the anneal endpoint at this many think-tokens "
                         "(B_end = max(B_end, floor), still <= B_start). Guards the p10≈3%% tail of "
                         "knows-immediately problems from annealing toward degenerate near-empty "
                         "reasoning. 0 = no floor (the raw forced-answer point). Ablation knob.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-benchmark", default="deepscaler",
                    help="training pool (benchmarks); default DeepScaleR")
    ap.add_argument("--hf-id", default=None, help="override training dataset id")
    ap.add_argument("--n-train", type=int, default=1000, help="problems sampled from the pool")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--alpha", type=float, default=0.7, help="sat_live_clip / sat_commit floor")
    ap.add_argument("--beta", type=float, default=0.5,
                    help="sat_commit commit-term weight (R = c + beta·commit); unused by other rewards")
    ap.add_argument("--len-alpha", type=float, default=0.0002, help="len penalty per over-budget token")
    ap.add_argument("--len-target", type=int, default=1024, help="len budget (tokens)")
    ap.add_argument("--max-completion-len", type=int, default=8192)
    ap.add_argument("--max-prompt-len", type=int, default=1024)
    ap.add_argument("--num-generations", type=int, default=NUM_GENERATIONS)
    ap.add_argument("--filter-json", default=None,
                    help="JSON {'kept_source_indices': [...]} of source_idx to keep from the "
                         "training pool BEFORE sampling n_train (difficulty filter, 0<pass<1)")
    ap.add_argument("--dense-coef", type=float, default=0.0,
                    help="weight on a small format-shaping bonus (closed </think> + boxed) added "
                         "to the gated reward; 0 = off (default). Ablation knob; never rewards "
                         "short-and-wrong since it is format-only.")
    # SINGLE-GPU co-location: vLLM shares cuda:0 with the policy, so it must take
    # only a SMALL slice and leave the rest for the training forward (~75-80 GiB
    # peak at G=4/8k). vLLM footprint ≈ vllm_gpu_mem*140 (KV) + ~15 GiB weights
    # (its profiler misreports weights as 0). At 0.18: ~25 GiB KV + 15 =
    # ~40 GiB vLLM, leaving ~100 GiB for training. KV need for G=4 x ~9k tok is
    # only ~5 GiB, so 0.18 is ample headroom. SMOKE before trusting.
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.18)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny end-to-end check: 10 steps, 16 problems, 2k completion")
    args = ap.parse_args()

    if args.smoke:
        args.steps, args.n_train, args.max_completion_len = 10, 16, 2048

    # Reduce allocator fragmentation on the long-completion logits tensor (cuda:0).
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    # --- chunked-lm_head per-token-logps patch (unlocks G=8/16 at 8k completions) ---
    # Stock TRL 0.15.2 _get_per_token_logps materializes the full [G, L, V] bf16
    # logits (~18.6 GiB @ G=8, x2 for ref+policy) in one forward -> cuda:0 OOM/frag.
    # selective_log_softmax is ALREADY used by stock, so the real
    # lever is to never hold the full logits: chunk the lm_head over the token dim,
    # reduce each [G, C, V] chunk to [G, C] immediately, discard. Behavior-identical
    # (same gather-logsumexp, NO temperature) and covers BOTH the policy
    # (compute_loss) and ref (_prepare_inputs, LoRA disable_adapter) call sites since
    # both go through self._get_per_token_logps. Set LMHEAD_PATCH=0 to revert.
    if os.environ.get("LMHEAD_PATCH", "1") == "1":
        import torch.nn.functional as _F
        from torch.utils.checkpoint import checkpoint as _checkpoint
        _LMHEAD_CHUNK = int(os.environ.get("LMHEAD_CHUNK", "512"))

        def _sel_log_softmax(logits, index):
            # Mirrors trl.trainer.utils.selective_log_softmax exactly.
            if logits.dtype in (torch.float32, torch.float64):
                selected = torch.gather(logits, -1, index.unsqueeze(-1)).squeeze(-1)
                lse = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
                return selected - lse
            rows = []
            for rl, lab in zip(logits, index):   # bf16: per-row log_softmax (stable, low-peak)
                rp = _F.log_softmax(rl, dim=-1)
                rows.append(rp.gather(-1, lab.unsqueeze(-1)).squeeze(-1))
            return torch.stack(rows)

        def _patched_get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
            # num_logits_to_keep=1: the HF CausalLM forward otherwise materializes the FULL
            # [B, seq, V] logits (~20 GiB bf16 @ G=8/8k) which accelerate then upcasts to fp32
            # (~40 GiB) -> cuda:0 OOM when a whole group hits the 8192 cap. We compute logps
            # from hidden_states ourselves and NEVER read outputs.logits, so capping it to
            # the last token is behavior-neutral.
            outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=True, use_cache=False, num_logits_to_keep=1)
            # reproduce stock slicing: logits[:, :-1, :] then [:, -logits_to_keep:]
            hidden = outputs.hidden_states[-1][:, :-1, :][:, -logits_to_keep:, :]
            target = input_ids[:, -logits_to_keep:]
            lm_head = model.get_output_embeddings()   # peft-aware; lm_head is not a LoRA module
            B, T, _ = hidden.shape
            out = hidden.new_empty((B, T), dtype=torch.float32)

            _w_dtype = lm_head.weight.dtype   # final RMSNorm returns fp32 hidden; lm_head is bf16
            def _chunk_fn(h, idx):
                return _sel_log_softmax(lm_head(h.to(_w_dtype)), idx)

            for s in range(0, T, _LMHEAD_CHUNK):
                e = min(s + _LMHEAD_CHUNK, T)
                if torch.is_grad_enabled():   # policy path: recompute chunk in backward
                    lp = _checkpoint(_chunk_fn, hidden[:, s:e, :], target[:, s:e], use_reentrant=False)
                else:                         # ref path (inference_mode): cheap, no graph
                    lp = _chunk_fn(hidden[:, s:e, :], target[:, s:e])
                out[:, s:e] = lp
            return out.to(hidden.dtype)        # match stock return dtype (bf16)

        GRPOTrainer._get_per_token_logps = _patched_get_per_token_logps
        print(f"[lmhead-patch] installed; LMHEAD_CHUNK={_LMHEAD_CHUNK}")
    # --- end patch ---

    # --- Dr.GRPO no-std advantage patch (SCALE_REWARDS=0) ---------------------
    # Stock TRL 0.15.2 standardizes advantages within each prompt-group by dividing
    # by the group std (grpo_trainer.py:643):
    #     advantages = (rewards - mean_group) / (std_group + 1e-4)
    # That division CANCELS any per-problem reward SCALE: e.g. sat_live_clip's
    # c·max(alpha, S/L) term is a per-group ratio, so dividing by std_group removes
    # the budget information and the gradient direction collapses onto the same one a
    # flat `len` penalty produces. SCALE_REWARDS=0
    # drops the std division (Dr.GRPO / RLOO-style): advantages = (rewards - mean_group),
    # so per-group reward scale survives into the gradient.
    #
    # Implementation: TRL computes std_group only ONCE (the single .std(dim=1) in
    # _prepare_inputs) and reuses it for the logged `reward_std` metric (line 662).
    # torch.Tensor.std is a C-builtin (not monkey-patchable), so instead reward_func
    # stashes each group's std, and we multiply it back out of the advantages TRL
    # already produced: (r-mean)/(std+1e-4) * (std+1e-4) = (r-mean), EXACTLY. This
    # leaves std_group (hence the reward_std leading-indicator diagnostic) untouched.
    _NOSTD = os.environ.get("SCALE_REWARDS", "1") == "0"
    _grp_std: dict = {}   # reward_func -> per-sample group std (repeat-interleaved)
    if _NOSTD:
        import trl as _trl
        assert _trl.__version__ == "0.15.2", \
            f"no-std patch is pinned to the trl 0.15.2 advantage math, got {_trl.__version__}"
        _orig_prepare = GRPOTrainer._prepare_inputs

        def _prepare_no_std(self, inputs):
            out = _orig_prepare(self, inputs)
            std_ri = _grp_std.pop("v", None)
            assert std_ri is not None, "no-std patch: reward_func did not stash a group std this step"
            adv = out["advantages"]
            assert adv.shape[0] == std_ri.shape[0], (
                f"no-std patch: advantages ({adv.shape[0]}) != stashed std ({std_ri.shape[0]}); "
                "multi-process advantage slicing is unsupported - run single-GPU or set SCALE_REWARDS=1")
            out["advantages"] = adv * torch.as_tensor(std_ri + 1e-4, device=adv.device, dtype=adv.dtype)
            return out

        GRPOTrainer._prepare_inputs = _prepare_no_std
        print("[no-std-patch] SCALE_REWARDS=0: advantages = (reward - group_mean), no /std "
              "(Dr.GRPO/RLOO-style); reward_std logging preserved")
    # --- end patch ---

    # --- DAPO-style dynamic sampling (DYNAMIC_SAMPLING=1) ----------------------
    # At a REACHABLE budget B, an easy prompt whose G completions are ALL correct
    # AND all under budget yields R=1.0 exactly for every completion -> group std 0
    # -> advantages all 0 -> the gradient step is WASTED. With one prompt/step
    # (per_device=G), many of the N steps can land on such degenerate groups, so the
    # policy rarely sees the over-budget examples it must learn to shorten -- a
    # concrete reason reachable-B GRPO didn't compress. DAPO's dynamic
    # sampling skips zero-variance groups: if the generated group has ~0 reward spread
    # (=> max|advantage| < eps, which under both stock /std and the no-std patch means
    # rewards were identical), draw a FRESH prompt and regenerate, up to
    # DYN_MAX_RESAMPLE tries, so every gradient step carries a live signal and compute
    # concentrates on compressible (over-budget / mixed) prompts. Composes on top of
    # whatever _prepare_inputs is currently installed (stock or no-std).
    if os.environ.get("DYNAMIC_SAMPLING", "0") == "1":
        _DYN_MAX = int(os.environ.get("DYN_MAX_RESAMPLE", "8"))
        _DYN_EPS = float(os.environ.get("DYN_EPS", "1e-6"))
        _dyn = {"steps": 0, "resamples": 0, "gaveup": 0}
        _prep_pre_dyn = GRPOTrainer._prepare_inputs

        def _prepare_dynamic(self, inputs):
            out = _prep_pre_dyn(self, inputs)
            tries = 0
            while out["advantages"].abs().max().item() < _DYN_EPS and tries < _DYN_MAX:
                tries += 1
                try:
                    ds = self.train_dataset
                    j = int(torch.randint(len(ds), (1,)).item())
                    row = {k: ds[j][k] for k in ds.column_names}
                    if isinstance(inputs, list):
                        new_inputs = [dict(row) for _ in range(len(inputs))]
                    elif isinstance(inputs, dict):
                        n = len(next(iter(inputs.values())))
                        new_inputs = {k: [row.get(k)] * n for k in inputs}
                    else:
                        break          # unknown batch structure -> keep degenerate group
                    out = _prep_pre_dyn(self, new_inputs)
                except Exception as e:   # never let resampling crash training
                    print(f"[dyn-sample] resample error ({e!r}); keeping current group")
                    break
            _dyn["steps"] += 1
            _dyn["resamples"] += tries
            if tries >= _DYN_MAX and out["advantages"].abs().max().item() < _DYN_EPS:
                _dyn["gaveup"] += 1
            if _dyn["steps"] % 10 == 0:
                print(f"[dyn-sample] steps={_dyn['steps']} total_resamples={_dyn['resamples']} "
                      f"gaveup={_dyn['gaveup']}")
            return out

        GRPOTrainer._prepare_inputs = _prepare_dynamic
        print(f"[dyn-sample] DAPO dynamic sampling ON: skip zero-variance groups, "
              f"max_resample={_DYN_MAX}, eps={_DYN_EPS}")
    # --- end dynamic sampling patch ---

    out_dir = Path(args.out_dir)
    (out_dir / "trainer").mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    print(f"=== train reward={args.reward} steps={args.steps} n_train={args.n_train} "
          f"max_completion={args.max_completion_len} seed={args.seed} -> {out_dir} ===")

    # ---- data ----
    pool, meta = load_benchmark(args.train_benchmark, hf_id=args.hf_id, split="train")
    print(f"train pool: {meta}  ({len(pool)} problems)")
    if args.filter_json:
        with open(args.filter_json) as _f:
            _kept = set(json.load(_f)["kept_source_indices"])
        _before = len(pool)
        pool = [p for p in pool if p["source_idx"] in _kept]
        print(f"[filter] {args.filter_json}: kept {len(pool)}/{_before} problems "
              f"({len(_kept)} ids in filter)")
        if not pool:
            raise SystemExit("filter-json kept 0 problems; check source_idx / benchmark alignment")
    rng = np.random.default_rng(args.seed)
    take = min(args.n_train, len(pool))
    idx = rng.choice(len(pool), size=take, replace=False)
    rows = [{
        "prompt": tok_prompt(pool[int(i)]["problem_text"]),
        "problem_text": pool[int(i)]["problem_text"],
        "gt_answer": str(pool[int(i)]["gt_answer"]),
        "source_idx": int(pool[int(i)]["source_idx"]),   # budget_anneal looks budgets up by this
    } for i in idx]
    ds = Dataset.from_list(rows)
    print(f"dataset: {len(ds)} examples, columns={ds.column_names}")

    # ---- model + LoRA (policy on cuda:0; vLLM will own cuda:1) ----
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa")
    model = get_peft_model(base, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    print(f"  model+LoRA ready in {time.time()-t0:.1f}s")

    _needs_scorer = args.reward in ("sat_live_clip", "sat_commit")
    sat_scorer = R.SaturationScorer(model, tokenizer, tau=TAU) if _needs_scorer else None

    # ---- curriculum (sat_live_clip / sat_commit): S_live mult 4x -> 1x over CURR_RAMP ----
    curr = {"step": 0}

    def curr_mult():
        prog = min(1.0, curr["step"] / max(CURR_RAMP, 1))
        return CURR_START - (CURR_START - CURR_END) * prog

    class CurriculumLogger(TrainerCallback):
        # ALWAYS added (see add_callback below): the only thing that advances curr["step"],
        # which budget_anneal needs for the B_start->B_end interpolation. The curriculum
        # print is sat-only; the step bookkeeping is universal.
        def on_step_begin(self, a, state, control, **kw):
            curr["step"] = state.global_step
            if _needs_scorer and state.global_step % 10 == 0:
                print(f"[curriculum] step={state.global_step} S_live_mult={curr_mult():.2f}")

    # per-problem annealed budget (--reward budget_anneal)
    _BUDGET = {}
    if args.reward == "budget_anneal":
        if not args.budget_json:
            raise SystemExit("--reward budget_anneal requires --budget-json")
        _BUDGET = json.loads(Path(args.budget_json).read_text())
        print(f"[budget_anneal] loaded {len(_BUDGET)} per-problem budgets from {args.budget_json}; "
              f"anneal_ramp={args.anneal_ramp} (B_start -> B_end forced-answer saturation point); "
              f"b_end_floor={args.b_end_floor or 'none'}")

    def budget_at(source_idx, step):
        """Per-problem budget at this step: interpolate B_start -> B_end over anneal_ramp, then hold."""
        e = _BUDGET.get(str(source_idx))
        if not e:
            return None   # problem absent (e.g. all-wrong) -> no budget => reward = correctness only
        bs = e["B_start"]; be = e.get("B_end", bs)
        if args.b_end_floor:                       # guard the knows-immediately tail (B_end -> ~30 tok)
            be = min(max(be, args.b_end_floor), bs)
        frac = min(1.0, step / max(1, args.anneal_ramp))
        return int(round(bs - (bs - be) * frac))

    # per-step live regime logging (env REGIME_LOG=1) -> out_dir/regime_log.jsonl
    _REGIME_LOG = os.environ.get("REGIME_LOG", "0") == "1"
    _regime_path = out_dir / "regime_log.jsonl"
    if _REGIME_LOG:
        out_dir.mkdir(parents=True, exist_ok=True)
        _regime_path.write_text("")
        print(f"[regime-log] ON -> {_regime_path} "
              f"(per-step dead/useful/floored/acc/len/corr(adv,len); analyze with analyze_regime_log.py)")

    def reward_func(completions, **kwargs):
        gts = kwargs.get("gt_answer")
        ptexts = kwargs.get("problem_text")
        sidx = kwargs.get("source_idx")
        out = []
        _bvals = []   # budget_anneal: per-completion B this step, for logging
        for i, comp in enumerate(completions):
            gt = gts[i]
            if args.reward == "sat_live_clip":
                r = R.saturation_live_clip_reward(
                    comp, gt, scorer=sat_scorer, problem_text=ptexts[i],
                    tokenizer=tokenizer, alpha=args.alpha, curriculum_mult=curr_mult(),
                    max_chunks=SCORER_MAX_CHUNKS)
            elif args.reward == "sat_commit":
                r = R.saturation_commit_reward(
                    comp, gt, scorer=sat_scorer, problem_text=ptexts[i],
                    tokenizer=tokenizer, alpha=args.alpha, beta=args.beta,
                    curriculum_mult=curr_mult(), max_chunks=SCORER_MAX_CHUNKS)
            elif args.reward == "budget_anneal":
                B = budget_at(sidx[i], curr["step"]) if sidx is not None else None
                _bvals.append(B if B is not None else 0)
                r = R.saturation_budget_mult_clip_reward(
                    comp, gt, budget=B, tokenizer=tokenizer, alpha=args.alpha)
            else:  # len
                r = R.length_penalty_reward_mv(
                    comp, gt, tokenizer=tokenizer,
                    L_target=args.len_target, alpha=args.len_alpha)
            if args.dense_coef:   # optional format shaping (off by default)
                r += args.dense_coef * R.format_bonus(comp)
            out.append(r)
        # budget_anneal: report the annealed B. Skip the pre-train sanity call (1 completion,
        # not divisible by G - its lone dummy problem isn't in budget_ref and would false-WARN).
        # Print every step on short runs (smokes) so the B_start->B_end descent is visible; else %10.
        _mean_B = None
        if args.reward == "budget_anneal" and _bvals and len(_bvals) % args.num_generations == 0 \
                and len(_bvals) >= args.num_generations:
            _nz = [b for b in _bvals if b]   # nonzero = problem had a budget in budget_ref
            _mean_B = sum(_nz) / len(_nz) if _nz else 0
            if curr["step"] % 10 == 0 or args.steps <= 20:
                print(f"[budget_anneal] step={curr['step']} mean_B={_mean_B:.0f} "
                      f"covered={len(_nz)}/{len(_bvals)} (ramp {args.anneal_ramp})")
                if len(_nz) < len(_bvals):   # uncovered => filter not aligned to budget_ref keys
                    print(f"[budget_anneal] WARN {len(_bvals) - len(_nz)}/{len(_bvals)} problems had NO budget "
                          f"(source_idx not in budget_ref) -> trained as correctness-only. "
                          f"Filter the pool to the budgeted set (e.g. --filter-json deepscaler_k8_pgt0.json).")
        if _NOSTD:
            # Stash per-group std for the no-std advantage patch. Reshape in the SAME
            # consecutive-G grouping TRL uses (rewards.view(-1, num_generations)) and
            # match torch.std's default unbiased estimator (correction/ddof=1). The
            # pre-train sanity call passes a single completion (not divisible by G) -
            # skip it; only real training batches stash.
            g = args.num_generations
            if len(out) % g == 0 and len(out) >= g:
                a = np.asarray(out, dtype=np.float32).reshape(-1, g)
                _grp_std["v"] = np.repeat(a.std(axis=1, ddof=1), g)
        # log per-step training-regime health (skips the pre-train sanity call)
        if _REGIME_LOG:
            gen = args.num_generations
            if len(out) % gen == 0 and len(out) >= gen:
                diag = regime_diagnostics(out, completions, gts, gen, tokenizer,
                                          getattr(args, "alpha", 0.1))
                if diag is not None:
                    diag["step"] = curr["step"]
                    if _mean_B is not None:   # budget_anneal: record the annealed budget this step
                        diag["mean_B"] = round(_mean_B, 1)
                    with open(_regime_path, "a") as _fh:
                        _fh.write(json.dumps(diag) + "\n")
                    _c = diag["corr_adv_thinklen_correct"]
                    _flr = diag["frac_floored_correct"]
                    print(f"[regime] step={diag['step']} acc={diag['acc']:.2f} "
                          f"dead={diag['frac_dead']:.0%} useful={diag['frac_useful']:.0%} "
                          f"flr={('%.0f%%' % (100*_flr)) if _flr is not None else 'n/a'} "
                          f"meanLt={diag['mean_think_len']:.0f} "
                          f"{('B=%.0f ' % _mean_B) if _mean_B is not None else ''}"
                          f"corr(adv,Lt|c)={('%.2f' % _c) if _c is not None else 'n/a'} "
                          f"R={diag['mean_reward']:.2f}")
        return out

    # sanity: reward must run on a hand-crafted completion before training
    fake = ["<think>One step. Two steps.</think>\n\n**Final answer:** $\\boxed{42}$"]
    print(f"  sanity reward: {reward_func(fake, gt_answer=[rows[0]['gt_answer']], problem_text=[rows[0]['problem_text']])}")

    # ---- vLLM init patch: enforce_eager + cap context length ----
    # CRITICAL on a co-located GPU: vLLM profiles its activation peak at the
    # model's FULL context (131072 tok) -> ~17 GiB, which (with gpu_memory_util
    # bounding weights+activation+KV) leaves NEGATIVE room for KV and aborts
    # ("No available memory for the cache blocks"). We never generate more
    # than max_prompt+max_completion tokens, so cap max_model_len to that (+buffer):
    # activation shrinks ~14x, freeing KV and ~15 GiB of headroom for training.
    _MAX_MODEL_LEN = args.max_prompt_len + args.max_completion_len + 1024
    import vllm as _vllm
    _orig = _vllm.LLM.__init__
    def _patched(self, *a, **k):
        k.setdefault("enforce_eager", True)
        # FORCE (not setdefault): TRL 0.15.2 passes max_model_len=None explicitly,
        # so setdefault no-ops and vLLM falls back to the 131072 model default ->
        # 17 GiB activation -> negative KV. Overwrite it unconditionally.
        k["max_model_len"] = _MAX_MODEL_LEN
        print(f"[vllm-patch] forcing max_model_len={_MAX_MODEL_LEN}, enforce_eager={k.get('enforce_eager')}")
        return _orig(self, *a, **k)
    _vllm.LLM.__init__ = _patched

    grpo_config = GRPOConfig(
        output_dir=str(out_dir / "trainer"),
        learning_rate=LEARNING_RATE, warmup_ratio=0.1, lr_scheduler_type="cosine",
        max_steps=args.steps,
        temperature=(LOWTEMP if _needs_scorer else 0.9),
        per_device_train_batch_size=args.num_generations,
        gradient_accumulation_steps=1, num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_len, max_completion_length=args.max_completion_len,
        logging_steps=2, save_strategy="steps", save_steps=max(args.steps // 8, 10),
        save_total_limit=2, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed, report_to="none",
        # vllm_device="auto" -> cuda:0 when only one GPU is visible (H200:1), so
        # vLLM co-locates with the policy. The small vllm_gpu_mem leaves room.
        use_vllm=True, vllm_device="auto", vllm_gpu_memory_utilization=args.vllm_gpu_mem)

    # Safety guard (now moot on H200:1, kept in case anyone runs >1 GPU): force
    # _n_gpu=1 so HF Trainer never wraps the policy in nn.DataParallel (that would
    # replicate it onto another GPU and OOM the 8k logits).
    grpo_config._n_gpu = 1

    trainer = GRPOTrainer(model=model, reward_funcs=reward_func, args=grpo_config,
                          train_dataset=ds, processing_class=tokenizer)
    # ALWAYS register: it advances curr["step"], which budget_anneal's interpolation
    # depends on (the sat curriculum print inside is self-gated by _needs_scorer).
    trainer.add_callback(CurriculumLogger())

    # Resume from the latest checkpoint on the persistent volume if one exists.
    # Modal H200s can be preempted: a preempted job is requeued and re-runs
    # this script in a fresh pod. Without resume it would restart at step 0 every
    # time and may never finish a 200-step run. Checkpoints (save_steps) live under
    # out_dir/trainer on the mounted volume, so they survive pod death. get_last_
    # checkpoint returns None on the first run -> trains fresh.
    from transformers.trainer_utils import get_last_checkpoint
    resume_ckpt = None
    if os.path.isdir(grpo_config.output_dir):
        resume_ckpt = get_last_checkpoint(grpo_config.output_dir)
    print(f"\n=== training {args.steps} steps "
          f"({'RESUME from ' + resume_ckpt if resume_ckpt else 'fresh start'}) ===")
    t0 = time.time()
    res = trainer.train(resume_from_checkpoint=resume_ckpt)
    print(f"training done in {(time.time()-t0)/60:.1f} min; final loss {res.training_loss:.4f}")

    with (out_dir / "train_log.jsonl").open("w") as f:
        for rec in trainer.state.log_history:
            f.write(json.dumps(rec) + "\n")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"adapter -> {adapter_dir}")
    print(f"=== DONE: eval next with run_eval.py --adapter-path {adapter_dir} ===")


_TOK = None
def tok_prompt(problem_text):
    # chat-template the prompt to match run_eval (train/eval format parity).
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _TOK.apply_chat_template(
        [{"role": "user", "content": PROMPT_TMPL.format(problem_text=problem_text)}],
        tokenize=False, add_generation_prompt=True)


if __name__ == "__main__":
    main()
