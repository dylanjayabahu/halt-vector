#!/usr/bin/env python
"""SimPO LoRA training on talk-out preference pairs.

Trains DeepSeek-R1-Distill-Qwen-7B (LoRA r=16/α=32) with SimPO (TRL CPOTrainer,
loss_type="simpo") on the pairs from build_dpo_pairs.py:
  chosen   = committed-correct rollout (had it, kept it, short tail)
  rejected = talk-out (had it, talked itself out -> wrong) | rambled-correct (long)

Why SimPO (not vanilla DPO):
  * length-normalized reward (log p / |y|) -> does NOT inflate length the way DPO
    does; essential for a compression goal where rejecteds are the LONG rollouts.
  * reference-free -> no ref-model forward: fits a single H200 with headroom, and
    no generation (offline preference), so NO vLLM / co-location / scorer at all.
    This is a plain HF training loop - far simpler than train_grpo.py.

This directly attacks the talk-out pool that sat_live_clip (correctness-gated ->
zero gradient on wrong-final rollouts) and a flat `len` (blind to which tokens are
post-saturation) structurally cannot reach.

Usage (pod):
  python train_dpo.py --pairs /vol/dpo_pairs/deepscaler_talkout.jsonl \
      --out-dir /vol/simpo_s17 --seed 17
  # SMOKE first (tiny, validates the path + memory at long max_length):
  python train_dpo.py --pairs <...> --out-dir /vol/simpo_smoke --smoke
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="dpo_pairs.jsonl from build_dpo_pairs.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    # SimPO knobs (CPOConfig). beta~2.0 / gamma~1.0 is a standard SimPO operating point;
    # cpo_alpha=0 is pure SimPO, a small value adds a stabilizing NLL term on the chosen.
    ap.add_argument("--algo", choices=["simpo", "dpo"], default="simpo",
                    help="simpo (CPOTrainer, length-NORMALIZED - cancels length-based preferences!) or "
                         "dpo (DPOTrainer, sum-logp - prefers the shorter sequence, REQUIRED for halt "
                         "compression pairs where chosen is a short prefix of rejected). In practice "
                         "SimPO margins≈0 because chosen≈rejected per-token.")
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--simpo-gamma", type=float, default=1.0)
    ap.add_argument("--cpo-alpha", type=float, default=0.05)
    ap.add_argument("--dpo-beta", type=float, default=0.1, help="vanilla-DPO KL strength (--algo dpo)")
    ap.add_argument("--rpo-alpha", type=float, default=0.0,
                    help="DPO+SFT (RPO): weight of the NLL-on-chosen term. >0 maximizes log P(chosen) "
                         "alongside the preference, anchoring chosen's ABSOLUTE likelihood up so DPO can't "
                         "win by displacing it down (without it, DPO can drive rewards/chosen NEGATIVE).")
    ap.add_argument("--max-length", type=int, default=9216, help="prompt+completion cap; rejecteds ramble to ~8k")
    ap.add_argument("--max-prompt-length", type=int, default=1024)
    ap.add_argument("--bsz", type=int, default=1, help="per-device batch (long 8k seqs -> keep small)")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--talkout-only", action="store_true",
                    help="keep only kind=='talkout' pairs - the clean thesis test (drops the "
                         "ramble/compression pairs that overlap the flat-len signal)")
    ap.add_argument("--smoke", action="store_true", help="64 pairs / ~10 steps / 2k max_length")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.algo == "dpo":
        from trl import DPOConfig, DPOTrainer
    else:
        from trl import CPOConfig, CPOTrainer

    MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
    LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

    if args.smoke:
        args.epochs, args.max_length = 1.0, 2048

    out_dir = Path(args.out_dir)
    (out_dir / "trainer").mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    # ---- data: keep ONLY prompt/chosen/rejected (CPOTrainer's required columns) ----
    rows = [json.loads(l) for l in Path(args.pairs).open()]
    if args.talkout_only:
        rows = [r for r in rows if r.get("kind") == "talkout"]
        if not rows:
            raise SystemExit("--talkout-only kept 0 pairs (no kind=='talkout' rows)")
    if args.smoke:
        rows = rows[:64]
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
                            for r in rows])
    n_talkout = sum(1 for r in rows if r.get("kind") == "talkout")
    _bdesc = (f"beta={args.dpo_beta} loss=sigmoid(sum-logp) rpo_alpha={args.rpo_alpha}" if args.algo == "dpo"
              else f"beta={args.beta} gamma={args.simpo_gamma} cpo_alpha={args.cpo_alpha} (length-norm)")
    print(f"=== {args.algo.upper()} train: {len(ds)} pairs ({n_talkout} talkout / {len(rows)-n_talkout} ramble) "
          f"{_bdesc} max_len={args.max_length} seed={args.seed} -> {out_dir} ===")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    print(f"  base model loaded in {time.time()-t0:.0f}s")

    _lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                       target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
    _common = dict(
        output_dir=str(out_dir / "trainer"),
        max_length=args.max_length, max_prompt_length=args.max_prompt_length,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.1,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bsz, gradient_accumulation_steps=args.grad_accum,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=2, save_strategy="steps", save_steps=50, save_total_limit=2,
        seed=args.seed, report_to="none", remove_unused_columns=False)

    if args.algo == "dpo":
        # vanilla DPO (sum-logp): prefers the shorter sequence - the RIGHT tool for halt-compression pairs.
        # ref_model=None + peft_config => TRL uses the adapter-disabled base as reference (no extra weights).
        cfg = DPOConfig(beta=args.dpo_beta, loss_type="sigmoid", rpo_alpha=args.rpo_alpha, **_common)
        trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=ds,
                             processing_class=tokenizer, peft_config=_lora)
    else:
        cfg = CPOConfig(loss_type="simpo", beta=args.beta, simpo_gamma=args.simpo_gamma,
                        cpo_alpha=args.cpo_alpha, **_common)
        trainer = CPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tokenizer,
                             peft_config=_lora)

    # preemption-safe resume (Modal H200s can be preempted) - same pattern as GRPO trainer
    from transformers.trainer_utils import get_last_checkpoint
    resume_ckpt = get_last_checkpoint(cfg.output_dir) if os.path.isdir(cfg.output_dir) else None
    print(f"=== training ({'RESUME ' + resume_ckpt if resume_ckpt else 'fresh'}) ===")
    t0 = time.time()
    res = trainer.train(resume_from_checkpoint=resume_ckpt)
    print(f"training done in {(time.time()-t0)/60:.1f} min; final loss {res.training_loss:.4f}")

    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    with (out_dir / "train_log.jsonl").open("w") as f:
        for rec in trainer.state.log_history:
            f.write(json.dumps(rec) + "\n")
    print(f"adapter -> {adapter_dir}")
    print(f"=== DONE: eval next with run_eval.py --adapter-path {adapter_dir} (AMC @8k, RUN_SCAN=1) ===")


if __name__ == "__main__":
    main()
