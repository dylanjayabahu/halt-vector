#!/usr/bin/env python
"""Correction-SFT trainer ("learn to stop"). Modal / TRL 0.15.2.

LoRA SFT on the corrected trajectories from build_correction_sft.py,
with completion-only loss (DataCollatorForCompletionOnlyLM on the DeepSeek-R1
assistant tag) so we train only on the assistant target, not the prompt.

No vLLM, no reward model - plain SFT. The dataset mixes TRUNCATED targets (stop at
saturation + commit) with KEEP-FULL hard examples so the model learns to stop early
*when it saturates early* and stay long otherwise (adaptive, not blanket-short).

Usage (pod):
  python train_sft.py --data /vol/sft_corrections/deepscaler_corrections.jsonl \
      --out-dir /vol/sft_corr_s17 --seed 17
  # SMOKE: --smoke (64 rows / 1 epoch / 2k seq)
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path

import os; MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
RESPONSE_TEMPLATE = "<｜Assistant｜>"   # R1-Distill assistant tag - completion-only boundary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="sft_corrections.jsonl (messages rows)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=8192, help="cover KEEP-FULL hard examples (~8k)")
    ap.add_argument("--bsz", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--boundary-weight", type=float, default=1.0,
                    help="up-weight the last --boundary-tokens of each completion (the </think>+"
                         "commit region) by this factor. 1.0 = standard SFT. Tests whether the halt signal "
                         "being ~0.3%% of token-mass was the bottleneck.")
    ap.add_argument("--boundary-tokens", type=int, default=128,
                    help="how many trailing completion tokens count as the 'boundary' (stop+commit region)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

    if args.smoke:
        args.epochs, args.max_seq_len = 1.0, 2048

    out_dir = Path(args.out_dir)
    (out_dir / "trainer").mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    rows = [json.loads(l) for l in Path(args.data).open()]
    if args.smoke:
        rows = rows[:64]
    from collections import Counter
    kinds = Counter(r.get("kind") for r in rows)
    print(f"=== correction-SFT: {len(rows)} examples {dict(kinds)} "
          f"epochs={args.epochs} lr={args.lr} max_seq={args.max_seq_len} seed={args.seed} -> {out_dir} ===")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def to_text(ex):
        # ⚠️ Do NOT pass the full messages through apply_chat_template: the R1-Distill template
        # STRIPS the <think>...</think> block out of assistant-turn content, silently deleting the
        # reasoning we are training on (without this, the model collapses to acc 0.384 /
        # closed=0.01 because every think block is removed before the loss sees it). Compose manually:
        # the generation prompt already opens the block with "<｜Assistant｜><think>\n", so append the
        # assistant body with its own leading <think> stripped (avoid doubling) + EOS. This preserves
        # the reasoning AND keeps the <｜Assistant｜> masking boundary for completion-only loss.
        user_msgs = [m for m in ex["messages"] if m["role"] == "user"]
        asst = next(m for m in ex["messages"] if m["role"] == "assistant")["content"]
        prompt = tokenizer.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
        body = asst
        for pre in ("<think>\n", "<think>"):
            if body.startswith(pre):
                body = body[len(pre):]
                break
        return prompt + body + tokenizer.eos_token

    sample = to_text(rows[0])
    if RESPONSE_TEMPLATE not in sample:
        raise SystemExit(f"RESPONSE_TEMPLATE {RESPONSE_TEMPLATE!r} not in templated text - masking would fail")
    # the bug above is silent - assert the think block actually survived before paying for training
    if sample.count("<think>") != 1 or "</think>" not in sample:
        raise SystemExit(f"FORMAT CHECK FAILED: <think> count={sample.count('<think>')} "
                         f"</think> present={'</think>' in sample} - reasoning not preserved; do NOT train")
    loss_head = sample.split(RESPONSE_TEMPLATE, 1)[1][:90]
    print(f"=== FORMAT CHECK OK: <think>=1, </think> present. Loss-region head: {loss_head!r} ===")
    ds = Dataset.from_list([{"text": to_text(r)} for r in rows])

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    print(f"  model+LoRA ready in {time.time()-t0:.0f}s")

    base_collator_kwargs = dict(
        response_template=tokenizer.encode(RESPONSE_TEMPLATE, add_special_tokens=False),
        tokenizer=tokenizer)

    # ---- optional boundary-weighted loss (default OFF == standard SFT) ----
    # The stop decision is ~0.3% of token-mass, so averaged CE has little leverage on it.
    # This up-weights the last --boundary-tokens completion tokens (the </think> + commit region) so the
    # halting decision carries real gradient weight. Isolates whether token-mass was THE bottleneck.
    use_boundary = abs(args.boundary_weight - 1.0) > 1e-9
    if use_boundary:
        import torch as _t
        from torch.nn import CrossEntropyLoss

        class BoundaryWeightCollator(DataCollatorForCompletionOnlyLM):
            def __init__(self, bw, btok, **kw):
                super().__init__(**kw)
                self.bw, self.btok = bw, btok

            def __call__(self, examples):
                batch = super().__call__(examples)
                labels = batch["labels"]
                w = _t.ones_like(labels, dtype=_t.float)
                for i in range(labels.size(0)):
                    nz = (labels[i] != -100).nonzero(as_tuple=True)[0]  # completion positions
                    if nz.numel():
                        w[i, nz[-self.btok:]] = self.bw                  # last btok of completion
                batch["token_weights"] = w
                return batch

        class BoundaryWeightedSFTTrainer(SFTTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                weights = inputs.pop("token_weights")
                labels = inputs["labels"]
                out = model(**{k: v for k, v in inputs.items() if k != "labels"})
                logits = out.logits
                sl = logits[..., :-1, :].contiguous()
                slbl = labels[..., 1:].contiguous()
                sw = weights[..., 1:].contiguous()
                tok_loss = CrossEntropyLoss(reduction="none")(
                    sl.view(-1, sl.size(-1)), slbl.view(-1)).view(slbl.shape)
                mask = (slbl != -100).float()
                wm = sw * mask
                loss = (tok_loss * wm).sum() / wm.sum().clamp_min(1.0)
                return (loss, out) if return_outputs else loss

        collator = BoundaryWeightCollator(args.boundary_weight, args.boundary_tokens, **base_collator_kwargs)
        trainer_cls = BoundaryWeightedSFTTrainer
        print(f"=== BOUNDARY-WEIGHTED SFT: last {args.boundary_tokens} completion tok weighted "
              f"x{args.boundary_weight} (halt-signal emphasis) ===")
    else:
        collator = DataCollatorForCompletionOnlyLM(**base_collator_kwargs)
        trainer_cls = SFTTrainer

    cfg = SFTConfig(
        output_dir=str(out_dir / "trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bsz, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_ratio=0.1, lr_scheduler_type="cosine",
        logging_steps=2, save_strategy="steps", save_steps=50, save_total_limit=2,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_seq_length=args.max_seq_len, dataset_text_field="text", packing=False,
        seed=args.seed, report_to="none")

    trainer = trainer_cls(model=model, args=cfg, train_dataset=ds,
                          data_collator=collator, processing_class=tokenizer)

    from transformers.trainer_utils import get_last_checkpoint
    resume_ckpt = get_last_checkpoint(cfg.output_dir) if os.path.isdir(cfg.output_dir) else None
    print(f"=== training ({'RESUME ' + resume_ckpt if resume_ckpt else 'fresh'}) ===")
    t0 = time.time()
    res = trainer.train(resume_from_checkpoint=resume_ckpt)
    print(f"training done in {(time.time()-t0)/60:.1f} min; final loss {res.training_loss:.4f}")

    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"adapter -> {adapter_dir}")
    print(f"=== DONE: eval with run_eval.py --adapter-path {adapter_dir} (AMC @8k, RUN_SCAN=1) ===")


if __name__ == "__main__":
    main()
