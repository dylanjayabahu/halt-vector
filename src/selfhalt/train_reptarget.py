#!/usr/bin/env python
"""Representation-target training (freeze-above L18). Modal / TRL 0.15.2.

Teach the model to turn its own causal stop knob at B_end. Steering +axis at L18 causes the model to
stop; so we add a dense, per-position auxiliary loss that pushes the L18 value-axis projection UP at positions
>= B_end and DOWN before, alongside a plain LM loss on the FULL correct trace. LoRA is scoped to layers 0..L
(`layers_to_transform`) so the *reader* (layers L+1..end, which defines what the axis MEANS) stays frozen -
this anchors the axis against drift (the "freeze-above-L" idea). The only thing that can
shorten generation at inference (no hook, no steering) is the trained-in +axis@B_end firing the frozen reader's
stop - the cleanest test of the thesis.

Why this can clear where SFT and RL fell short: the target lives per-position in representation space
(dense, per-problem), so it dodges SFT's dilution (the halt was 0.34% of the token loss) and RL's
credit-assignment smear.

The crux: training only raises the *projection*; the halt fires only if the self-generated +axis is large
enough to trip the frozen reader the way hook-injected +alpha did. --target-m is calibrated to the +10/L18
steering shift (natural range value@start~-0.10 -> value@end~+0.12; push toward the steered regime).
If the projection rises but generation doesn't shorten, the overfit floor fails *informatively*.

--target-shape recon: instead of maximizing a scalar projection (which lets the writer corrupt
off-axis dims to satisfy it - off-axis rambling), regress the FULL L18 vector to the STEERED activation
h_base + sched*(alpha/100)*mean_norm*axis. h_base is the frozen base (adapter-off) activation, so off-axis dims
are pinned to natural; the target IS the exact vector steering injects, which the frozen reader provably acts on.
sched is a per-token peak schedule (hold/tent/gate) reaching 1 at B_end. This is the highest-leverage untested variant.

Data: overfitN_reptarget.jsonl from make_overfit_filter.py - full-trace rows {messages:[user,assistant],
b_end}. Uses the value-axis cosine-sim readout (value_axis_core.project_tokens) matched to build_value_axis.

  python train_reptarget.py --data /vol/value_axis/overfit24_reptarget.jsonl \
      --out-dir /vol/t4ap_reptarget_s17 --axis-path /vol/value_axis/axis_math_lockon.npy \
      --layer 18 --target-m 0.15 --lambda-aux 1.0 --epochs 12 --seed 17
  # SMOKE: --smoke (2 rows / 1 epoch / short seq)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import value_axis_core as V

MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
LORA_MLP = ["gate_proj", "up_proj", "down_proj"]   # Qwen2 MLP; appended when --lora-mlp (capacity probe)
RESP_TAG = "<｜Assistant｜>"     # R1-Distill assistant tag - completion-only boundary (train only after it)


def build_example(tok, messages, b_end, max_seq_len, recon_sched="hold", release_frac=1.0):
    """Tokenize prompt+body+eos and return (input_ids, labels, pre_mask, post_mask, ramp, sched) as equal-length
    lists. labels: -100 up to & incl. the assistant tag (completion-only); pre/post masks flag THINK-region tokens
    with cumulative think-token count < B_end (pre) or >= B_end (post). `ramp` is a per-token unit target in
    [-1,+1] for the --target-shape ramp objective: for THINK token k it is 2*min(k/B_end,1)-1 (rises -1->+1 as
    the token count approaches B_end, then holds +1); 0.0 for non-think tokens. `sched` is a per-token [0,1] peak
    schedule for --target-shape recon (hold: rise 0->1 by B_end then held; tent: rise then linear release over
    release_frac*B_end; gate: 0 pre-B_end then 1); 0.0 off-think. Returns None if malformed."""
    user_msgs = [m for m in messages if m["role"] == "user"]
    asst = next(m for m in messages if m["role"] == "assistant")["content"]
    prompt = tok.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
    body = asst                                             # strip a leading <think> so we don't double it
    for pre in ("<think>\n", "<think>"):
        if body.startswith(pre):
            body = body[len(pre):]
            break
    text = prompt + body + tok.eos_token
    if RESP_TAG not in text or text.count("<think>") != 1 or "</think>" not in text:
        return None                                        # FORMAT CHECK: reasoning must survive, tags intact
    resp_char = text.index(RESP_TAG) + len(RESP_TAG)       # completion (loss) begins after the assistant tag
    t_open = text.find("<think>")
    content_start = t_open + len("<think>")                # think tokens counted from just after the tag
    think_end = text.find("</think>")

    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False,
              truncation=True, max_length=max_seq_len)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    labels = [-100] * len(ids)
    pre_mask = [0.0] * len(ids)
    post_mask = [0.0] * len(ids)
    ramp = [0.0] * len(ids)
    sched = [0.0] * len(ids)
    think_rank = 0
    for i, (s, e) in enumerate(offs):
        if s == e:                                         # special / empty token
            continue
        if s >= resp_char:
            labels[i] = ids[i]                             # completion-only loss
        if content_start <= s and e <= think_end:          # a THINK-region token
            think_rank += 1
            if think_rank >= b_end:
                post_mask[i] = 1.0
            else:
                pre_mask[i] = 1.0
            ramp[i] = 2.0 * min(think_rank / max(b_end, 1), 1.0) - 1.0   # -1 -> +1 by B_end, then held +1
            rise = min(think_rank / max(b_end, 1), 1.0)                  # 0 -> 1 by B_end (caps at 1)
            if recon_sched == "gate":
                sched[i] = 0.0 if think_rank < b_end else 1.0           # nothing added pre-B_end, hold after
            elif recon_sched == "tent":
                sched[i] = rise if think_rank < b_end else \
                    max(0.0, 1.0 - (think_rank - b_end) / max(release_frac * b_end, 1.0))
            else:                                                       # hold (default): grow & peak, then hold
                sched[i] = rise
    if think_rank == 0 or all(l == -100 for l in labels):  # nothing to supervise
        return None
    return ids, labels, pre_mask, post_mask, ramp, sched


def soft_lm_weights(shifted_labels, shifted_post_mask, w):
    """SOFT truncation weight vector for the per-token LM CE. Pure/framework-agnostic - takes the
    ALREADY-CAUSAL-SHIFTED label & post_mask rows (i.e. labels[..., 1:] / post_mask[..., 1:], so entry i is the
    weight for the loss term that PREDICTS label position i+1) and returns a same-length list of per-position
    weights: 1.0 on every supervised (label != -100) position, EXCEPT `w` where the shifted post_mask is truthy
    (post-B_end THINK tokens). Ignored (-100) positions get 0.0 (they contribute nothing to CE regardless). With
    w=1.0 every supervised weight is 1.0 -> the weighted mean equals the plain CrossEntropyLoss mean byte-for-byte.

    Operates elementwise on flat python sequences so it can be unit-tested with no torch; the trainer builds the
    same vector directly on tensors (see compute_loss). `shifted_labels`/`shifted_post_mask` may be nested (2-D)."""
    def one(labels_row, post_row):
        out = []
        for lb, pm in zip(labels_row, post_row):
            if lb == -100:
                out.append(0.0)                         # unsupervised: masked out of CE anyway
            elif pm:                                    # post-B_end THINK token -> down-weight
                out.append(float(w))
            else:
                out.append(1.0)                         # pre-B_end think + final-answer tokens -> full weight
        return out
    if shifted_labels and isinstance(shifted_labels[0], (list, tuple)):
        return [one(lr, pr) for lr, pr in zip(shifted_labels, shifted_post_mask)]
    return one(shifted_labels, shifted_post_mask)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="overfitN_reptarget.jsonl (messages + b_end per row)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--axis-path", required=True, help="axis_math_lockon.npy [n_layers, hidden]")
    ap.add_argument("--layer", type=int, default=18, help="axis/steer layer L (train 0..L, freeze L+1..end)")
    ap.add_argument("--target-m", type=float, default=0.15,
                    help="hinge target for the cosine-sim projection (calibrated to the +10/L18 steering shift)")
    ap.add_argument("--lambda-aux", type=float, default=1.0, help="weight on the representation-target loss")
    ap.add_argument("--post-bend-lm-weight", type=float, default=1.0,
                    help="SOFT truncation: per-token weight w on the LM CE for post-B_end THINK "
                         "tokens (post_mask==1). w<1 eases the 'keep talking' competition (recon halt survives more "
                         "epochs/data) while final-answer tokens (post_mask==0) keep FULL weight (accuracy anchor). "
                         "w=1.0 (default) reproduces the plain full-trace LM CE byte-for-byte; w=0 ~ hard-trunc.")
    ap.add_argument("--lambda-bt", type=float, default=0.0, help="(optional) push proj DOWN at backtracks; off=0")
    ap.add_argument("--proj-mode", choices=["cosine", "raw"], default="cosine",
                    help="cosine (bounded [-1,1], current) | raw (magnitude along axis, normalized by the base "
                         "mean L18 think-token norm -> proj in steering-alpha/100 units, breaks the cosine ceiling)")
    ap.add_argument("--target-shape", choices=["step", "ramp", "recon"], default="step",
                    help="step (one-sided hinge: down pre-B_end, up post, current) | ramp (two-sided smooth-L1 "
                         "tracking a -m..+m schedule that reaches +m at B_end then holds) | recon (regress the FULL "
                         "L18 vector to the STEERED activation h_base + sched*(alpha/100)*mean_norm*axis)")
    ap.add_argument("--steer-alpha", type=float, default=10.0,
                    help="recon: steering strength alpha (percent of mean L18 norm; 10 ~ a strong "
                         "single-alpha steer). Target adds (alpha/100)*mean_norm along the axis at the schedule peak.")
    ap.add_argument("--recon-sched", choices=["hold", "tent", "gate"], default="hold",
                    help="recon peak schedule: hold (grow->peak@B_end->hold) | tent (grow->release) | gate (0 pre, 1 post)")
    ap.add_argument("--release-frac", type=float, default=1.0,
                    help="recon tent: release width in units of B_end think-tokens (linear decay 1->0)")
    ap.add_argument("--lora-mlp", action="store_true",
                    help="also LoRA the MLP (gate/up/down_proj) on layers 0..L (capacity probe)")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=float, default=12.0, help="many epochs - this is the OVERFIT floor")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=10240)
    ap.add_argument("--bsz", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import torch.nn.functional as Fn
    from torch.nn import CrossEntropyLoss
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    if args.smoke:
        args.epochs, args.max_seq_len = 1.0, 4096

    out_dir = Path(args.out_dir)
    (out_dir / "trainer").mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    rows = [json.loads(l) for l in Path(args.data).open()]
    if args.smoke:
        rows = rows[:2]
    built, n_bad = [], 0
    for r in rows:
        b_end = int(r.get("b_end", 0))
        ex = build_example(tok, r["messages"], b_end, args.max_seq_len,
                           recon_sched=args.recon_sched, release_frac=args.release_frac)
        if ex is None:
            n_bad += 1; continue
        ids, labels, pre_m, post_m, ramp_u, sched_u = ex
        built.append({"input_ids": ids, "labels": labels, "pre_mask": pre_m, "post_mask": post_m,
                      "ramp": ramp_u, "sched": sched_u})
    if not built:
        raise SystemExit("no usable rows (FORMAT CHECK dropped all) - do NOT train")
    n_post = sum(sum(x["post_mask"]) for x in built)
    n_pre = sum(sum(x["pre_mask"]) for x in built)
    print(f"=== rep-target: {len(built)} rows ({n_bad} dropped)  layer=L{args.layer}  target_m={args.target_m}  "
          f"lambda_aux={args.lambda_aux}  proj={args.proj_mode}  shape={args.target_shape}  "
          f"steer_a={args.steer_alpha}  recon_sched={args.recon_sched}  release_frac={args.release_frac}  "
          f"post_bend_lm_weight={args.post_bend_lm_weight}  "
          f"lora_mlp={args.lora_mlp}  epochs={args.epochs}  seed={args.seed} ===")
    if args.post_bend_lm_weight != 1.0:
        print(f"    SOFT-TRUNC: LM CE on post-B_end THINK tokens down-weighted x{args.post_bend_lm_weight} "
              f"(pre-B_end think + final-answer tokens keep full weight)")
    print(f"    per-position labels: pre-B_end think-tok={int(n_pre)}  post-B_end think-tok={int(n_post)} "
          f"(both should be > 0)")
    ds = Dataset.from_list(built)

    # --- unit axis at layer L (cosine-sim readout, matched to build_value_axis / value_scan) ---
    axis = np.load(args.axis_path)
    unit_axis_np = V.unit(axis[args.layer], axis=-1)
    print(f"    axis={args.axis_path} layer={args.layer} ||unit||={np.linalg.norm(unit_axis_np):.3f}")

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False
    n_layers = model.config.num_hidden_layers
    if not (0 <= args.layer < n_layers):
        raise SystemExit(f"--layer {args.layer} out of range for {n_layers}-layer model")
    hs_index = args.layer + 1                                                     # hidden_states[0]=embeddings

    # --- raw / recon: measure the BASE-model mean L18 think-token residual norm ONCE (fixed reference) ---
    # raw proj is normalized by this so target_m is in steering-alpha/100 units (steer adds (alpha/100)*mean_norm);
    # recon sizes its steer target the same way. Measured on the base model (natural norm) BEFORE the LoRA wrap;
    # per-batch would be a moving target as the writer inflates norms. Guarded so cosine/step never pays this pass.
    mean_norm = None
    if args.proj_mode == "raw" or args.target_shape == "recon":
        _dev = next(model.parameters()).device
        _tot, _cnt = 0.0, 0.0
        with torch.no_grad():
            for b in built:
                ids_t = torch.tensor([b["input_ids"]], device=_dev)
                o = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t),
                          output_hidden_states=True, use_cache=False)
                hh = o.hidden_states[hs_index].float()[0]                         # [S, hidden]
                mm = torch.tensor([p + q for p, q in zip(b["pre_mask"], b["post_mask"])],
                                  device=_dev, dtype=torch.float32)               # [S] think mask
                _tot += float((hh.norm(dim=-1) * mm).sum()); _cnt += float(mm.sum())
                del o, hh
        mean_norm = _tot / max(_cnt, 1.0)
        assert mean_norm > 0, "mean_norm must be > 0"
        print(f"    [norm] base mean L18 think-token norm = {mean_norm:.2f} "
              f"(raw/recon normalized by this; target_m & steer in steering-alpha/100 units)", flush=True)

    # freeze ABOVE L: LoRA only on layers 0..L; layers L+1..end (the axis's READER) stay frozen -> anchors drift
    lora_targets = LORA_TARGETS + (LORA_MLP if args.lora_mlp else [])
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=lora_targets,
        layers_to_transform=list(range(args.layer + 1)), bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    print(f"    LoRA targets={lora_targets} on layers 0..{args.layer} (freeze {args.layer+1}..{n_layers-1}); "
          f"model+LoRA in {time.time()-t0:.0f}s")
    device = next(model.parameters()).device
    unit_axis = torch.tensor(unit_axis_np, device=device, dtype=torch.float32)   # [hidden]

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        def padto(seq, val): return seq + [val] * (maxlen - len(seq))
        input_ids = torch.tensor([padto(b["input_ids"], pad) for b in batch], dtype=torch.long)
        labels = torch.tensor([padto(b["labels"], -100) for b in batch], dtype=torch.long)
        pre_mask = torch.tensor([padto(b["pre_mask"], 0.0) for b in batch], dtype=torch.float)
        post_mask = torch.tensor([padto(b["post_mask"], 0.0) for b in batch], dtype=torch.float)
        ramp = torch.tensor([padto(b["ramp"], 0.0) for b in batch], dtype=torch.float)
        sched = torch.tensor([padto(b["sched"], 0.0) for b in batch], dtype=torch.float)
        attn = (input_ids != pad).long()
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels,
                "pre_mask": pre_mask, "post_mask": post_mask, "ramp": ramp, "sched": sched}

    m_target, lam, lam_bt = args.target_m, args.lambda_aux, args.lambda_bt
    proj_mode, target_shape, steer_alpha = args.proj_mode, args.target_shape, args.steer_alpha
    post_w = args.post_bend_lm_weight                                    # SOFT-trunc LM weight on post-B_end think

    class RepTargetTrainer(Trainer):
        _step = 0
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs["labels"]
            pre_mask = inputs.pop("pre_mask")
            post_mask = inputs.pop("post_mask")
            ramp = inputs.pop("ramp")
            sched = inputs.pop("sched")
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        output_hidden_states=True, use_cache=False)
            # --- LM loss (completion-only via -100 in labels), SOFT-truncated post-B_end ---
            # Manual per-token CE so we can down-weight post-B_end THINK tokens by post_w. CAUSAL SHIFT: logits at
            # position i predict token i+1, so slbl = labels[...,1:] is the token being PREDICTED; the weight for
            # that term must use post_mask at the SAME shifted position (post_mask[...,1:]). Reduction = sum(w*ce)
            # over supervised / COUNT of supervised (count is weight-independent) -> with post_w=1.0 every
            # supervised weight is 1.0 and this equals CrossEntropyLoss(mean) byte-for-byte.
            logits = out.logits
            sl = logits[..., :-1, :].contiguous()
            slbl = labels[..., 1:].contiguous()
            slpost = post_mask[..., 1:].contiguous()                          # shift post_mask to match slbl
            supervised = (slbl != -100).float()                               # [B,S-1], 1 on non-ignored labels
            tok_w = torch.where(slpost > 0, torch.full_like(supervised, post_w),
                                torch.ones_like(supervised)) * supervised     # post_w on post-B_end think, else 1
            if post_w == 1.0:                                                 # fast path: no post-B_end down-weighting
                lm = CrossEntropyLoss()(sl.view(-1, sl.size(-1)), slbl.view(-1))   # ignore_index=-100 default
            else:
                ce = Fn.cross_entropy(sl.view(-1, sl.size(-1)), slbl.view(-1),
                                      reduction="none").view_as(supervised)   # [B,S-1]; junk where -100 (masked out)
                ce = torch.where(supervised > 0, ce, torch.zeros_like(ce))    # zero the -100 positions before weighting
                lm = (tok_w * ce).sum() / supervised.sum().clamp_min(1.0)     # denom = fixed supervised count
            # --- representation target at layer L ---
            h = out.hidden_states[hs_index].float()                            # [B,S,hidden]
            if target_shape == "recon":                                       # regress FULL vector to steered activation
                proj = (h * unit_axis).sum(-1) / mean_norm                     # raw projfrac (readout only)
                with torch.no_grad():                                          # base (adapter-off) L18 = fixed natural target
                    with self.model.disable_adapter():                        # LoRA is only on 0..L -> true base here
                        ob = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                   output_hidden_states=True, use_cache=False)
                    h_base = ob.hidden_states[hs_index].float(); del ob        # [B,S,hidden], no graph
                steer_mag = (steer_alpha / 100.0) * mean_norm                 # matches steering (alpha/100)*mean_norm
                target_h = h_base + sched.unsqueeze(-1) * (steer_mag * unit_axis)
                diff2 = ((h - target_h) ** 2).sum(-1)                         # [B,S] squared L2 per token
                think = (pre_mask + post_mask).clamp(0.0, 1.0)
                aux = ((diff2 / (steer_mag ** 2 + 1e-8)) * think).sum() / think.sum().clamp_min(1.0)
            else:
                if proj_mode == "raw":                                        # signed MAGNITUDE along axis,
                    proj = (h * unit_axis).sum(-1) / mean_norm                 # normalized -> steering-alpha/100 units
                else:
                    hn = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    proj = (hn * unit_axis).sum(-1)                            # [B,S] cosine sim
                if target_shape == "ramp":                                    # two-sided track of a -m..+m schedule
                    think = (pre_mask + post_mask).clamp(0.0, 1.0)
                    aux = (Fn.smooth_l1_loss(proj, ramp * m_target, reduction="none") * think).sum() \
                        / think.sum().clamp_min(1.0)
                else:                                                         # one-sided hinge: up post, down pre
                    aux_post = (Fn.relu(m_target - proj) * post_mask).sum() / post_mask.sum().clamp_min(1.0)
                    aux_pre = (Fn.relu(m_target + proj) * pre_mask).sum() / pre_mask.sum().clamp_min(1.0)
                    aux = aux_post + aux_pre
            if lam_bt > 0 and "bt_mask" in inputs:                             # optional backtrack-down term
                bt = inputs["bt_mask"]
                aux = aux + lam_bt * (Fn.relu(m_target + proj) * bt).sum() / bt.sum().clamp_min(1.0)
            loss = lm + lam * aux
            if RepTargetTrainer._step % 5 == 0:
                with torch.no_grad():
                    pj_post = (proj * post_mask).sum() / post_mask.sum().clamp_min(1.0)
                    pj_pre = (proj * pre_mask).sum() / pre_mask.sum().clamp_min(1.0)
                    # shifted (LM-aligned) supervised THINK-token counts for the soft-trunc weighting
                    slpre = pre_mask[..., 1:]
                    n_post_w = float((slpost * supervised).sum())             # post-B_end think tokens down-weighted
                    n_pre_lm = float((slpre * supervised).sum())              # pre-B_end think tokens at full weight
                tag = "projfrac" if (proj_mode == "raw" or target_shape == "recon") else "proj"
                extra = f"steer_a={steer_alpha}" if target_shape == "recon" else f"m={m_target}"
                print(f"  [step {RepTargetTrainer._step}] lm={lm.item():.3f} aux={aux.item():.4f} "
                      f"{tag}_post={pj_post.item():+.3f} {tag}_pre={pj_pre.item():+.3f} "
                      f"softLMw={post_w:g} lm_toks(post/pre-B_end think)={int(n_post_w)}/{int(n_pre_lm)} "
                      f"({extra}, {proj_mode}/{target_shape})", flush=True)
            RepTargetTrainer._step += 1
            return (loss, out) if return_outputs else loss

    cfg = TrainingArguments(
        output_dir=str(out_dir / "trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bsz, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_ratio=0.1, lr_scheduler_type="cosine",
        logging_steps=2, save_strategy="steps", save_steps=50, save_total_limit=2,
        bf16=True, gradient_checkpointing=False,          # OFF: keep output_hidden_states grad clean (small set)
        seed=args.seed, report_to="none", remove_unused_columns=False, label_names=["labels"])

    trainer = RepTargetTrainer(model=model, args=cfg, train_dataset=ds,
                               data_collator=collate, processing_class=tok)
    from transformers.trainer_utils import get_last_checkpoint
    resume = get_last_checkpoint(cfg.output_dir) if os.path.isdir(cfg.output_dir) else None
    print(f"=== training ({'RESUME ' + resume if resume else 'fresh'}) ===")
    t0 = time.time()
    res = trainer.train(resume_from_checkpoint=resume)
    print(f"training done in {(time.time()-t0)/60:.1f} min; final loss {res.training_loss:.4f}")

    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    print(f"adapter -> {adapter_dir}")
    print(f"=== DONE: eval with run_eval.py --adapter-path {adapter_dir} "
          f"--benchmark deepscaler --filter-json overfitN.filter.json (RUN_SCAN=0, @16k) ===")


if __name__ == "__main__":
    main()
