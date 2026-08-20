#!/usr/bin/env python
"""Math eval (AMC / AIME / hard-MATH), a plain CLI wrapped for Modal by modal_app.py.

Writes probe_results.jsonl + probe_summary.json into --out-dir (modal_app.py maps
that to the persistent Modal volume). Row schema matches so
analyze_saturation_scan.py works unchanged.

Key properties:
  * pluggable benchmark loader (benchmarks): AMC / AIME / MATH-500 / DeepScaleR;
  * DIVERSE sampling by default (seed=None) - real n>1 diversity (a fixed seed
    with n>1 produces duplicate samples);
  * grader = math_verify on the wrapped gold answer, full-completion answer side;
    a secondary comparator is reported only for an agreement audit.

Usage (on the pod):
  python run_eval.py --benchmark amc --out-dir /vol/amc_base_mnt16384 \
      --max-new-tokens 16384 --n-samples 8
  # adapter eval: --adapter-path /vol/adapters/<run>/adapter
Quick local sanity (CPU, tiny): --limit 4 --no-vllm   (skips generation; checks load+grade plumbing)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))           # self-contained src/selfhalt dir on path
import rewards as R                            # vendored from ../rewards.py (Modal side frozen)
from benchmarks import load_benchmark

import os; MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
SEED = 17
USER_PROMPT_TEMPLATE = (
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)
BOXED_RE = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_boxed_raw(text):
    m = BOXED_RE.findall(text or "")
    return m[-1].strip() if m else None


def wrap_gold(gt):
    """Wrap gold as a math expression for math_verify.parse."""
    s = str(gt).strip()
    return s if (s.startswith("$") or s.startswith("\\boxed")) else f"${s}$"


def _normalize_math(s):
    if s is None:
        return None
    s = str(s).strip()
    s = re.sub(r"^\$|\$$", "", s)
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\\!|\\,|\\;|\\:|~", "", s)
    s = s.replace(" ", "")
    m = BOXED_RE.search(s)
    if m:
        s = m.group(1).strip()
    return s


def is_correct_legacy(pred_raw, gt):
    """Non-sympy comparator - audit only (undercounts equivalent forms)."""
    np_, gp_ = _normalize_math(pred_raw), _normalize_math(gt)
    if np_ is None or gp_ is None:
        return False
    if np_ == gp_:
        return True
    try:
        return float(np_) == float(gp_)
    except (TypeError, ValueError):
        return False


def make_grader():
    try:
        from math_verify import parse as mv_parse, verify as mv_verify
    except Exception as e:
        print(f"!! math_verify import FAILED ({e}) - accuracy WILL undercount")
        return None

    def is_correct_mv(pred_text, gt):
        if pred_text is None or gt is None:
            return False
        try:
            return bool(mv_verify(mv_parse(wrap_gold(gt)), mv_parse(str(pred_text))))
        except Exception:
            return False

    return is_correct_mv


def make_row(name, p, text, total_tokens, sample_idx, is_correct_mv, temp, n_samples):
    think_text, post_text = R.split_think(text)
    pred = extract_boxed_raw(text)
    c_mv = is_correct_mv(text, p["gt_answer"]) if is_correct_mv else False
    c_legacy = is_correct_legacy(pred, p["gt_answer"])
    return {
        "condition": name,
        "test_idx": p["source_idx"],
        "benchmark": p.get("benchmark"),
        "problem_text": p["problem_text"],   # carried so saturation_scan can rebuild the chat prefix
        "level": p.get("level"),
        "subject": p.get("subject"),
        "gt_answer": p["gt_answer"],
        "predicted": pred,
        "sample_idx": sample_idx,
        "completion": text,
        "correct": bool(c_mv if is_correct_mv else c_legacy),
        "correct_mathverify": bool(c_mv),
        "correct_legacy": bool(c_legacy),
        "tokens_total": int(total_tokens),
        "tokens_think": len(_tok_encode(think_text)),
        "tokens_post": len(_tok_encode(post_text)),
        "closed_think": ("</think>" in text),
        "temperature": temp,
        "n_samples": n_samples,
    }


_TOKENIZER = None


def _tok_encode(s):
    return _TOKENIZER.encode(s, add_special_tokens=False) if _TOKENIZER else []


def summarize(rows, conditions):
    import numpy as np
    import pandas as pd
    df = pd.DataFrame(rows)

    def block(sub):
        return {
            "n_problems": int(len(sub)),
            "accuracy": float(sub["correct"].mean()),
            "accuracy_legacy": float(sub["correct_legacy"].mean()),
            "comparator_agree": float((sub["correct_mathverify"] == sub["correct_legacy"]).mean()),
            "tokens_total_mean": float(sub["tokens_total"].mean()),
            "tokens_total_median": float(sub["tokens_total"].median()),
            "tokens_think_mean": float(sub["tokens_think"].mean()),
            "closed_think_frac": float(sub["closed_think"].mean()),
        }

    summary = {}
    for name in ("base",) + tuple(conditions):
        sub = df[df["condition"] == name]
        if len(sub) == 0:
            continue
        s = block(sub)
        # per-level (if the benchmark has levels)
        by_lvl = []
        for lvl, g in sub.groupby("level", dropna=False):
            by_lvl.append({
                "level": None if (lvl is None or (isinstance(lvl, float) and lvl != lvl)) else int(lvl),
                "n_problems": int(len(g)),
                "accuracy": float(g["correct"].mean()),
                "tokens_total_median": float(g["tokens_total"].median()),
                "tokens_think_median": float(g["tokens_think"].median()),
            })
        s["by_level"] = by_lvl
        summary[name] = s
        print(f"  {name:<28s} n={s['n_problems']:>4d}  acc={s['accuracy']:.3f} "
              f"(secondary {s['accuracy_legacy']:.3f}, agree {s['comparator_agree']:.3f})  "
              f"tok_mean={s['tokens_total_mean']:.0f}  tok_think={s['tokens_think_mean']:.0f}  "
              f"closed={s['closed_think_frac']:.2f}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, help="amc | aime24 | aime25 | math_hard | math500")
    ap.add_argument("--out-dir", required=True, help="dir to write probe_results.jsonl + probe_summary.json")
    ap.add_argument("--hf-id", default=None, help="override the dataset id for --benchmark")
    ap.add_argument("--split", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--tensor-parallel-size", type=int, default=1,
                    help="shard the model+KV cache across N GPUs. At 16k context "
                         "the eval is KV-cache-bound (few long seqs fit on 1 GPU), "
                         "so TP=4 ~quadruples concurrent sequences -> big speedup.")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--n-samples", type=int, default=8, help="avg@k; use >=16 for AIME (N=30)")
    ap.add_argument("--adapter-path", default="", help="local LoRA adapter dir; empty = base")
    ap.add_argument("--adapter-name", default="adapter")
    ap.add_argument("--diverse", action="store_true", default=True)
    ap.add_argument("--no-diverse", dest="diverse", action="store_false")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N problems")
    ap.add_argument("--filter-json", default=None,
                    help="JSON with kept_source_indices (e.g. filter_goldilocks.json) - in-distribution eval")
    ap.add_argument("--no-vllm", action="store_true", help="debug: skip generation (plumbing check)")
    args = ap.parse_args()

    global _TOKENIZER
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    problems, meta = load_benchmark(args.benchmark, hf_id=args.hf_id,
                                    split=args.split, limit=args.limit,
                                    filter_json=args.filter_json)
    print(f"benchmark={args.benchmark}  {meta}  -> {len(problems)} problems")

    from transformers import AutoTokenizer
    _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    if _TOKENIZER.pad_token is None:
        _TOKENIZER.pad_token = _TOKENIZER.eos_token
    is_correct_mv = make_grader()

    def build_prompt(ptext):
        return _TOKENIZER.apply_chat_template(
            [{"role": "user", "content": USER_PROMPT_TEMPLATE.format(problem_text=ptext)}],
            tokenize=False, add_generation_prompt=True)

    prompts = [build_prompt(p["problem_text"]) for p in problems]

    if args.no_vllm:
        print("--no-vllm: skipping generation (plumbing check only)")
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cond = "base"
    lora_req = None
    llm_kwargs = dict(
        model=MODEL_NAME,
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        max_model_len=max(4096, args.max_new_tokens + 1024),
        tensor_parallel_size=args.tensor_parallel_size,
        seed=SEED,
    )
    if args.adapter_path:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 16   # our LoRA r=16 (vLLM default is 16; explicit for safety)
        cond = Path(args.adapter_path).parent.name or "adapter"
        lora_req = LoRARequest(lora_name=args.adapter_name, lora_int_id=1,
                               lora_path=args.adapter_path)
    t0 = time.time()
    llm = LLM(**llm_kwargs)
    print(f"vLLM loaded in {time.time()-t0:.1f}s (max_new_tokens={args.max_new_tokens})")

    sampling = SamplingParams(
        temperature=args.temp,
        top_p=1.0 if args.temp == 0.0 else 0.95,
        max_tokens=args.max_new_tokens,
        n=args.n_samples,
        seed=(None if args.diverse else SEED),
        skip_special_tokens=False,
    )
    t_eval = time.time()
    outputs = llm.generate(prompts, sampling, lora_request=lora_req)
    rows = []
    for p, out in zip(problems, outputs):
        for si, sample in enumerate(out.outputs):
            rows.append(make_row(cond, p, sample.text, len(sample.token_ids),
                                 si, is_correct_mv, args.temp, args.n_samples))
    print(f"[{cond}] {len(rows)} rows ({len(problems)}x{args.n_samples})  "
          f"elapsed={time.time()-t_eval:.0f}s")

    (out_dir / "probe_results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    print("\n=== summary ===")
    summary = summarize(rows, (cond,) if cond != "base" else ())
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {len(rows)} rows -> {out_dir}/probe_results.jsonl + probe_summary.json")


if __name__ == "__main__":
    main()
