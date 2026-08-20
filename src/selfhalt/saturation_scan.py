#!/usr/bin/env python
"""Uncapped early-exit saturation scan.

For every cached rollout in <in-dir>/probe_results.jsonl: scan thinking chunks
computing P(gt) (one forward/chunk via SaturationScorer._score_one_state) and
STOP at the first chunk with P(gt) >= tau. Uncapped by default (max_chunks huge)
so a rollout flagged unsaturated was genuinely fully scanned rather than cut off at
a chunk cap. Emits one record/rollout to <out-dir>/sat_scan.jsonl.

Correctness is NOT graded here - join locally with probe_results.jsonl under the
fixed wrapped-gold grader via ../analyze_saturation_scan.py.

Usage (pod):
  python saturation_scan.py --in-dir /vol/amc_base_mnt16384 \
      --out-dir /vol/amc_base_mnt16384
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))          # self-contained src/selfhalt dir on path
import rewards as R                           # vendored from ../rewards.py (Modal side frozen)

import os; MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
DEFAULT_TAU = 0.9


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="dir with probe_results.jsonl")
    ap.add_argument("--out-dir", default=None, help="dir for sat_scan.jsonl (default = in-dir)")
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--max-chunks", type=int, default=10_000, help="cap (default = uncapped)")
    # Data-parallel sharding: launch one process per GPU (CUDA_VISIBLE_DEVICES=i)
    # with --shard-id i --num-shards N; each handles rollouts where idx%N==i and
    # writes sat_scan.shard{i}.jsonl. The scan is the pipeline bottleneck and is
    # embarrassingly parallel across rollouts, so this ~N x's it. Concatenate the
    # shards into sat_scan.jsonl afterward (the job YAML does this).
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    args = ap.parse_args()
    if not (0 <= args.shard_id < args.num_shards):
        raise SystemExit(f"--shard-id {args.shard_id} out of range for --num-shards {args.num_shards}")

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    f = in_dir / "probe_results.jsonl"
    if not f.exists():
        raise SystemExit(f"no probe_results.jsonl in {in_dir}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    scorer = R.SaturationScorer(model, tok, tau=args.tau)
    print(f"model loaded in {time.time()-t0:.0f}s; tau={args.tau}, max_chunks={args.max_chunks}")

    def n_tok(s):
        return len(tok.encode(s, add_special_tokens=False))

    rows = [json.loads(l) for l in f.open()]
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_id]
        print(f"shard {args.shard_id}/{args.num_shards}: {len(rows)} rollouts from {f}")
    else:
        print(f"{len(rows)} rollouts from {f}")
    recs = []
    t_score = time.time()
    for i, r in enumerate(rows):
        comp = r.get("completion")
        gt = r.get("gt_answer")
        ptext = r.get("problem_text")   # run_eval carries this for exactly this purpose
        if comp is None or gt is None or ptext is None:
            continue
        thinking, _ = R.split_think(comp)
        chunks = R.split_thinking_into_chunks(thinking)
        if not chunks:
            continue
        chat_prefix = scorer._build_chat_prefix(ptext)
        cap = min(len(chunks), args.max_chunks)
        running = ""
        s_live_chunk = s_live_token = None
        for k in range(cap):
            running = (running + " " + chunks[k]).strip() if running else chunks[k]
            p_gt = scorer._score_one_state(chat_prefix, running, str(gt))
            if p_gt == p_gt and p_gt >= args.tau:
                s_live_chunk, s_live_token = k, n_tok(running)
                break
        recs.append({
            "test_idx": r.get("test_idx"),
            "sample_idx": r.get("sample_idx"),
            "level": r.get("level"),
            "benchmark": r.get("benchmark"),
            "n_chunks": len(chunks),
            "scored_chunks": (s_live_chunk + 1) if s_live_chunk is not None else cap,
            "s_live_chunk": s_live_chunk,
            "s_live_token": s_live_token,
            "rollout_saturated": s_live_chunk is not None,
            "L_think": int(r.get("tokens_think") or n_tok(thinking)),
            "L_total": r.get("tokens_total"),
        })
        if (i + 1) % 100 == 0:
            n_sat = sum(x["rollout_saturated"] for x in recs)
            print(f"  scanned {i+1}/{len(rows)} ({time.time()-t_score:.0f}s, {n_sat}/{len(recs)} sat)")

    out_name = f"sat_scan.shard{args.shard_id}.jsonl" if args.num_shards > 1 else "sat_scan.jsonl"
    (out_dir / out_name).write_text("".join(json.dumps(x) + "\n" for x in recs))
    n_sat = sum(x["rollout_saturated"] for x in recs)
    fully = sum(1 for x in recs if not x["rollout_saturated"] and x["n_chunks"] <= x["scored_chunks"])
    print(f"wrote {len(recs)} rollout records -> {out_dir}/{out_name}")
    print(f"saturated {n_sat}/{len(recs)}; unsaturated-and-fully-scanned {fully}/{len(recs)}")


if __name__ == "__main__":
    main()
