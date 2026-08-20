#!/usr/bin/env python
"""Build a GRPO difficulty filter from a base-model eval's probe_results.jsonl.

Per-problem pass rate = fraction of the k samples graded correct (math_verify).
Keep problems with STRICT pmin < pass_rate < pmax (default 0 < p < 1): the base
model gets them right at least once but not always. This guarantees every GRPO
group built from a kept problem has both a correct (R>0) and a wrong (R=0)
rollout -> reward_std > 0 -> nonzero advantage. Kills the dead-group failure
that flattened the sat_live_clip gradient at G=4.

Input  : probe_results.jsonl from run_eval.py (BENCHMARK=deepscaler, base).
Output : JSON {metadata, kept_source_indices, n_kept, n_total, pass_rate_histogram}.

Consume in training: train_grpo.py --filter-json <out>. The filter MUST be
built from the same benchmark/split the trainer loads (both use
benchmarks.load_benchmark("deepscaler", split="train")) so test_idx
(== source_idx) aligns exactly.

Usage:
  python build_difficulty_filter.py --in /vol/deepscaler_filter_k8/probe_results.jsonl \
      --out /vol/filters/deepscaler_k8.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_path", required=True, help="probe_results.jsonl")
    ap.add_argument("--out", required=True, help="filter JSON output path")
    ap.add_argument("--pmin", type=float, default=0.0, help="keep pass_rate STRICTLY > pmin")
    ap.add_argument("--pmax", type=float, default=1.0, help="keep pass_rate STRICTLY < pmax")
    ap.add_argument("--grade-field", default="correct_mathverify",
                    help="row field used as the correctness grade")
    args = ap.parse_args()

    # group correctness by problem (test_idx == source_idx)
    n_correct = defaultdict(int)
    n_total = defaultdict(int)
    benchmark = None
    for line in Path(args.in_path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        idx = int(r["test_idx"])
        n_total[idx] += 1
        if bool(r.get(args.grade_field, r.get("correct", False))):
            n_correct[idx] += 1
        benchmark = benchmark or r.get("benchmark")

    pass_rate = {i: n_correct[i] / n_total[i] for i in n_total}
    kept = sorted(i for i, p in pass_rate.items() if args.pmin < p < args.pmax)

    # histogram keyed by exact fraction (k/n) for sanity-reading the spread
    hist = defaultdict(int)
    for i, p in pass_rate.items():
        hist[f"{n_correct[i]}/{n_total[i]}"] += 1

    out = {
        "metadata": {
            "source": args.in_path,
            "benchmark": benchmark,
            "grade_field": args.grade_field,
            "pmin": args.pmin,
            "pmax": args.pmax,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "kept_source_indices": kept,
        "n_kept": len(kept),
        "n_total": len(pass_rate),
        "pass_rate_histogram": dict(sorted(hist.items())),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"kept {len(kept)}/{len(pass_rate)} problems "
          f"({args.pmin} < pass_rate < {args.pmax}) -> {args.out}")
    print(f"histogram: {out['pass_rate_histogram']}")


if __name__ == "__main__":
    main()
