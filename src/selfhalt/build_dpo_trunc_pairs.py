#!/usr/bin/env python
"""A/B probe: saturation-truncation vs flat-length-truncation SimPO pairs.

Tests the project's core thesis inside the GOOD optimizer (SimPO/preference), which is
the one regime that actually compresses this model - directly answering "is a
saturation-aware preference signal any better than a flat length one?"

Both modes build a CLEAN minimal pair: chosen and rejected are the SAME rollout's
reasoning, both closed with the GOLD answer, differing in ONE thing - where the
think-block is cut:

  --mode sat   chosen = reasoning cut at the rollout's SATURATION chunk (s_live_chunk)
               -> "stop when you're confident"             (the clever, adaptive signal)
  --mode flat  chosen = reasoning cut at a FIXED chunk budget (--flat-chunks)
               -> "stop at a fixed length"                 (the pure-length control)

  rejected (both modes) = the SAME rollout's FULL reasoning + gold box.

So chosen >- rejected is a pure "shorter is better" preference, and the ONLY
difference between sat and flat is the CUT LOCATION (adaptive vs fixed). Run sat
first; it prints the median s_live_chunk - pass that as flat's --flat-chunks for a
length-matched control. If sat-trained compresses at higher accuracy than
flat-trained, the confidence signal genuinely helps (thesis alive); if they tie,
saturation adds nothing even here (clean negative).

Pool = saturated rollouts (correct OR talk-out) with a real tail to trim
(>= --ramble-margin tokens past saturation). Boxing gold makes the talk-out cases a
recovery signal and the correct cases a compression signal; both are valid chosens.
Prompt = eval-time chat template (train/eval parity). Pure-CPU.
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import rewards as R   # split_think, split_thinking_into_chunks, is_correct_mathverify

import os; MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
USER_PROMPT_TEMPLATE = (   # MUST match run_eval.py for train/eval parity
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)
ASSISTANT_TMPL = (         # matches build_correction_sft.py ASSISTANT_TRUNC
    "<think>\n{thinking}\n</think>\n\n"
    "**Final answer:** $\\boxed{{{gt_answer}}}$"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="dir with probe_results.jsonl + sat_scan.jsonl")
    ap.add_argument("--out", required=True, help="output pairs jsonl")
    ap.add_argument("--mode", required=True, choices=("sat", "flat"))
    ap.add_argument("--flat-chunks", type=int, default=None,
                    help="[flat mode] fixed chunk budget to cut at (use sat mode's printed median)")
    ap.add_argument("--ramble-margin", type=int, default=512,
                    help="min tokens past saturation a rollout must have (real tail to trim)")
    ap.add_argument("--max-pairs-per-problem", type=int, default=2, help="anti-domination cap")
    args = ap.parse_args()
    if args.mode == "flat" and args.flat_chunks is None:
        raise SystemExit("--mode flat requires --flat-chunks N (use the median s_live_chunk sat mode prints)")

    in_dir = Path(args.in_dir)
    probe_f, scan_f = in_dir / "probe_results.jsonl", in_dir / "sat_scan.jsonl"
    for f in (probe_f, scan_f):
        if not f.exists():
            raise SystemExit(f"missing {f}")

    sat = {}
    for line in scan_f.open():
        s = json.loads(line)
        sat[(s.get("test_idx"), s.get("sample_idx"))] = s

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def build_prompt(ptext):
        return tok.apply_chat_template(
            [{"role": "user", "content": USER_PROMPT_TEMPLATE.format(problem_text=ptext)}],
            tokenize=False, add_generation_prompt=True)

    def assistant(chunks, cut, gt):
        """think-block of chunks[:cut+1] + gold box; None if degenerate."""
        if cut < 0 or cut + 1 > len(chunks):
            return None
        body = " ".join(chunks[:cut + 1]).strip()
        if not body:
            return None
        return ASSISTANT_TMPL.format(thinking=body, gt_answer=gt)

    pairs, stat, per_problem, sc_used = [], defaultdict(int), defaultdict(int), []
    n_probe = n_joined = 0
    for line in probe_f.open():
        n_probe += 1
        r = json.loads(line)
        s = sat.get((r.get("test_idx"), r.get("sample_idx")))
        if s is None:
            continue
        n_joined += 1
        comp, gt, tid, ptext = r.get("completion"), r.get("gt_answer"), r.get("test_idx"), r.get("problem_text")
        if comp is None or gt is None or ptext is None:
            continue
        if per_problem[tid] >= args.max_pairs_per_problem:
            continue
        saturated = bool(s.get("rollout_saturated"))
        sc, s_live = s.get("s_live_chunk"), s.get("s_live_token")
        L = r.get("tokens_total") or s.get("L_total")
        if not saturated or sc is None or s_live is None or L is None:
            stat["skip_unsat"] += 1
            continue
        tail = L - s_live
        if tail < args.ramble_margin:          # no real tail to trim -> chosen ~ rejected
            stat["skip_no_tail"] += 1
            continue

        thinking, _ = R.split_think(comp)
        chunks = R.split_thinking_into_chunks(thinking)
        n_chunks = len(chunks)
        cut = sc if args.mode == "sat" else min(args.flat_chunks, n_chunks - 1)
        if cut >= n_chunks - 1:                # cut would keep ~all chunks -> no compression
            stat["skip_cut_too_late"] += 1
            continue

        chosen = assistant(chunks, cut, gt)
        rejected = assistant(chunks, n_chunks - 1, gt)   # FULL reasoning + gold box
        if chosen is None or rejected is None or chosen == rejected:
            stat["skip_degenerate"] += 1
            continue

        kind = "talkout" if not R.is_correct_mathverify(comp, gt) else "ramble"
        pairs.append({"prompt": build_prompt(ptext), "chosen": chosen, "rejected": rejected,
                      "test_idx": tid, "kind": kind, "cut_chunk": cut,
                      "sat_chunk": sc, "n_chunks": n_chunks})
        per_problem[tid] += 1
        sc_used.append(sc)
        stat[f"pairs_{kind}"] += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p) + "\n" for p in pairs))

    print("=== build_dpo_trunc_pairs ===")
    print(f"mode={args.mode}" + (f" flat_chunks={args.flat_chunks}" if args.mode == "flat" else ""))
    print(f"probe rows={n_probe}  joined w/ scan={n_joined}")
    print(f"pairs: total={len(pairs)}  talkout={stat['pairs_talkout']}  ramble={stat['pairs_ramble']}")
    print(f"skips: unsat/no-sc={stat['skip_unsat']}  no-tail={stat['skip_no_tail']}  "
          f"cut-too-late={stat['skip_cut_too_late']}  degenerate={stat['skip_degenerate']}")
    if sc_used:
        cut_used = [p["cut_chunk"] for p in pairs]
        print(f"saturation chunk (s_live_chunk): median={median(sc_used):.1f}  "
              f"min={min(sc_used)}  max={max(sc_used)}")
        print(f"ACTUAL cut chunk used: median={median(cut_used):.1f}  "
              f"(mode={args.mode})  -> use this median as --flat-chunks for the matched control")
        if args.mode == "sat":   # machine-readable: feeds flat mode's --flat-chunks for length match
            print(f"FLAT_CHUNKS_HINT={round(median(cut_used))}")
    print(f"wrote -> {out}")
    if len(pairs) < 200:
        print("WARNING: <200 pairs - preference training underpowered; lower --ramble-margin "
              "or raise --max-pairs-per-problem.")


if __name__ == "__main__":
    main()
