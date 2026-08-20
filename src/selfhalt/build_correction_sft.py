#!/usr/bin/env python
"""Build the SURGICAL correction-SFT dataset (the "learn to stop" shot).

Reads <in-dir>/probe_results.jsonl + <in-dir>/sat_scan.jsonl, joins by
(test_idx, sample_idx), re-grades with wrapped-gold math_verify, and emits SFT
examples whose ASSISTANT target teaches "stop at saturation and commit" - built by
EDITING the model's own rollouts, so the lesson is surgical (same reasoning prefix,
corrected ending) rather than a diffuse whole-essay preference.

The dataset is deliberately BALANCED for *adaptive* stopping (not blanket shortening,
which is how truncation-SFT usually tanks accuracy):

  talkout       (saturated, WRONG-final)        -> TRUNCATE at saturation + commit gold
                                                   == recovery: "you had it, write it down"
  ramble        (saturated, correct, long tail) -> TRUNCATE at saturation + commit gold
                                                   == compression on already-right answers
  committed     (saturated, correct, short tail)-> KEEP AS-IS (positive: good short behavior)
  hard          (NOT saturated, correct-final)  -> KEEP FULL completion
                                                   == CRITICAL: teaches "stay long when you
                                                      don't saturate" so the model learns to
                                                      adapt, not just shorten everything
  genuine-fail  (wrong, never saturated)         -> skip (no good target)

Output: <out> JSONL of {messages:[user,assistant], kind, ...} consumed by
train_sft.py (messages -> chat template -> completion-only loss). Prints
per-category counts so we can rebalance. Pure-CPU.
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import rewards as R   # split_think, split_thinking_into_chunks, is_correct_mathverify

USER_PROMPT_TEMPLATE = (   # matches run_eval.py (train/eval parity)
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)
ASSISTANT_TRUNC = (        # matches the SFT trainer's ASSISTANT_TEMPLATE
    "<think>\n{thinking}\n</think>\n\n"
    "**Final answer:** $\\boxed{{{gt_answer}}}$"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="dir with probe_results.jsonl + sat_scan.jsonl")
    ap.add_argument("--out", required=True, help="output sft_corrections.jsonl")
    ap.add_argument("--ramble-margin", type=int, default=512,
                    help="min post-sat tail (tokens) for a correct rollout to count as 'ramble' (truncate it)")
    ap.add_argument("--max-per-problem", type=int, default=2, help="cap SFT rows per problem (anti-domination)")
    ap.add_argument("--keep-committed", action="store_true",
                    help="also include already-short committed-correct rollouts as-is (positive examples)")
    ap.add_argument("--hard-cap", type=int, default=2000,
                    help="cap on KEEP-FULL hard (unsaturated-correct) examples - the adaptivity anchor; "
                         "keep enough that the model doesn't learn to truncate everything")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    probe_f, scan_f = in_dir / "probe_results.jsonl", in_dir / "sat_scan.jsonl"
    for f in (probe_f, scan_f):
        if not f.exists():
            raise SystemExit(f"missing {f}")

    sat = {}
    for line in scan_f.open():
        s = json.loads(line)
        sat[(s.get("test_idx"), s.get("sample_idx"))] = s

    def truncated_assistant(completion, sc, gt):
        thinking, _ = R.split_think(completion)
        chunks = R.split_thinking_into_chunks(thinking)
        if sc is None or sc < 0 or sc + 1 > len(chunks):
            return None
        trunc = " ".join(chunks[:sc + 1]).strip()
        if not trunc:
            return None
        return ASSISTANT_TRUNC.format(thinking=trunc, gt_answer=gt)

    rows_out, stat, per_problem, n_hard = [], defaultdict(int), defaultdict(int), 0
    n_probe = n_joined = 0
    for line in probe_f.open():
        n_probe += 1
        r = json.loads(line)
        s = sat.get((r.get("test_idx"), r.get("sample_idx")))
        if s is None:
            continue
        n_joined += 1
        comp, gt, tid = r.get("completion"), r.get("gt_answer"), r.get("test_idx")
        ptext = r.get("problem_text")
        if comp is None or gt is None or ptext is None:
            continue
        if per_problem[tid] >= args.max_per_problem:
            continue
        c = R.is_correct_mathverify(comp, gt)
        saturated = bool(s.get("rollout_saturated"))
        s_live, sc = s.get("s_live_token"), s.get("s_live_chunk")
        L = r.get("tokens_total") or s.get("L_total")
        tail = (L - s_live) if (saturated and s_live is not None and L is not None) else None

        kind = assistant = None
        if saturated and not c:                                   # talk-out -> recover
            assistant, kind = truncated_assistant(comp, sc, gt), "talkout"
        elif saturated and c and tail is not None and tail >= args.ramble_margin:  # ramble -> compress
            assistant, kind = truncated_assistant(comp, sc, gt), "ramble"
        elif saturated and c and args.keep_committed:             # already good -> keep
            assistant, kind = comp, "committed"
        elif (not saturated) and c and n_hard < args.hard_cap:    # hard -> keep FULL (adaptivity)
            assistant, kind = comp, "hard"; n_hard += 1
        if assistant is None:
            stat["skipped"] += 1
            continue

        rows_out.append({
            "kind": kind, "test_idx": tid, "sample_idx": r.get("sample_idx"),
            "messages": [
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(problem_text=ptext)},
                {"role": "assistant", "content": assistant},
            ],
        })
        stat[kind] += 1
        per_problem[tid] += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows_out))
    print("=== build_correction_sft ===")
    print(f"probe rows={n_probe}  joined={n_joined}  SFT examples={len(rows_out)}")
    print(f"by kind: talkout={stat['talkout']}  ramble={stat['ramble']}  "
          f"committed={stat['committed']}  hard(full)={stat['hard']}  skipped={stat['skipped']}")
    print(f"wrote -> {out}")
    if stat["talkout"] < 200:
        print(f"WARNING: only {stat['talkout']} talk-out (recovery) examples - the headline signal is thin.")
    if stat["hard"] == 0:
        print("WARNING: 0 hard/keep-full examples - model may learn to over-truncate; lower nothing, "
              "but expect an accuracy hit on hard problems.")


if __name__ == "__main__":
    main()
