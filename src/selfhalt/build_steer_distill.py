#!/usr/bin/env python
"""Turn steered generations into a halt-SFT dataset (steering-distillation).

Reads steer_scan records that carry the raw completion (run steer_scan with --save-completions), keeps only
the ones where steering induced a GOOD stop - math-verified **correct**, **terminated** (closed </think>, not
a cap-hit), and has a boxed answer - and writes them as `train_sft.py`-ready 'halt' rows. For each
problem we keep the K *shortest* correct stops (the most compressed wins). No hard truncation: the target is
a self-consistent terse trajectory the model actually produced under the causal knob.

The assistant content is normalized to start with `<think>` (steer_scan's completion begins after the gen
prompt's `<think>\\n`); train_sft's to_text strips that leading tag and re-adds it via the chat template, so
this preserves the reasoning + the FORMAT-CHECK (exactly one <think>, one </think>). User wrapper =
USER_PROMPT_TEMPLATE (train/eval parity - steer_scan was run with --user-template eval).

  python build_steer_distill.py --steer-dir /vol/value_axis \
      --steer-stem steer_math_lockon_L18_uniform --out /vol/value_axis/distill_uniform.jsonl
"""
from __future__ import annotations
import argparse, glob, json, os, sys
from collections import defaultdict
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import rewards as R  # noqa: F401  (kept for parity / future re-verify hooks)

MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")

USER_PROMPT_TEMPLATE = (   # matches run_eval.py + build_halt_sft.py (train/eval parity)
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)


def normalize_assistant(completion: str) -> str | None:
    """steer_scan completion starts after the prompt's '<think>\\n'. Re-add the opening tag so the assistant
    body is a well-formed <think>...</think>...answer. Return None if it isn't a real closed stop."""
    body = completion.strip()
    if "</think>" not in body:
        return None
    if not body.startswith("<think>"):
        body = "<think>\n" + body
    if body.count("<think>") != 1:
        return None
    return body


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steer-dir", required=True, help="dir with the steer_scan output (with --save-completions)")
    ap.add_argument("--steer-stem", required=True, help="output stem, e.g. steer_math_lockon_L18_uniform")
    ap.add_argument("--out", required=True, help="output halt-SFT jsonl (feed to train_sft via modal_app.py::train_sft)")
    ap.add_argument("--max-per-problem", type=int, default=4, help="keep the K shortest correct stops per problem")
    ap.add_argument("--anchors-jsonl", default=None,
                    help="optional: full-trace rows (e.g. overfitN_reptarget.jsonl) to append as kind:anchor "
                         "('when NOT to stop'); off for the clean overfit floor")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.steer_dir) / f"{args.steer_stem}.shard*.jsonl"))) or \
            ([str(Path(args.steer_dir) / f"{args.steer_stem}.jsonl")]
             if (Path(args.steer_dir) / f"{args.steer_stem}.jsonl").exists() else [])
    if not files:
        raise SystemExit(f"no {args.steer_stem}.shard*.jsonl / .jsonl in {args.steer_dir}")
    recs = [json.loads(l) for f in files for l in open(f)]
    print(f"[build_steer_distill] {len(recs)} steered records from {len(files)} file(s)")
    if recs and "completion" not in recs[0]:
        raise SystemExit("records have no 'completion' - re-run steer_scan with --save-completions")

    # keep the GOOD stops, group by problem
    by_prob = defaultdict(list)
    n_kept = n_wrong = n_nostop = 0
    for r in recs:
        if not r.get("correct"):
            n_wrong += 1; continue
        if not r.get("terminated") or not r.get("answered_boxed"):
            n_nostop += 1; continue
        body = normalize_assistant(r.get("completion", ""))
        if body is None:
            n_nostop += 1; continue
        by_prob[r["test_idx"]].append({"think_tokens": r.get("think_tokens", 1 << 30), "assistant": body,
                                        "problem_text": r.get("problem_text"), "alpha": r.get("alpha")})
        n_kept += 1

    rows, kept_alpha = [], defaultdict(int)
    for tid, cs in by_prob.items():
        cs.sort(key=lambda c: c["think_tokens"])            # shortest correct stops first
        for c in cs[:args.max_per_problem]:
            if c["problem_text"] is None:
                continue
            rows.append({"kind": "halt", "test_idx": tid, "alpha": c["alpha"],
                         "messages": [{"role": "user",
                                       "content": USER_PROMPT_TEMPLATE.format(problem_text=c["problem_text"])},
                                      {"role": "assistant", "content": c["assistant"]}]})
            kept_alpha[c["alpha"]] += 1

    n_anchor = 0
    if args.anchors_jsonl and Path(args.anchors_jsonl).exists():
        for l in open(args.anchors_jsonl):
            a = json.loads(l)
            rows.append({"kind": "anchor", "test_idx": a.get("test_idx"), "messages": a["messages"]})
            n_anchor += 1

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    print(f"\n================ STEER-DISTILL DATASET ================")
    print(f"kept good stops={n_kept}  (dropped wrong={n_wrong}, no-stop/no-box={n_nostop})")
    print(f"problems covered={len(by_prob)}  halt rows={len(rows) - n_anchor}  anchor rows={n_anchor}  -> {out}")
    print(f"halt rows by alpha: {dict(sorted(kept_alpha.items()))}")
    if rows:
        halt = [r for r in rows if r["kind"] == "halt"]
        # crude think-length of kept targets (chars as a cheap proxy; the SFT trainer tokenizes precisely)
        lens = sorted(len(r["messages"][1]["content"]) for r in halt)
        if lens:
            print(f"kept assistant length (chars): median={lens[len(lens)//2]}  min={lens[0]}  max={lens[-1]}")
    if len(by_prob) == 0:
        print("WARNING: 0 problems yielded a correct terminated stop - raise --n-samples or lower alpha "
              "(steering too hard -> all wrong) / check the axis+layer.")


if __name__ == "__main__":
    main()
