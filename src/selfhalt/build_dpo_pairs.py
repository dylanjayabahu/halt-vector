#!/usr/bin/env python
"""Mine preference pairs from cached rollouts + saturation scan.

Reads <in-dir>/probe_results.jsonl (completions + correctness + token counts) and
<in-dir>/sat_scan.jsonl (rollout_saturated + s_live_token), joins by
(test_idx, sample_idx), groups by problem, and emits DPO/SimPO preference pairs
that target the talk-out pool a flat `len` penalty (and correctness-gated
sat_live_clip) structurally cannot reach.

Per problem, classify each of its k rollouts (correctness RE-GRADED here with the
fixed wrapped-gold math_verify grader, matching analyze_saturation_scan.py - the
stored `correct` is the buggy full-completion grade):

  committed-correct : correct AND saturated (had it, kept it)          -> chosen pool
  talk-out          : wrong   AND saturated (had it, talked itself out) -> PRIMARY rejected
  rambled-correct   : correct AND saturated, long post-sat tail         -> secondary rejected
  genuine-fail      : wrong AND never saturated (never had it)          -> unused (not recoverable)

chosen  = committed-correct rollout with the SHORTEST post-saturation tail (most
          committed; tie-break shortest total length, then lowest sample_idx).
pairs   = (chosen, talk-out)         -- the prize: correct-commit >- talked-out-wrong
          (chosen, rambled-correct)  -- compression: short-correct >- long-correct
                                         only when the ramble is >= --ramble-margin
                                         tokens longer than chosen (avoids noise pairs).

Output: <out> JSONL of {prompt, chosen, rejected, test_idx, kind, ...} where prompt
is the EVAL-time chat template (train/eval parity with run_eval.py), chosen and
rejected are the model's own full completions. Prints yield + length stats.

Pure-CPU (no GPU): run as a Modal CPU job (modal_app.py::build_dpo_pairs) so it can read the
volume; iterate the knobs cheaply without re-running the GPU scan.
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import rewards as R   # is_correct_mathverify (wrapped-gold)

import os; MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
USER_PROMPT_TEMPLATE = (   # MUST match run_eval.py for train/eval parity
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="dir with probe_results.jsonl + sat_scan.jsonl")
    ap.add_argument("--out", required=True, help="output dpo_pairs.jsonl")
    ap.add_argument("--ramble-margin", type=int, default=512,
                    help="min tokens a rambled-correct must exceed the chosen's length by "
                         "to be used as a (compression) rejected; 0 disables ramble pairs")
    ap.add_argument("--max-pairs-per-problem", type=int, default=2,
                    help="cap pairs/problem so easy problems don't dominate (talk-out preferred)")
    ap.add_argument("--no-ramble", action="store_true", help="talk-out pairs only (no compression pairs)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    probe_f = in_dir / "probe_results.jsonl"
    scan_f = in_dir / "sat_scan.jsonl"
    for f in (probe_f, scan_f):
        if not f.exists():
            raise SystemExit(f"missing {f}")

    # sat scan: (test_idx, sample_idx) -> {saturated, s_live_token, L_total}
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

    # join + classify, grouped by problem
    groups = defaultdict(list)   # test_idx -> list of rollout dicts
    n_probe = n_joined = 0
    for line in probe_f.open():
        n_probe += 1
        r = json.loads(line)
        key = (r.get("test_idx"), r.get("sample_idx"))
        s = sat.get(key)
        if s is None:
            continue
        n_joined += 1
        comp, gt = r.get("completion"), r.get("gt_answer")
        if comp is None or gt is None:
            continue
        c = R.is_correct_mathverify(comp, gt)
        saturated = bool(s.get("rollout_saturated"))
        s_live = s.get("s_live_token")
        L = r.get("tokens_total") or s.get("L_total")
        tail = (L - s_live) if (saturated and s_live is not None and L is not None) else None
        groups[r["test_idx"]].append({
            "sample_idx": r.get("sample_idx"), "problem_text": r.get("problem_text"),
            "completion": comp, "correct": c, "saturated": saturated,
            "s_live": s_live, "L": L, "tail": tail,
        })

    # mine pairs
    pairs = []
    stat = defaultdict(int)
    for tid, rolls in groups.items():
        committed = [x for x in rolls if x["correct"] and x["saturated"] and x["tail"] is not None]
        talkout = [x for x in rolls if (not x["correct"]) and x["saturated"]]
        if not committed:
            stat["problems_no_chosen"] += 1
            continue
        stat["problems_with_chosen"] += 1
        chosen = min(committed, key=lambda x: (x["tail"], x["L"] if x["L"] is not None else 1e9, x["sample_idx"]))
        prompt = build_prompt(chosen["problem_text"])
        emitted = 0

        # PRIMARY: talk-out recovery (correct-commit >- talked-out-wrong)
        for t in sorted(talkout, key=lambda x: (-(x["L"] or 0), x["sample_idx"])):
            if emitted >= args.max_pairs_per_problem:
                break
            if t["completion"] == chosen["completion"]:
                continue
            pairs.append({"prompt": prompt, "chosen": chosen["completion"], "rejected": t["completion"],
                          "test_idx": tid, "kind": "talkout",
                          "chosen_L": chosen["L"], "rejected_L": t["L"]})
            emitted += 1; stat["pairs_talkout"] += 1

        # SECONDARY: compression (short-correct >- long-correct), if room and enabled
        if not args.no_ramble and emitted < args.max_pairs_per_problem and args.ramble_margin > 0:
            rambles = [x for x in committed
                       if x is not chosen and x["L"] is not None and chosen["L"] is not None
                       and x["L"] - chosen["L"] >= args.ramble_margin]
            if rambles:
                rej = max(rambles, key=lambda x: (x["L"], x["sample_idx"]))
                if rej["completion"] != chosen["completion"]:
                    pairs.append({"prompt": prompt, "chosen": chosen["completion"], "rejected": rej["completion"],
                                  "test_idx": tid, "kind": "ramble",
                                  "chosen_L": chosen["L"], "rejected_L": rej["L"]})
                    stat["pairs_ramble"] += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p) + "\n" for p in pairs))

    # yield + sanity stats
    def _mean(xs): xs = [x for x in xs if x is not None]; return (sum(xs) / len(xs)) if xs else float("nan")
    ch_L = _mean([p["chosen_L"] for p in pairs])
    rj_L = _mean([p["rejected_L"] for p in pairs])
    print(f"=== build_dpo_pairs ===")
    print(f"probe rows={n_probe}  joined w/ scan={n_joined}  problems={len(groups)}")
    print(f"problems with a chosen (committed-correct)={stat['problems_with_chosen']}  "
          f"without={stat['problems_no_chosen']}")
    print(f"pairs: total={len(pairs)}  talkout={stat['pairs_talkout']}  ramble={stat['pairs_ramble']}")
    print(f"mean length  chosen={ch_L:.0f}  rejected={rj_L:.0f}  (rejected−chosen={rj_L-ch_L:.0f})")
    print(f"wrote -> {out}")
    if len(pairs) < 200:
        print("WARNING: <200 pairs - preference training will be underpowered; consider "
              "--ramble-margin lower, --max-pairs-per-problem higher, or a larger rollout pool.")


if __name__ == "__main__":
    main()
