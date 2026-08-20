#!/usr/bin/env python
"""Build the "halt-when-you-know" SFT dataset by truncating correct rollouts at the
FORCED-ANSWER point (B_end), NOT the raw saturation point (s_live).

Why the forced-answer point: the raw saturation crossing (s_live, P(gt)>=tau)
is a first-token artifact on the easy pool (fires ~56 think-tok / chunk ~7), so cutting there would
over-truncate ("stop ASAP"). The per-problem FORCED-ANSWER point `B_end` from budget_ref.json (earliest
prefix where FORCING the answer is math-verified CORRECT) is real reasoning (~2546 median on goldilocks,
~1572 on AMC), so cutting there + a safety margin, on the well-conditioned GOLDILOCKS pool, cannot teach
"stop before you can answer." We also keep full-length anchors (problems with no early forced point) so
the model learns *when not* to stop. (Motivation: outcome RL only tail-trims; demonstrate
the halt instead. The preflight gate follows the "preflight before paying for training" principle.)

Reads:  <in-dir>/probe_results.jsonl  (rollout text + correctness + tokens_think)
        <budget-json>                 ({tid: {B_start, B_end, pass_rate, n_correct, ...}})
        <filter-json>                 ({"kept_source_indices": [...]})  -- the goldilocks pool
Writes: <out>                         SFT jsonl {kind, test_idx, sample_idx, messages:[user,assistant]}
        <out>.summary.json            per-row stats arrays for the local preflight figure

Prints the PREFLIGHT report (the gate before any GPU training). Reuses rewards.py helpers +
the ASSISTANT_TRUNC template from build_correction_sft.py for train/eval parity. CPU-only (loads only
the tokenizer, no model weights).
"""
from __future__ import annotations
import argparse, json, os, sys, statistics as st
from collections import defaultdict
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import rewards as R   # split_think, split_thinking_into_chunks, n_tokens, is_correct_mathverify

MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")

USER_PROMPT_TEMPLATE = (   # matches run_eval.py + build_correction_sft.py (train/eval parity)
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)
ASSISTANT_TRUNC = (
    "<think>\n{thinking}\n</think>\n\n"
    "**Final answer:** $\\boxed{{{gt_answer}}}$"
)


def pct(v, q):
    if not v:
        return float("nan")
    s = sorted(v)
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(pos); hi = min(lo + 1, len(s) - 1)
    return s[lo] * (1 - (pos - lo)) + s[hi] * (pos - lo)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="dir with probe_results.jsonl (the base rollouts)")
    ap.add_argument("--budget-json", required=True, help="budget_ref.json with per-problem B_start/B_end")
    ap.add_argument("--filter-json", required=True, help="goldilocks filter (kept_source_indices)")
    ap.add_argument("--out", required=True, help="output halt_sft.jsonl")
    ap.add_argument("--margin", type=int, default=512,
                    help="cut at B_end + margin think-tokens (safety slack past the earliest forced point)")
    ap.add_argument("--floor", type=int, default=512,
                    help="never cut below this many think-tokens (over-truncation guard)")
    ap.add_argument("--min-gain", type=int, default=512,
                    help="require full_think - cut_tok >= min-gain for a 'halt' example (real tail to trim)")
    ap.add_argument("--max-per-problem", type=int, default=2, help="cap halt rows per problem")
    ap.add_argument("--anchor-cap", type=int, default=1500,
                    help="cap on KEEP-FULL anchor rows (no-early-forced-point + already-short)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    probe_f = in_dir / "probe_results.jsonl"
    if not probe_f.exists():
        raise SystemExit(f"missing {probe_f}")
    budget = json.loads(Path(args.budget_json).read_text())
    kept = set(json.load(open(args.filter_json))["kept_source_indices"])
    print(f"[build_halt_sft] pool=goldilocks ({len(kept)} ids)  budgets={len(budget)}  "
          f"margin={args.margin} floor={args.floor} min_gain={args.min_gain}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def cut_chunk_at(chunks, cut_tok):
        """First chunk index k whose cumulative think-tokens >= cut_tok; None if the whole thing is shorter."""
        run = ""
        for k, ch in enumerate(chunks):
            run = (run + " " + ch).strip() if run else ch
            if R.n_tokens(run, tok) >= cut_tok:
                return k, R.n_tokens(run, tok)
        return None, R.n_tokens(" ".join(chunks).strip(), tok)

    rows_out = []
    stat = defaultdict(int)
    per_problem = defaultdict(int)
    n_anchor = 0
    summ = {"halt_cut_tok": [], "halt_full_tok": [], "halt_B_start": [], "halt_B_end": [],
            "halt_pass_rate": [], "anchor_full_tok": []}
    examples = []
    n_probe = n_corr = 0

    for line in probe_f.open():
        r = json.loads(line)
        tid = r.get("test_idx")
        if tid is None or int(tid) not in kept:
            continue
        n_probe += 1
        b = budget.get(str(int(tid)))
        if not b:
            continue
        comp, gt, ptext = r.get("completion"), r.get("gt_answer"), r.get("problem_text")
        if comp is None or gt is None or ptext is None:
            continue
        if not R.is_correct_mathverify(comp, gt):
            continue   # only demonstrate on correct rollouts
        n_corr += 1

        B_start, B_end = b["B_start"], b.get("B_end", b["B_start"])
        pass_rate = b.get("pass_rate")
        thinking, _ = R.split_think(comp)
        chunks = R.split_thinking_into_chunks(thinking)
        if not chunks:
            continue
        full_tok = R.n_tokens(" ".join(chunks).strip(), tok)
        user_msg = USER_PROMPT_TEMPLATE.format(problem_text=ptext)

        # ---- anchor: no early forced point (B_end==B_start) OR already short -> keep FULL ----
        cut_tok = max(args.floor, B_end + args.margin)
        no_early_point = (B_end >= B_start)
        already_short = (full_tok <= cut_tok + args.min_gain)
        if no_early_point or already_short:
            if n_anchor < args.anchor_cap:
                rows_out.append({"kind": "anchor", "test_idx": tid, "sample_idx": r.get("sample_idx"),
                                 "messages": [{"role": "user", "content": user_msg},
                                              {"role": "assistant", "content": comp}]})
                summ["anchor_full_tok"].append(full_tok)
                stat["anchor"] += 1
                n_anchor += 1
            else:
                stat["skipped_anchor_capped"] += 1
            continue

        # ---- halt: compressible -> truncate at forced point + margin, commit gold answer ----
        if per_problem[tid] >= args.max_per_problem:
            stat["skipped_per_problem_cap"] += 1
            continue
        k, ktok = cut_chunk_at(chunks, cut_tok)
        if k is None or ktok < args.floor:
            stat["skipped_no_valid_cut"] += 1
            continue
        trunc = " ".join(chunks[:k + 1]).strip()
        assistant = ASSISTANT_TRUNC.format(thinking=trunc, gt_answer=gt)
        rows_out.append({"kind": "halt", "test_idx": tid, "sample_idx": r.get("sample_idx"),
                         "messages": [{"role": "user", "content": user_msg},
                                      {"role": "assistant", "content": assistant}]})
        stat["halt"] += 1
        per_problem[tid] += 1
        summ["halt_cut_tok"].append(ktok)
        summ["halt_full_tok"].append(full_tok)
        summ["halt_B_start"].append(B_start)
        summ["halt_B_end"].append(B_end)
        if pass_rate is not None:
            summ["halt_pass_rate"].append(pass_rate)
        if len(examples) < 4:
            examples.append((tid, ktok, full_tok, trunc[-220:]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows_out))
    Path(str(out) + ".summary.json").write_text(json.dumps(summ))

    # ---------- PREFLIGHT REPORT (the gate) ----------
    ct = summ["halt_cut_tok"]; ft = summ["halt_full_tok"]
    print("\n================ PREFLIGHT (gate before any GPU training) ================")
    print(f"goldilocks correct rollouts seen={n_corr}   SFT rows={len(rows_out)} "
          f"(halt={stat['halt']}, anchor={stat['anchor']})")
    print(f"skipped: per_problem_cap={stat['skipped_per_problem_cap']} "
          f"anchor_capped={stat['skipped_anchor_capped']} no_valid_cut={stat['skipped_no_valid_cut']}")
    if ct:
        print(f"\nHALT cut-length (think-tok): median={pct(ct,50):.0f}  p10={pct(ct,10):.0f}  "
              f"p90={pct(ct,90):.0f}  min={min(ct)}  max={max(ct)}")
        print(f"  (sanity: median MUST be >> 56 - the chunk-7 collapse point - and >= floor {args.floor})")
        print(f"HALT full-length (think-tok): median={pct(ft,50):.0f}")
        print(f"compression median(cut)/median(full) = {pct(ct,50)/pct(ft,50):.2f}  "
              f"(target ~0.5-0.7: real cut, not collapse)")
        below = sum(1 for x in ct if x < args.floor)
        print(f"over-truncation: {below}/{len(ct)} = {100*below/len(ct):.1f}% halt cuts below floor "
              f"(want ~0%)")
        anchor_frac = stat["anchor"] / max(1, len(rows_out))
        print(f"anchor fraction = {anchor_frac:.0%} (full-length kept; want ~15-30% so it doesn't over-truncate)")
        af = summ["anchor_full_tok"]
        if af:
            print(f"ANCHOR full-length (think-tok, kept verbatim): median={pct(af,50):.0f}  p90={pct(af,90):.0f}  "
                  f"max={max(af)}  (set train --max-seq-len > max(think)+prompt+scaffold or anchors lose their answer box)")
        # difficulty-adaptivity: do harder (higher B_start) problems get LONGER cuts?
        pairs = sorted(zip(summ["halt_B_start"], ct))
        if len(pairs) >= 10:
            half = len(pairs) // 2
            lo_cut = st.median([c for _, c in pairs[:half]])
            hi_cut = st.median([c for _, c in pairs[half:]])
            print(f"difficulty-adaptivity: low-B_start problems median cut={lo_cut:.0f}  "
                  f"high-B_start median cut={hi_cut:.0f}  (want hi > lo => adaptive, not a flat global cut)")
    print("\n--- spot-check: tail of truncated 'halt' reasoning (eyeball coherence) ---")
    for tid, ktok, ftok, tail in examples:
        print(f"[tid={tid} cut={ktok}tok/full={ftok}tok] ...{tail!r}")
    print("=" * 82)
    if ct and pct(ct, 50) < 1000:
        print("WARNING: median halt cut < 1000 tok - risks the over-truncation collapse. Raise --margin/--floor.")
    if stat["anchor"] == 0:
        print("WARNING: 0 anchor rows - model may learn to truncate everything.")
    print(f"wrote -> {out}  (+ {out}.summary.json)")


if __name__ == "__main__":
    main()
