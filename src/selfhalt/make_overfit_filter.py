#!/usr/bin/env python
"""Build the tiny OVERFIT-FLOOR train set (self-halt training).

The overfit floor: before any generalization claim, prove a method can produce
short-at-accuracy on a *tiny* train set at all. This picks a small set of goldilocks
problems that are
genuinely *compressible* - i.e. `build_halt_sft` 'halt' candidates: they have an early forced-answer
point (`B_end < B_start`) with a real tail to trim (`full_think > B_end + margin + min_gain`) - so
"stop earlier at held accuracy" is even possible on them.

Emits two artifacts (CPU-only; loads just the tokenizer for think-length):
  <out-dir>/overfit{N}.filter.json      {"kept_source_indices":[...], "b_end":{tid:B_end}, ...}
     -> feeds steer_scan (--filter-json, steering data-gen) AND run_eval (--filter-json, the floor eval)
  <out-dir>/overfit{N}_reptarget.jsonl  full-trace rows {kind:"full", test_idx, sample_idx, b_end,
                                        messages:[user, assistant: FULL completion]}
     -> representation-target training data (LM loss on full traces + the L18 representation target at B_end)

Reuses rewards.py + the same halt-candidate criteria and USER_PROMPT_TEMPLATE as build_halt_sft
(train/eval parity with run_eval). Deterministic selection (sorted by test_idx) - no RNG.

  python make_overfit_filter.py --in-dir /vol/deepscaler_filter_k8 \
      --budget-json /vol/budgets/budget_ref.json \
      --filter-json /vol/budgets/filter_goldilocks.json \
      --out-dir /vol/value_axis --n-problems 24
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import rewards as R

MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")

USER_PROMPT_TEMPLATE = (   # matches run_eval.py + build_halt_sft.py (train/eval parity)
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)
ASSISTANT_TRUNC = (        # --truncate-lm (hybrid): "stop at B_end" as the LM target itself
    "<think>\n{thinking}\n</think>\n\n"
    "**Final answer:** $\\boxed{{{gt_answer}}}$"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="dir with probe_results.jsonl")
    ap.add_argument("--budget-json", required=True, help="budget_ref.json ({tid:{B_start,B_end,...}})")
    ap.add_argument("--filter-json", required=True, help="goldilocks filter (kept_source_indices)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-problems", type=int, default=24, help="how many compressible problems to keep")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first OFFSET eligible compressible problems before taking --n-problems. "
                         "The eligible list is deterministic (sorted by test_idx), so an --offset split is "
                         "DISJOINT from the offset-0 [:N] split - use it to carve a held-out set from the same pool "
                         "(e.g. train=offset 0 n 150; holdout=offset 150 n 100).")
    ap.add_argument("--min-correct", type=int, default=2,
                    help="require >= this many correct halt-candidate rollouts for a problem to be eligible")
    ap.add_argument("--max-per-problem", type=int, default=2, help="cap full-trace rows per problem")
    # halt-candidate thresholds - same meaning as build_halt_sft (compressible = real early forced point + tail)
    ap.add_argument("--margin", type=int, default=512)
    ap.add_argument("--floor", type=int, default=512)
    ap.add_argument("--min-gain", type=int, default=512)
    ap.add_argument("--truncate-lm", action="store_true",
                    help="HYBRID: emit compressible reptarget rows with the completion TRUNCATED at "
                         "max(floor, B_end+margin) + gold answer (so the LM target itself says 'stop at B_end', "
                         "removing the 'keep talking' signal that eroded recon-on-full). Anchors stay FULL "
                         "(the 'when not to stop' counterweight). Recon aux (--target-shape recon) sharpens on "
                         "top. Writes overfit{N}_reptarget_trunc.jsonl; default off = full-trace (byte-identical).")
    ap.add_argument("--n-anchors", type=int, default=0,
                    help="0 (default) = pure compressible floor (the fast go/no-go). >0 = ALSO keep this many "
                         "NON-compressible 'anchor' problems (no early forced point) so a PASS must be adaptive "
                         "(short on compressible, ~full on anchors). Adds them to the "
                         "filter + reptarget jsonl (b_end past the end -> all-pre -> 'keep going') + an anchors jsonl.")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    probe_f = in_dir / "probe_results.jsonl"
    if not probe_f.exists():
        raise SystemExit(f"missing {probe_f}")
    budget = json.loads(Path(args.budget_json).read_text())
    kj = json.load(open(args.filter_json))
    kept_goldi = {int(x) for x in (kj.get("kept_source_indices", kj) if isinstance(kj, dict) else kj)}
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[make_overfit_filter] goldilocks={len(kept_goldi)} budgets={len(budget)} "
          f"margin={args.margin} floor={args.floor} min_gain={args.min_gain} -> keep {args.n_problems} compressible")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def cut_chunk_at(chunks, cut_tok):
        """First chunk index k whose cumulative think-tokens >= cut_tok (mirrors build_halt_sft)."""
        run = ""
        for k, ch in enumerate(chunks):
            run = (run + " " + ch).strip() if run else ch
            if R.n_tokens(run, tok) >= cut_tok:
                return k, R.n_tokens(run, tok)
        return None, R.n_tokens(" ".join(chunks).strip(), tok)

    trunc_stats = {"cut_tok": [], "full_tok": []}   # --truncate-lm preflight

    # gather correct rollouts per problem, split into compressible (halt candidates) vs anchor (no early point)
    cands = defaultdict(list)       # compressible: tid -> [{sample_idx, completion, ptext, full_tok, b_end, b_start}]
    anchor_cands = defaultdict(list)  # non-compressible: same shape (b_end set past the end)
    n_probe = n_corr = 0
    for line in probe_f.open():
        r = json.loads(line)
        tid = r.get("test_idx")
        if tid is None or int(tid) not in kept_goldi:
            continue
        n_probe += 1
        b = budget.get(str(int(tid)))
        if not b:
            continue
        comp, gt, ptext = r.get("completion"), r.get("gt_answer"), r.get("problem_text")
        if comp is None or gt is None or ptext is None:
            continue
        if not R.is_correct_mathverify(comp, gt):
            continue
        n_corr += 1
        B_start, B_end = b["B_start"], b.get("B_end", b["B_start"])
        thinking, _ = R.split_think(comp)
        chunks = R.split_thinking_into_chunks(thinking)
        if not chunks:
            continue
        full_tok = R.n_tokens(" ".join(chunks).strip(), tok)
        cut_tok = max(args.floor, B_end + args.margin)
        compressible = (B_end < B_start) and (full_tok > cut_tok + args.min_gain)
        rec = {"sample_idx": r.get("sample_idx"), "completion": comp, "ptext": ptext,
               "full_tok": full_tok, "b_start": int(B_start)}
        if compressible:
            crec = {**rec, "b_end": int(B_end)}
            if args.truncate_lm:                           # hybrid: LM target = trace truncated at B_end+margin + gold
                k, ktok = cut_chunk_at(chunks, cut_tok)
                if k is None or ktok < args.floor:
                    continue                               # no valid cut (rare; cut_tok is clamped >= floor)
                crec["trunc_completion"] = ASSISTANT_TRUNC.format(
                    thinking=" ".join(chunks[:k + 1]).strip(), gt_answer=gt)
                trunc_stats["cut_tok"].append(ktok); trunc_stats["full_tok"].append(full_tok)
            cands[int(tid)].append(crec)
        elif args.n_anchors > 0 and (B_end >= B_start):    # anchor: no early forced point -> "keep full"
            # anchor: b_end past the trace end so EVERY think position is pre-B_end -> pushed DOWN ("keep going")
            anchor_cands[int(tid)].append({**rec, "b_end": full_tok + 1})

    eligible = sorted(tid for tid, rs in cands.items() if len(rs) >= args.min_correct)   # deterministic
    keep = eligible[args.offset:args.offset + args.n_problems]                            # offset -> disjoint splits
    if len(keep) < args.n_problems:
        print(f"WARNING: only {len(keep)} eligible compressible problems at offset {args.offset} "
              f"(< requested {args.n_problems}; total eligible={len(eligible)}) - "
              f"loosen --min-correct/--min-gain, lower --offset, or widen the pool")
    anchor_elig = sorted(tid for tid, rs in anchor_cands.items()
                         if len(rs) >= args.min_correct and tid not in set(keep))   # disjoint from compressible
    anchor_keep = anchor_elig[:args.n_anchors]
    if args.n_anchors > 0 and len(anchor_keep) < args.n_anchors:
        print(f"WARNING: only {len(anchor_keep)} eligible anchor problems (< requested {args.n_anchors})")

    def rep_row(tid, rr, kind):
        # --truncate-lm: compressible rows carry a truncated completion; anchors/full keep the whole trace
        content = rr.get("trunc_completion", rr["completion"])
        return {"kind": kind, "test_idx": tid, "sample_idx": rr["sample_idx"], "b_end": rr["b_end"],
                "messages": [{"role": "user", "content": USER_PROMPT_TEMPLATE.format(problem_text=rr["ptext"])},
                             {"role": "assistant", "content": content}]}

    # --- reptarget rows: compressible (b_end=B_end) + anchor (b_end past end -> all-pre) full traces ---
    rep_rows = [rep_row(t, rr, "full") for t in keep for rr in cands[t][:args.max_per_problem]]
    anchor_rows = [rep_row(t, rr, "anchor") for t in anchor_keep for rr in anchor_cands[t][:args.max_per_problem]]
    rep_stem = f"overfit{args.n_problems}_reptarget" + ("_trunc" if args.truncate_lm else "")
    rep_path = out_dir / f"{rep_stem}.jsonl"
    rep_path.write_text("".join(json.dumps(x) + "\n" for x in rep_rows + anchor_rows))
    if anchor_rows:                                        # separate anchors jsonl (--anchors-jsonl)
        (out_dir / f"overfit{args.n_problems}_anchors.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in anchor_rows))

    # --- filter json(s): full set for training/eval; per-subgroup sub-filters for the adaptive read ---
    all_keep = list(keep) + list(anchor_keep)
    filt = {
        "kept_source_indices": all_keep,
        "b_end": {**{str(t): cands[t][0]["b_end"] for t in keep},
                  **{str(t): anchor_cands[t][0]["b_end"] for t in anchor_keep}},
        "b_start": {**{str(t): cands[t][0]["b_start"] for t in keep},
                    **{str(t): anchor_cands[t][0]["b_start"] for t in anchor_keep}},
        "compressible_indices": list(keep),
        "anchor_indices": list(anchor_keep),
        "metadata": {"source": str(probe_f), "pool": "goldilocks-compressible" + ("+anchors" if anchor_keep else ""),
                     "n_compressible": len(keep), "n_anchors": len(anchor_keep), "margin": args.margin,
                     "floor": args.floor, "min_gain": args.min_gain, "min_correct": args.min_correct},
    }
    filt_path = out_dir / f"overfit{args.n_problems}.filter.json"
    filt_path.write_text(json.dumps(filt, indent=2))
    if anchor_keep:                                        # eval each subset separately for a clean adaptive read
        (out_dir / f"overfit{args.n_problems}_compressible.filter.json").write_text(
            json.dumps({"kept_source_indices": list(keep)}, indent=2))
        (out_dir / f"overfit{args.n_problems}_anchor.filter.json").write_text(
            json.dumps({"kept_source_indices": list(anchor_keep)}, indent=2))

    # --- report ---
    print(f"\n================ OVERFIT-FLOOR SET ================")
    print(f"goldilocks correct rollouts seen={n_corr}; eligible compressible={len(eligible)} "
          f"kept={len(keep)} (offset={args.offset}, slice [{args.offset}:{args.offset+args.n_problems}]); "
          f"anchors kept={len(anchor_keep)} (requested {args.n_anchors})")
    print(f"reptarget rows={len(rep_rows)} compressible + {len(anchor_rows)} anchor -> {rep_path}")
    print(f"filter (kept_source_indices + per-problem B_end) -> {filt_path}"
          + (f"  (+ *_compressible/_anchor sub-filters for the adaptive read)" if anchor_keep else ""))
    def med(v): return sorted(v)[len(v) // 2] if v else float("nan")
    if keep:
        be = [cands[t][0]["b_end"] for t in keep]; bs = [cands[t][0]["b_start"] for t in keep]
        ft = [cands[t][0]["full_tok"] for t in keep]
        print(f"compressible (median): B_end={med(be):.0f}  B_start={med(bs):.0f}  full_think={med(ft):.0f}  "
              f"(a correct stop exists ~B_end, tail ~ full-B_end)")
        print("kept compressible test_idx:", keep)
    if args.truncate_lm:                                   # hybrid preflight gate (mirror build_halt_sft)
        ct, ftt = trunc_stats["cut_tok"], trunc_stats["full_tok"]   # pooled over eligible compressible
        print(f"\n---- --truncate-lm PREFLIGHT (LM target = trace cut at max(floor,B_end+margin) + gold) ----")
        if ct:
            print(f"cut-length (think-tok, eligible pool n={len(ct)}): median={med(ct):.0f}  "
                  f"min={min(ct)}  max={max(ct)}   full median={med(ftt):.0f}   "
                  f"compression median(cut)/median(full)={med(ct)/max(1,med(ftt)):.2f}")
            below = sum(1 for x in ct if x < args.floor)
            print(f"over-truncation: {below}/{len(ct)}={100*below/len(ct):.1f}% below floor {args.floor} (want ~0%)")
            print(f"  (sanity: median cut MUST be >> 56, the chunk-7 collapse point; anchors kept FULL = {len(anchor_keep)})")
        print(f"reptarget rows are TRUNCATED for compressible, FULL for anchors -> {rep_path.name}")
    if anchor_keep:
        aft = [anchor_cands[t][0]["full_tok"] for t in anchor_keep]
        print(f"anchors (median full_think={med(aft):.0f}; no early forced point -> should stay ~full at accuracy)")
        print("kept anchor test_idx:", anchor_keep)


if __name__ == "__main__":
    main()
