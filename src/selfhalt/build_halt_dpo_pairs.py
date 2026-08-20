#!/usr/bin/env python
"""Build DPO/SimPO preference pairs for "halt when you know". Plain imitation SFT is a
weak signal for this - the stop decision is only ~0.34% of the token loss, so cross-entropy
has little leverage - so we put the preference directly on the stop location.

Each pair is the SAME correct goldilocks rollout, differing ONLY in where the thinking is cut:
  chosen   = thinking truncated at the per-problem FORCED-ANSWER point (B_end + margin) + gold box
  rejected = the FULL thinking + the SAME gold box
Both close with the same correct answer, so chosen≻rejected is a pure "stop earlier (you already knew it)
is better than rambling on" preference - the gradient is ABOUT the stop location, not reproducing reasoning
(unlike SFT). No anchors needed: hard problems with no early forced point simply produce no pair, so they're
never pushed shorter (the implicit adaptivity guard; the cut is verified-answerable so chosen stays correct).

FORMAT (avoids the <think>-doubling trap that the chat template + naive concat create):
prompt = chat-template gen-prompt (ends "<｜Assistant｜><think>\n"); chosen/rejected
carry the reasoning body with the leading <think> STRIPPED, since the prompt already opened the block.
CPOTrainer concatenates prompt+chosen / prompt+rejected, so this yields exactly one <think>.

Reads/writes mirror build_halt_sft.py. CPU-only. Prints a preflight (pair count, Δlength, no-doubling check).
"""
from __future__ import annotations
import argparse, json, os, sys, statistics as st
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import rewards as R

MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
USER_PROMPT_TEMPLATE = (
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)
# body only (NO leading <think> - the gen-prompt provides it; avoids doubling on concat)
BODY_TMPL = "{thinking}\n</think>\n\n**Final answer:** $\\boxed{{{gt_answer}}}$"


def pct(v, q):
    if not v:
        return float("nan")
    s = sorted(v); pos = (q / 100.0) * (len(s) - 1)
    lo = int(pos); hi = min(lo + 1, len(s) - 1)
    return s[lo] * (1 - (pos - lo)) + s[hi] * (pos - lo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--budget-json", required=True)
    ap.add_argument("--filter-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=int, default=512)
    ap.add_argument("--floor", type=int, default=512)
    ap.add_argument("--min-gain", type=int, default=512, help="require full-cut >= this (real tail to trim)")
    ap.add_argument("--max-per-problem", type=int, default=2)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    probe_f = in_dir / "probe_results.jsonl"
    if not probe_f.exists():
        raise SystemExit(f"missing {probe_f}")
    budget = json.loads(Path(args.budget_json).read_text())
    kept = set(json.load(open(args.filter_json))["kept_source_indices"])
    print(f"[build_halt_dpo_pairs] goldilocks={len(kept)} budgets={len(budget)} "
          f"margin={args.margin} floor={args.floor} min_gain={args.min_gain}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def cut_chunk_at(chunks, cut_tok):
        run = ""
        for k, ch in enumerate(chunks):
            run = (run + " " + ch).strip() if run else ch
            if R.n_tokens(run, tok) >= cut_tok:
                return k, R.n_tokens(run, tok)
        return None, R.n_tokens(" ".join(chunks).strip(), tok)

    def gen_prompt(ptext):
        return tok.apply_chat_template(
            [{"role": "user", "content": USER_PROMPT_TEMPLATE.format(problem_text=ptext)}],
            tokenize=False, add_generation_prompt=True)

    pairs = []
    per_problem = {}
    chosen_tok, rejected_tok = [], []
    n_corr = 0
    skipped = {"no_tail": 0, "per_problem_cap": 0, "no_valid_cut": 0, "no_budget": 0}

    for line in probe_f.open():
        r = json.loads(line)
        tid = r.get("test_idx")
        if tid is None or int(tid) not in kept:
            continue
        b = budget.get(str(int(tid)))
        if not b:
            skipped["no_budget"] += 1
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
        # need a real compressible tail (same gate as halt rows; hard/no-early-point problems -> no pair)
        if B_end >= B_start or full_tok <= cut_tok + args.min_gain:
            skipped["no_tail"] += 1
            continue
        if per_problem.get(tid, 0) >= args.max_per_problem:
            skipped["per_problem_cap"] += 1
            continue
        k, ktok = cut_chunk_at(chunks, cut_tok)
        if k is None or ktok < args.floor:
            skipped["no_valid_cut"] += 1
            continue
        chosen_think = " ".join(chunks[:k + 1]).strip()
        full_think = " ".join(chunks).strip()
        chosen = BODY_TMPL.format(thinking=chosen_think, gt_answer=gt)
        rejected = BODY_TMPL.format(thinking=full_think, gt_answer=gt)
        if chosen == rejected:
            skipped["no_tail"] += 1
            continue
        pairs.append({"prompt": gen_prompt(ptext), "chosen": chosen, "rejected": rejected,
                      "test_idx": tid, "sample_idx": r.get("sample_idx")})
        per_problem[tid] = per_problem.get(tid, 0) + 1
        chosen_tok.append(ktok); rejected_tok.append(full_tok)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p) + "\n" for p in pairs))

    print("\n================ DPO-PAIR PREFLIGHT (gate before training) ================")
    print(f"goldilocks correct rollouts seen={n_corr}   pairs written={len(pairs)}")
    print(f"skipped: {skipped}")
    if pairs:
        print(f"chosen  think-tok (forced cut): median={pct(chosen_tok,50):.0f}  p10={pct(chosen_tok,10):.0f}  p90={pct(chosen_tok,90):.0f}")
        print(f"rejected think-tok (full)     : median={pct(rejected_tok,50):.0f}")
        deltas = [rt - ct for ct, rt in zip(chosen_tok, rejected_tok)]
        print(f"Δ (rejected-chosen) think-tok : median={pct(deltas,50):.0f}  min={min(deltas)}  "
              f"(MUST be >0: rejected is the longer one => 'shorter-correct preferred')")
        ratios = [ct / rt for ct, rt in zip(chosen_tok, rejected_tok) if rt > 0]
        print(f"chosen/rejected length ratio  : median={pct(ratios,50):.2f}")
        # no-doubling sanity on the first pair (prompt opens <think>, chosen has none)
        p0 = pairs[0]
        concat = p0["prompt"] + p0["chosen"]
        print(f"\nNO-DOUBLING CHECK (prompt+chosen): '<think>' count = {concat.count('<think>')} "
              f"(MUST be 1), '</think>' present = {'</think>' in concat}")
        print(f"  prompt tail: {p0['prompt'][-30:]!r}")
        print(f"  chosen head: {p0['chosen'][:40]!r}")
    print("=" * 74)
    print(f"wrote -> {out}")


if __name__ == "__main__":
    main()
