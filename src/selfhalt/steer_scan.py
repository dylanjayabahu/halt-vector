"""The KNOB test: does steering the value axis change how long the model thinks?

We register a forward hook on the best-layer decoder block that ADDS  alpha% * (mean token norm) * unit_axis
to the residual stream at EVERY position (prefill + every decode step - the paper's steering recipe, applied
during our own HF generation). Then we re-generate each problem from scratch across a sweep of alpha and measure
HOW LONG IT THINKS.

Pre-registered prediction: think-length DECREASES monotonically with alpha.
  +alpha  -> model feels "on track" -> answers sooner (terse; maybe near-empty <think>).
  -alpha  -> model feels "lost"     -> keeps thinking (may never close </think> -> hits the token cap).

Axis + best layer come from build_value_axis (value_axis/axis_{source}.npy + validation_{source}.json).
Steer the `game` axis too as a NEGATIVE CONTROL: it is ~orthogonal to math (cos~0), so if our
domain-specificity finding holds it should barely move math think-length.

Reuses rewards.py helpers (split_think, is_correct_mathverify, extract_boxed_number) and the same chat-prefix
construction as value_scan/decoder_scan (user prompt + generation-prompt header; the model then emits its own
<think>...). Greedy decode by default so any length change is the intervention, not sampling noise.

  python steer_scan.py --in-dir /vol/deepscaler_filter_k8 \
      --axis-dir /vol/value_axis --source math_lockon \
      --filter-json /vol/budgets/filter_goldilocks.json \
      --alphas -100,-50,-25,0,25,50,100 --n-problems 128 --max-new 12288 \
      --out-dir /vol/value_axis --out-stem steer_math_lockon
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch

import rewards as R
import value_axis_core as V

MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")

# lexical backtracking detector (same set as analyze_tail_backtracking.BT_PATTERNS) - secondary metric
BT_PATTERNS = [
    r"\bwait\b", r"\bhmm+\b", r"\bactually\b", r"\bbut wait\b", r"\bhold on\b", r"\blet me reconsider\b",
    r"\blet me re-?check\b", r"\blet me double.?check\b", r"\blet me recompute\b", r"\bre-?examine\b",
    r"\bon second thought\b", r"\bthat'?s (?:wrong|not right|incorrect)\b", r"\bno,? wait\b", r"\bscratch that\b",
    r"\bi made (?:a|an) (?:mistake|error)\b", r"\balternatively\b", r"\blet me try again\b", r"\bcorrection\b",
    r"\boops\b", r"\bmistake\b",
]
import re
BT_RE = re.compile("|".join(BT_PATTERNS), re.IGNORECASE)

# run_eval.py's exact user wrapper - use it for --save-completions so the steered
# completion is generated in the SAME prompt context run_eval uses -> clean train/eval parity.
USER_PROMPT_TEMPLATE = (
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)


def render_prefix(tok, problem, user_template="raw"):
    """User prompt + assistant gen-prompt header, NO completion - the model generates its own <think>...
    user_template='raw' matches value_scan.render_prefix / decoder_scan (the knob-test recipe); 'eval' wraps
    the problem in run_eval's USER_PROMPT_TEMPLATE (train/eval parity for steering-distillation)."""
    content = USER_PROMPT_TEMPLATE.format(problem_text=problem) if user_template == "eval" else problem
    return tok.apply_chat_template([{"role": "user", "content": content}],
                                   tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="dir with probe_results.jsonl (source of problems + gt)")
    ap.add_argument("--axis-dir", required=True, help="dir with axis_{source}.npy + validation_{source}.json")
    ap.add_argument("--source", default="math_lockon", help="axis to steer (math_lockon | game | ...)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--out-stem", default="steer_scan")
    ap.add_argument("--filter-json", default=None, help="goldilocks filter (kept_source_indices)")
    ap.add_argument("--alphas", default="-100,-50,-25,0,25,50,100",
                    help="comma list of steering coefficients, in %% of layer mean residual norm")
    ap.add_argument("--layer", type=int, default=-1, help="steer layer (default -1 = best_layer from validation)")
    ap.add_argument("--n-problems", type=int, default=128, help="unique problems to sample (by test_idx)")
    ap.add_argument("--max-new", type=int, default=12288, help="max_new_tokens (high, to catch 'never stops')")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default); >0 = sample")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=1,
                    help="rollouts per (problem, alpha); >1 for building a distillation dataset")
    ap.add_argument("--save-completions", action="store_true",
                    help="also write the raw completion text (+ problem/gt) per record - needed for "
                         "steering-distillation. Off by default (the knob-test summary doesn't need it).")
    ap.add_argument("--gate", choices=["none", "bend"], default="none",
                    help="none = steer every position (prefill+decode, the knob-test recipe). "
                         "bend = fire the knob ONLY after cumulative generated tokens >= this problem's B_end "
                         "(keep natural reasoning pre-B_end, actuate the stop post-B_end - the 'gated' variant). "
                         "Requires --budget-json.")
    ap.add_argument("--budget-json", default=None,
                    help="budget_ref.json ({tid:{B_start,B_end,...}}) - per-problem B_end (think-tok) for --gate bend")
    ap.add_argument("--user-template", choices=["raw", "eval"], default="raw",
                    help="raw = bare problem (knob-test recipe); eval = run_eval's USER_PROMPT_TEMPLATE "
                         "(train/eval parity for --save-completions distillation)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    args = ap.parse_args()
    if args.gate == "bend" and not args.budget_json:
        raise SystemExit("--gate bend requires --budget-json (per-problem B_end)")
    if not (0 <= args.shard_id < args.num_shards):
        raise SystemExit(f"--shard-id {args.shard_id} out of range for --num-shards {args.num_shards}")

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in args.alphas.split(",")]
    budget = json.load(open(args.budget_json)) if args.budget_json else {}
    if args.gate == "bend":
        print(f"gate=bend: knob fires only after cumulative gen-tok >= per-problem B_end ({len(budget)} budgets)",
              flush=True)

    # --- axis + best layer ---
    axis = np.load(Path(args.axis_dir) / f"axis_{args.source}.npy")               # [n_layers, hidden]
    val = json.load(open(Path(args.axis_dir) / f"validation_{args.source}.json"))
    bl = args.layer if args.layer >= 0 else int(val["best_layer"])
    print(f"axis={args.source}  steer_layer={bl}  best_auroc={val.get('best_auroc')}  alphas={alphas}", flush=True)

    # --- problems (unique test_idx, goldilocks-filtered, sharded) ---
    rows = [json.loads(l) for l in (in_dir / "probe_results.jsonl").open()]
    if args.filter_json:
        keep = {int(x) for x in json.load(open(args.filter_json)).get("kept_source_indices", [])}
        rows = [r for r in rows if r.get("test_idx") is not None and int(r["test_idx"]) in keep]
    seen, problems = set(), []
    for r in rows:
        ti = r.get("test_idx")
        if ti in seen or r.get("problem_text") is None or r.get("gt_answer") is None:
            continue
        seen.add(ti)
        problems.append({"test_idx": ti, "problem_text": r["problem_text"], "gt_answer": r["gt_answer"],
                         "level": r.get("level"), "benchmark": r.get("benchmark")})
    problems.sort(key=lambda p: (p["test_idx"] is None, p["test_idx"]))
    problems = problems[:args.n_problems]
    if args.num_shards > 1:
        problems = [p for i, p in enumerate(problems) if i % args.num_shards == args.shard_id]
    print(f"{len(problems)} unique problems (shard {args.shard_id}/{args.num_shards}); {len(alphas)} alphas "
          f"-> {len(problems)*len(alphas)} generations", flush=True)

    # --- model ---
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id or tok.eos_token_id
    v_unit = torch.tensor(V.unit(axis[bl]), device=device, dtype=torch.bfloat16)   # [hidden], ||v||=1

    # --- steering hook on decoder block `bl` (its OUTPUT == hidden_states[1:][bl], per value_scan) ---
    # state["gate_after"]: None => steer every position (uniform, prefill+decode). An int => steer ONLY once
    # cumulative *generated* tokens reach it (--gate bend: natural reasoning pre-B_end, actuate the stop after).
    # Generated-token count is tracked by counting single-token decode forwards (h.shape[1]==1); the prompt
    # prefill (h.shape[1]>1) leaves gen_count at 0, so a gated run never steers the prompt.
    state = {"alpha": 0.0, "gate_after": None, "gen_count": 0}

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output       # [B, S, hidden]
        if h.shape[1] == 1:                                          # a decode step -> one new generated token
            state["gen_count"] += 1
        if state["alpha"] == 0.0:
            return output
        if state["gate_after"] is not None and state["gen_count"] < state["gate_after"]:
            return output                                            # pre-B_end: leave reasoning untouched
        scale = h.norm(dim=-1).mean()                                # mean token residual norm this call
        h = h + (state["alpha"] / 100.0) * scale * v_unit
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = model.model.layers[bl].register_forward_hook(hook)

    gen_kw = dict(max_new_tokens=args.max_new, pad_token_id=pad_id)
    if args.temperature > 0:
        gen_kw.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
    else:
        gen_kw.update(do_sample=False)

    out_path = out_dir / (f"{args.out_stem}.shard{args.shard_id}.jsonl" if args.num_shards > 1
                          else f"{args.out_stem}.jsonl")
    n_done, n_skip_nobudget = 0, 0
    with out_path.open("w") as fout:
        for pi, prob in enumerate(problems):
            tid = prob["test_idx"]
            # per-problem gate threshold (B_end in think-tok ~ generated-tok pre-</think>); None = steer uniformly
            gate_after = None
            if args.gate == "bend":
                b = budget.get(str(int(tid))) if tid is not None else None
                if not b or b.get("B_end") is None:
                    n_skip_nobudget += 1
                    continue
                gate_after = int(b["B_end"])
            state["gate_after"] = gate_after

            prompt = render_prefix(tok, prob["problem_text"], args.user_template)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            prompt_len = ids.shape[1]
            for s in range(args.n_samples):
                for a in alphas:
                    state["alpha"] = a
                    state["gen_count"] = 0                        # reset per generation (independent decode)
                    if args.temperature > 0:
                        torch.manual_seed(args.seed + s * 100003 + int(tid or 0))
                    with torch.no_grad():
                        out = model.generate(ids, **gen_kw)
                    new = out[0][prompt_len:]
                    completion = tok.decode(new, skip_special_tokens=True)
                    thinking, _post = R.split_think(completion)
                    think_tokens = len(tok.encode(thinking, add_special_tokens=False)) if thinking else 0
                    terminated = "</think>" in completion         # did it CLOSE thinking (vs hit the cap)?
                    total_new = int((new != pad_id).sum()) if pad_id is not None else len(new)
                    rec = {
                        "test_idx": tid, "level": prob.get("level"), "benchmark": prob.get("benchmark"),
                        "source": args.source, "layer": bl, "alpha": a, "sample": s,
                        "gate": args.gate, "gate_after": gate_after,
                        "think_tokens": think_tokens,
                        "total_new_tokens": total_new,
                        "terminated": terminated,
                        "answered_boxed": R.extract_boxed_number(completion) is not None,
                        "correct": bool(R.is_correct_mathverify(completion, prob["gt_answer"])),
                        "n_backtracks": len(BT_RE.findall(thinking)),
                    }
                    if args.save_completions:                     # keep the raw text to distill
                        rec["completion"] = completion
                        rec["problem_text"] = prob["problem_text"]
                        rec["gt_answer"] = prob["gt_answer"]
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    n_done += 1
            state["alpha"] = 0.0
            if (pi + 1) % 8 == 0:
                print(f"  {pi+1}/{len(problems)} problems ({n_done} gens, {time.time()-t0:.0f}s)", flush=True)
    if n_skip_nobudget:
        print(f"  (skipped {n_skip_nobudget} problems with no B_end budget under --gate bend)", flush=True)
    handle.remove()
    print(f"=== wrote {n_done} records -> {out_path}  ({time.time()-t0:.0f}s) ===", flush=True)

    # --- per-alpha summary (does the knob turn the right way?) ---
    recs = [json.loads(l) for l in out_path.open()]
    print("\n  alpha | n  | med think_tok | mean think_tok | %terminated | accuracy | mean backtracks")
    print("  ------+----+---------------+----------------+-------------+----------+----------------")
    for a in alphas:
        g = [r for r in recs if r["alpha"] == a]
        if not g:
            continue
        tt = sorted(r["think_tokens"] for r in g)
        med = tt[len(tt) // 2]
        mean = sum(tt) / len(tt)
        term = sum(r["terminated"] for r in g) / len(g)
        acc = sum(r["correct"] for r in g) / len(g)
        bt = sum(r["n_backtracks"] for r in g) / len(g)
        print(f"  {a:+5.0f} | {len(g):>2} | {med:>13.0f} | {mean:>14.1f} | {term:>10.2%} | {acc:>7.2%} | {bt:>14.2f}")
    print("\nPREDICTION: think_tok should DECREASE monotonically as alpha rises (+a terser, -a longer). "
          "Watch %terminated collapse at very negative alpha (never stops) and accuracy at extremes.")


if __name__ == "__main__":
    main()
