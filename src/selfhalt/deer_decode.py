#!/usr/bin/env python
"""In-house replication of DEER - "Dynamic Early Exit in Reasoning" (arXiv 2504.15895).

DEER is a TRAINING-FREE decoding-time hook (NOT a trained-in behavior). It lets a
reasoning LLM self-truncate its chain-of-thought: while the model reasons, DEER
watches for reasoning-transition points (the model emitting a reflection token such
as "Wait" / "Alternatively"); at each such point it (a) forms a *trial answer* by
forcing `</think>` + a boxed-answer scaffold, (b) measures its CONFIDENCE in that
trial answer (geometric mean of the per-token max-softmax probs of the generated
answer tokens), and (c) if confidence > threshold λ it EXITS EARLY - commits the
trial answer and stops reasoning; otherwise it discards the trial, restores the
transition token, and keeps reasoning. This is the head-to-head we
run through OUR grader on OUR benchmarks so the DEER comparison in the paper is a
fair in-house Pareto point against our recon method.

Why a bespoke loop and not `run_eval.py`'s single `.generate()`: the early-exit
decision needs per-step logits of a *trial continuation* that we may then throw away,
which a one-shot generate cannot express. So this script drives a chunked
HuggingFace-`transformers` generation loop (greedy, deterministic - matches DEER's
decoding-time-hook framing and makes λ sweeps comparable): generate a bounded chunk →
detect a transition point → probe a trial answer → score confidence → exit or
continue, capped at --max-think-tokens.

Output MATCHES run_eval.py conventions so our existing analysis reads it unchanged:
  * per-problem rows -> probe_results.jsonl  (superset of run_eval's row schema,
    plus DEER-specific {exited_early, exit_point, deer_confidence, exit_num_transitions});
  * probe_summary.json -> SAME shape as run_eval.summarize() (base + condition
    blocks with accuracy / tokens_total_* / tokens_think_mean / closed_think_frac /
    by_level), plus a top-level "deer" block (exit_rate, mean confidence at exit, etc.).
  * grader = math_verify with the wrapped-gold fix; 16k think budget; RUN_SCAN=0-style
    (eval only, no saturation scan).

argparse: --benchmark --adapter --threshold --max-think-tokens --n-samples --out-dir
--run-tag (+ --hf-id/--split/--filter-json/--limit passthrough, --chunk-tokens,
--trial-max-tokens, --device, --no-model for the plumbing check).

The pure, model-free helpers (transition detection, confidence aggregation, exit rule,
summary shape, forced-answer scaffold) are factored out at the top so they unit-test
without a GPU (see /tmp/test_deer_decode.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))  # self-contained src/selfhalt dir on path

MODEL_NAME = os.environ.get("MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
SEED = 17

# --- run_eval.py-compatible prompt + boxed extraction (vendored, not imported,
#     so this script stays a standalone decoding hook) --------------------------------
USER_PROMPT_TEMPLATE = (
    "Solve this math problem step by step. "
    "You MUST put your final answer in \\boxed{{}}. "
    "Problem: {problem_text}"
)
BOXED_RE = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# DEER action-inducer: force end-of-thinking + a boxed-answer scaffold. The paper
# "incorporates \boxed{} into the prompt to facilitate a more precise identification
# of the trial answers"; we use the repo-canonical forced-answer scaffold so the trial
# answer parses with the same BOXED_RE our grader uses.
FORCED_ANSWER_SCAFFOLD = "\n</think>\n\n**Final answer:** $\\boxed{"

# DEER "action transition points" (ATP): reflection tokens that mark a thinking-switch.
# Paper default is "Wait" (DEER(W)); "Alternatively" is the tested alternative (DEER(A)).
# We monitor BOTH by default (a superset is safe: more exit *candidates*, the confidence
# gate still decides). Matched case-insensitively at a word boundary.
DEER_TRANSITION_MARKERS = ("Wait", "Alternatively")


# ---------------------------------------------------------------------------
# 1. PURE HELPERS (no torch / no model) - unit-tested in /tmp/test_deer_decode.py
# ---------------------------------------------------------------------------

def extract_boxed_raw(text):
    """Last \\boxed{...} content, or None. Matches run_eval.extract_boxed_raw."""
    m = BOXED_RE.findall(text or "")
    return m[-1].strip() if m else None


def wrap_gold(gt):
    """Wrap gold as a math expression for math_verify.parse.

    Identical to run_eval.wrap_gold so the grader agrees row-for-row.
    """
    s = str(gt).strip()
    return s if (s.startswith("$") or s.startswith("\\boxed")) else f"${s}$"


def split_think(completion: str) -> tuple[str, str]:
    """(think_text, post_text). If no </think>, post is empty. Matches rewards.split_think."""
    if THINK_OPEN in completion:
        completion = completion.split(THINK_OPEN, 1)[1]
    end = completion.find(THINK_CLOSE)
    if end == -1:
        return completion, ""
    return completion[:end], completion[end + len(THINK_CLOSE):]


def _build_marker_re(markers=DEER_TRANSITION_MARKERS):
    # word-boundary, case-insensitive; longest-first so "Alternatively" isn't shadowed.
    alt = "|".join(re.escape(m) for m in sorted(markers, key=len, reverse=True))
    return re.compile(r"\b(" + alt + r")\b", re.IGNORECASE)


_MARKER_RE = _build_marker_re()


def find_transition_points(text: str, markers=DEER_TRANSITION_MARKERS,
                           min_gap_chars: int = 0):
    """Character offsets where a DEER reasoning-transition marker STARTS, in order.

    A transition point is the position of a reflection token ("Wait"/"Alternatively").
    DEER probes a trial answer at each such point. `min_gap_chars` optionally drops
    transitions that are too close to the previous one (avoids probing every token of
    a "Wait, wait, wait" stutter). Pure string op - no model needed.
    """
    rex = _MARKER_RE if markers == DEER_TRANSITION_MARKERS else _build_marker_re(markers)
    pts = []
    last = -10**9
    for m in rex.finditer(text or ""):
        s = m.start()
        if s - last < min_gap_chars:
            continue
        pts.append(s)
        last = s
    return pts


def deer_confidence(token_max_probs) -> float:
    """DEER confidence = GEOMETRIC MEAN of the per-token max-softmax probabilities of
    the generated (trial-)answer tokens.  C = (prod_i max_a p(a_t))^(1/n).

    Paper: geometric mean "better aligns with the multiplicative nature of joint
    probabilities" and is more sensitive to a single low-prob token than the
    arithmetic mean. Computed in log-space for numerical stability. Empty input -> 0.0
    (no trial answer produced ⇒ cannot be confident ⇒ never exits).
    """
    probs = [float(p) for p in token_max_probs]
    if not probs:
        return 0.0
    # clamp to (0,1]; a 0 prob would send the log to -inf (confidence 0), which is the
    # intended "one impossible token ⇒ not confident" behavior, but guard anyway.
    logs = 0.0
    for p in probs:
        p = min(1.0, max(1e-12, p))
        logs += math.log(p)
    return math.exp(logs / len(probs))


def should_exit(confidence: float, threshold: float) -> bool:
    """DEER exit rule: exit early iff confidence STRICTLY exceeds the threshold λ."""
    return confidence > threshold


def is_correct_mv_factory():
    """math_verify grader (wrapped-gold). None if math_verify missing (accuracy
    undercounts, logged) - mirrors run_eval.make_grader."""
    try:
        from math_verify import parse as mv_parse, verify as mv_verify
    except Exception as e:  # pragma: no cover - env dependent
        print(f"!! math_verify import FAILED ({e}) - accuracy WILL undercount")
        return None

    def is_correct_mv(pred_text, gt):
        if pred_text is None or gt is None:
            return False
        try:
            return bool(mv_verify(mv_parse(wrap_gold(gt)), mv_parse(str(pred_text))))
        except Exception:
            return False

    return is_correct_mv


def make_row(cond, p, full_text, tokens_total, tokens_think, sample_idx,
             is_correct_mv, n_samples, deer_meta, tok_encode=None):
    """Row in run_eval.make_row's schema (+ DEER fields). `tok_encode` optional:
    if None, token counts are taken from deer_meta/args (already model-counted)."""
    think_text, post_text = split_think(full_text)
    pred = extract_boxed_raw(full_text)
    c_mv = is_correct_mv(full_text, p["gt_answer"]) if is_correct_mv else False
    if tok_encode is not None:
        tokens_think = len(tok_encode(think_text))
        tokens_post = len(tok_encode(post_text))
    else:
        tokens_post = max(0, int(tokens_total) - int(tokens_think))
    row = {
        "condition": cond,
        "test_idx": p["source_idx"],
        "benchmark": p.get("benchmark"),
        "problem_text": p["problem_text"],
        "level": p.get("level"),
        "subject": p.get("subject"),
        "gt_answer": p["gt_answer"],
        "predicted": pred,
        "sample_idx": sample_idx,
        "completion": full_text,
        "correct": bool(c_mv),
        "correct_mathverify": bool(c_mv),
        "tokens_total": int(tokens_total),
        "tokens_think": int(tokens_think),
        "tokens_post": int(tokens_post),
        "closed_think": (THINK_CLOSE in full_text),
        "temperature": 0.0,  # DEER hook runs greedy/deterministic
        "n_samples": n_samples,
        # --- DEER-specific ---
        "exited_early": bool(deer_meta.get("exited_early", False)),
        "exit_point": deer_meta.get("exit_point"),           # char offset in think text, or None
        "deer_confidence": deer_meta.get("confidence"),      # C at the accepted exit (or last probe)
        "exit_num_transitions": deer_meta.get("n_transitions_seen"),
        "hit_budget": bool(deer_meta.get("hit_budget", False)),
    }
    return row


def _mean(xs):
    xs = list(xs)
    return (sum(xs) / len(xs)) if xs else 0.0


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    mid = n // 2
    return float(xs[mid]) if (n % 2) else float((xs[mid - 1] + xs[mid]) / 2.0)


def _block(sub_rows):
    """One summary block (run_eval.summarize().block shape) from a list of rows.

    Pure Python (no numpy) so it is unit-testable without the ML stack; the values
    match run_eval's pandas-computed block for the shared keys.
    """
    n = len(sub_rows)
    tt = [r["tokens_total"] for r in sub_rows]
    tk = [r["tokens_think"] for r in sub_rows]
    return {
        "n_problems": int(n),
        "accuracy": float(_mean(1.0 if r["correct"] else 0.0 for r in sub_rows)),
        "tokens_total_mean": float(_mean(tt)),
        "tokens_total_median": _median(tt),
        "tokens_think_mean": float(_mean(tk)),
        "closed_think_frac": float(_mean(1.0 if r["closed_think"] else 0.0 for r in sub_rows)),
    }


def _deer_block(rows):
    """DEER-specific summary block: exit-rate + confidence stats + budget hits."""
    n = len(rows)
    conf_exit = [r["deer_confidence"] for r in rows
                 if r["exited_early"] and r["deer_confidence"] is not None]
    ntr = [r["exit_num_transitions"] for r in rows if r["exit_num_transitions"] is not None]
    return {
        "n_samples": int(n),
        "exit_rate": float(_mean(1.0 if r["exited_early"] else 0.0 for r in rows)) if n else 0.0,
        "budget_hit_frac": float(_mean(1.0 if r.get("hit_budget") else 0.0 for r in rows)) if n else 0.0,
        "mean_confidence_at_exit": (float(_mean(conf_exit)) if conf_exit else None),
        "mean_transitions_before_exit": (float(_mean(ntr)) if ntr else None),
    }


def build_summary(rows, cond, threshold):
    """probe_summary.json in run_eval.summarize() shape + a top-level 'deer' block.

    Keys per condition block: n_problems, accuracy, tokens_total_mean/median,
    tokens_think_mean, closed_think_frac, by_level. When cond != 'base' we emit BOTH a
    'base'-named alias and the condition block so downstream code keying on either finds it.
    """
    summary = {}
    s = _block(rows)
    by_lvl = []
    lvls = sorted({(r["level"] if r["level"] is not None else None) for r in rows},
                  key=lambda x: (x is None, x))
    for lvl in lvls:
        g = [r for r in rows if (r["level"] if r["level"] is not None else None) == lvl]
        by_lvl.append({
            "level": (None if lvl is None else int(lvl)),
            "n_problems": int(len(g)),
            "accuracy": float(_mean(1.0 if r["correct"] else 0.0 for r in g)),
            "tokens_total_median": _median([r["tokens_total"] for r in g]),
            "tokens_think_median": _median([r["tokens_think"] for r in g]),
        })
    s["by_level"] = by_lvl
    summary[cond] = s
    summary["deer"] = {**_deer_block(rows), "threshold": float(threshold), "condition": cond}
    return summary


# ---------------------------------------------------------------------------
# 2. MODEL-BACKED DEER DECODE LOOP (transformers) - not exercised by unit tests
# ---------------------------------------------------------------------------

def _softmax_maxprob(logits_row):
    """max_a softmax(logits)_a for a single next-token logit vector (torch tensor)."""
    import torch
    return torch.softmax(logits_row, dim=-1).max().item()


class DeerRunner:
    """Holds the model+tokenizer and runs the chunked DEER loop per prompt.

    Greedy decoding throughout (deterministic hook). The loop:
      1. generate up to --chunk-tokens more think tokens (stop at any transition marker
         or </think> or budget);
      2. if the running think text has an unprobed transition point, PROBE: append the
         forced-answer scaffold, greedily generate up to --trial-max-tokens, collect the
         per-token max-softmax probs, compute geometric-mean confidence;
      3. if confidence > λ -> ACCEPT the trial (exit early), else discard and continue;
      4. stop when the model closes </think> on its own, or the think budget is hit.
    """

    def __init__(self, model_name, adapter_path="", device=None, dtype=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dt = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dt).to(self.device)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.think_close_ids = self.tok.encode(THINK_CLOSE, add_special_tokens=False)

    def build_prompt(self, ptext):
        return self.tok.apply_chat_template(
            [{"role": "user", "content": USER_PROMPT_TEMPLATE.format(problem_text=ptext)}],
            tokenize=False, add_generation_prompt=True)

    def _gen_chunk(self, input_ids, max_new, stop_strings):
        """Greedy-generate up to max_new tokens, stopping on any stop_string. Returns
        (new_text, new_token_ids, hit_eos)."""
        torch = self.torch
        with torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new,
                do_sample=False,
                temperature=None, top_p=None, top_k=None,
                stop_strings=stop_strings,
                tokenizer=self.tok,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.tok.eos_token_id,
            )
        new_ids = out[0][input_ids.shape[1]:]
        new_text = self.tok.decode(new_ids, skip_special_tokens=False)
        hit_eos = (len(new_ids) > 0 and new_ids[-1].item() == self.tok.eos_token_id)
        return new_text, new_ids, hit_eos

    def _probe_confidence(self, prefix_ids, trial_max_tokens):
        """Append the forced-answer scaffold to prefix_ids, greedily generate the trial
        answer, and return (confidence, trial_text). Confidence = geom-mean of the
        per-generated-token max-softmax probabilities (the boxed answer tokens)."""
        torch = self.torch
        scaffold_ids = self.tok.encode(FORCED_ANSWER_SCAFFOLD, add_special_tokens=False)
        cur = torch.cat(
            [prefix_ids, torch.tensor([scaffold_ids], device=self.device)], dim=1)
        with torch.no_grad():
            out = self.model.generate(
                input_ids=cur,
                max_new_tokens=trial_max_tokens,
                do_sample=False,
                temperature=None, top_p=None, top_k=None,
                return_dict_in_generate=True,
                output_scores=True,
                stop_strings=["}", "\n\n", THINK_CLOSE],
                tokenizer=self.tok,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.tok.eos_token_id,
            )
        probs = [_softmax_maxprob(s[0]) for s in out.scores]
        gen_ids = out.sequences[0][cur.shape[1]:]
        trial_text = self.tok.decode(gen_ids, skip_special_tokens=False)
        return deer_confidence(probs), trial_text

    def run_one(self, ptext, threshold, max_think_tokens,
                chunk_tokens=256, trial_max_tokens=32):
        """Run DEER on one problem. Returns (full_completion_text, tokens_total,
        tokens_think, deer_meta)."""
        torch = self.torch
        prompt = self.build_prompt(ptext)
        base_ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        n_prompt = base_ids.shape[1]

        think_text = ""             # accumulated reasoning (excl. prompt, excl. tags)
        gen_ids = base_ids          # full running context
        probed = set()              # transition char-offsets already probed
        n_transitions_seen = 0
        meta = {"exited_early": False, "exit_point": None, "confidence": None,
                "n_transitions_seen": 0, "hit_budget": False}

        def think_tok_count():
            return len(self.tok.encode(think_text, add_special_tokens=False))

        while think_tok_count() < max_think_tokens:
            budget_left = max_think_tokens - think_tok_count()
            new_text, new_ids, hit_eos = self._gen_chunk(
                gen_ids, min(chunk_tokens, budget_left),
                stop_strings=list(DEER_TRANSITION_MARKERS) + [THINK_CLOSE])
            gen_ids = torch.cat([gen_ids, new_ids.unsqueeze(0)], dim=1)
            think_text += new_text

            # model closed </think> on its own -> natural stop, no early exit
            if THINK_CLOSE in new_text or hit_eos:
                break

            # any NEW transition point to probe?
            pts = find_transition_points(think_text)
            fresh = [pt for pt in pts if pt not in probed]
            if fresh:
                pt = fresh[-1]
                probed.add(pt)
                n_transitions_seen += 1
                conf, _trial = self._probe_confidence(gen_ids, trial_max_tokens)
                meta["confidence"] = conf
                if should_exit(conf, threshold):
                    meta.update(exited_early=True, exit_point=pt,
                                n_transitions_seen=n_transitions_seen)
                    break
            if new_ids.shape[0] == 0:  # model produced nothing (degenerate) -> stop
                break

        meta["n_transitions_seen"] = n_transitions_seen

        # Build the final completion. If we exited early, force the closing scaffold +
        # a full boxed answer; else the natural completion already contains </think>.
        if meta["exited_early"]:
            scaffold_ids = self.tok.encode(FORCED_ANSWER_SCAFFOLD, add_special_tokens=False)
            cur = torch.cat(
                [gen_ids, torch.tensor([scaffold_ids], device=self.device)], dim=1)
            ans_text, ans_ids, _ = self._gen_chunk(cur, trial_max_tokens * 2,
                                                   stop_strings=["\n\n", THINK_CLOSE])
            full_text = self.tok.decode(
                gen_ids[0][n_prompt:], skip_special_tokens=False) \
                + FORCED_ANSWER_SCAFFOLD + ans_text
            tokens_total = (gen_ids.shape[1] - n_prompt) + len(scaffold_ids) + ans_ids.shape[0]
        else:
            full_text = self.tok.decode(gen_ids[0][n_prompt:], skip_special_tokens=False)
            tokens_total = gen_ids.shape[1] - n_prompt
            if think_tok_count() >= max_think_tokens and THINK_CLOSE not in full_text:
                meta["hit_budget"] = True

        think_text_final, _ = split_think(full_text)
        tokens_think = len(self.tok.encode(think_text_final, add_special_tokens=False))
        return full_text, tokens_total, tokens_think, meta


# ---------------------------------------------------------------------------
# 3. MAIN
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True,
                    help="amc | aime24 | aime25 | math500 | math_hard | deepscaler")
    ap.add_argument("--adapter", default="",
                    help="LoRA adapter dir (peft); empty = base model (the paper's setup)")
    ap.add_argument("--threshold", type=float, default=0.95, help="DEER confidence λ")
    ap.add_argument("--max-think-tokens", type=int, default=16384)
    ap.add_argument("--n-samples", type=int, default=1,
                    help="DEER is greedy/deterministic; n>1 duplicates (kept for schema).")
    ap.add_argument("--out-dir", required=True,
                    help="dir for probe_results.jsonl + probe_summary.json")
    ap.add_argument("--run-tag", default="", help="recorded in summary; out dir usually ends with it")
    ap.add_argument("--chunk-tokens", type=int, default=256,
                    help="think tokens generated per step before checking for a transition")
    ap.add_argument("--trial-max-tokens", type=int, default=32,
                    help="max tokens for the probed trial answer (the boxed value)")
    ap.add_argument("--hf-id", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--filter-json", default=None,
                    help="subset benchmark to kept_source_indices (holdout100 surface)")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N problems")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-model", action="store_true",
                    help="plumbing check: skip model load/generation (load+grade only)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from benchmarks import load_benchmark
    problems, meta = load_benchmark(args.benchmark, hf_id=args.hf_id, split=args.split,
                                    limit=args.limit, filter_json=args.filter_json)
    print(f"benchmark={args.benchmark}  {meta}  -> {len(problems)} problems")
    print(f"DEER: threshold(λ)={args.threshold}  max_think={args.max_think_tokens}  "
          f"markers={DEER_TRANSITION_MARKERS}  adapter='{args.adapter or 'base'}'")

    is_correct_mv = is_correct_mv_factory()

    if args.no_model:
        print("--no-model: skipping generation (plumbing check only)")
        return

    cond = "base" if not args.adapter else (Path(args.adapter).parent.name or "adapter")
    runner = DeerRunner(MODEL_NAME, adapter_path=args.adapter, device=args.device)
    print(f"model loaded on {runner.device}; condition='{cond}'")

    rows = []
    t0 = time.time()
    for i, p in enumerate(problems):
        for si in range(args.n_samples):
            full_text, tt, tk, dmeta = runner.run_one(
                p["problem_text"], args.threshold, args.max_think_tokens,
                chunk_tokens=args.chunk_tokens, trial_max_tokens=args.trial_max_tokens)
            rows.append(make_row(cond, p, full_text, tt, tk, si, is_correct_mv,
                                 args.n_samples, dmeta))
        if (i + 1) % 10 == 0 or (i + 1) == len(problems):
            ex = sum(1 for r in rows if r["exited_early"]) / max(1, len(rows))
            print(f"  [{i+1}/{len(problems)}] rows={len(rows)} exit_rate={ex:.2f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    (out_dir / "probe_results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    summary = build_summary(rows, cond, args.threshold)
    if args.run_tag:
        summary["run_tag"] = args.run_tag
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2))

    b = summary[cond]
    d = summary["deer"]
    print("\n=== DEER summary ===")
    print(f"  {cond:<20s} n={b['n_problems']:>4d}  acc={b['accuracy']:.3f}  "
          f"tok_total_mean={b['tokens_total_mean']:.0f}  tok_think={b['tokens_think_mean']:.0f}  "
          f"closed={b['closed_think_frac']:.2f}")
    print(f"  DEER λ={d['threshold']}  exit_rate={d['exit_rate']:.2f}  "
          f"budget_hit={d['budget_hit_frac']:.2f}  "
          f"mean_conf@exit={d['mean_confidence_at_exit']}")
    print(f"\nwrote {len(rows)} rows -> {out_dir}/probe_results.jsonl + probe_summary.json")


if __name__ == "__main__":
    main()
