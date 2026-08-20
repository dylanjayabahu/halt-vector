"""Build + validate a value axis on DeepSeek-R1-Distill-Qwen-7B.

Three contrast sources (run once each; --source):
  game         : Axis-G (PRIMARY, domain-independent) - within the first post-discovery paragraph of each
                 ICRL conversation, post-criterion-satisfying tokens (pos) vs pre (neg). [gen_icrl_data.py]
  math_outcome : Axis-M (ablation, domain-specific) - between rollouts: mean over CORRECT rollouts' answer
                 tokens (pos) minus mean over INCORRECT (neg). Outcome-grounded, NOT B_end-grounded.
  oracle       : Axis-O (explicitly CIRCULAR ceiling) - within each rollout, post-B_end tokens vs
                 pre-B_start tokens (needs budget_ref.json). NEVER cited as validation; ceiling only.

All construction is difference-of-means (value_axis_core); validation = held-out AUROC per layer (Fig 2a),
pick the best layer. Writes value_axis/axis_{source}.npy ([n_layers,hidden]) + validation_{source}.json.

  python build_value_axis.py --source game --in /vol/value_axis/icrl_conversations.jsonl \
      --out /vol/value_axis
  python build_value_axis.py --source math_outcome --in /vol/base_amc_8k/probe_results.jsonl \
      --out /vol/value_axis
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parent))
import value_axis_core as V
import rewards as R

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"


# ---------------------------------------------------------------------------
# Tokenize text once, return (input_ids[1,seq], offset_mapping) on device.
# ---------------------------------------------------------------------------
def encode(tok, text, device, max_len=8192):
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_len)
    ids = torch.tensor([enc["input_ids"]], device=device)
    return ids, enc["offset_mapping"]


def render_chat(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def locate_row(tok, r):
    """Return (text, lo, hi, split): the rendered text + the [lo,hi) contrast span and
    its pre/post split char. Robust to the DeepSeek-R1 chat template STRIPPING
    <think>...</think> from assistant turns - math rows (render=="think") are rendered
    as user-prompt(+gen-prompt) + RAW thinking, so the reasoning is present verbatim
    (mirrors rewards._build_chat_prefix). Game rows keep apply_chat_template (their
    assistant paragraph has no think block to strip). Returns None if the span is lost."""
    fpd = r["first_post_discovery"]
    cpos = max(fpd.get("criterion_char_pos", 0), 0)
    body = fpd["para_text"]
    if r.get("render") == "think":
        prefix = tok.apply_chat_template([{"role": "user", "content": r["problem_text"]}],
                                         tokenize=False, add_generation_prompt=True)
        text = prefix + body
        lo = len(prefix)
        return text, lo, lo + len(body), lo + cpos
    text = render_chat(tok, r["messages"])
    p0 = text.find(body)
    if p0 < 0:
        return None
    return text, p0, p0 + len(body), p0 + cpos


# ===========================================================================
# SOURCE: game  (Axis-G) - within-item pre/post-criterion contrast
# ===========================================================================
def run_game(model, tok, rows, device, window=0, kind_filter="all"):
    construct_diffs = []
    val = {"scores": {}, "labels": []}              # per-layer concatenated token projections, + labels
    nL = V.n_layers_of(model)
    val["scores"] = {l: [] for l in range(nL)}

    if kind_filter != "all":                         # build the axis from one criterion kind only
        rows = [r for r in rows if r.get("kind") == kind_filter]
        print(f"[game] kind-filter={kind_filter}: {len(rows)} rows kept")

    from collections import Counter
    drop_para, drop_split = 0, 0
    drop_by_crit = Counter()                         # which criteria yield degenerate (empty-pre/post) contrasts
    n_construct = n_heldout = 0
    for r in rows:
        loc = locate_row(tok, r)
        if loc is None:
            drop_para += 1
            continue
        text, lo, hi, split = loc
        ids, offs = encode(tok, text, device)
        pre, post = V.split_indices_at(offs, lo, hi, split)
        if window > 0:                               # sharpen the contrast to +/-window tokens around the criterion
            pre, post = pre[-window:], post[:window]
        if not pre or not post:
            drop_split += 1
            drop_by_crit[r.get("criterion", "?")] += 1
            continue
        hidden = V.all_layer_hidden(model, ids)     # [nL] x [seq,hidden]
        if r["split"] == "construct":
            construct_diffs.append(V.per_item_diff(hidden, post, pre)); n_construct += 1
        else:                                        # heldout -> stash for the validation pass below
            r["_hidden"] = hidden; r["_pre"] = pre; r["_post"] = post
            r["_kind"] = r.get("kind", "?"); n_heldout += 1
    print(f"[game] yield: construct={n_construct} heldout={n_heldout}  "
          f"dropped: para-not-found={drop_para} empty-pre/post={drop_split} (of {len(rows)})")
    if drop_by_crit:
        top = ", ".join(f"{c[:30]}:{n}" for c, n in drop_by_crit.most_common(5))
        print(f"[game] degenerate-contrast criteria (start-of-paragraph triggers): {top}")
    axis = V.accumulate_axis(construct_diffs)        # [nL, hidden]
    axis_unit = V.unit(axis, axis=-1)

    # validation pass on held-out conversations
    for r in rows:
        if r.get("split") != "heldout" or "_hidden" not in r:
            continue
        for l in range(nL):
            proj = V.project_tokens(r["_hidden"][l], axis_unit[l])
            val["scores"][l].extend(list(proj[r["_post"]]) + list(proj[r["_pre"]]))
        val["labels"].extend([1] * len(r["_post"]) + [0] * len(r["_pre"]))
    aurocs = [V.auroc(val["scores"][l], val["labels"]) for l in range(nL)]

    # diagnostic: AUROC at the best layer split by criterion kind (is semantic localization the drag?)
    bl = V.best_layer(aurocs)
    by_kind = {}
    for r in rows:
        if r.get("split") != "heldout" or "_hidden" not in r:
            continue
        proj = V.project_tokens(r["_hidden"][bl], axis_unit[bl])
        d = by_kind.setdefault(r.get("_kind", "?"), {"s": [], "y": []})
        d["s"].extend(list(proj[r["_post"]]) + list(proj[r["_pre"]]))
        d["y"].extend([1] * len(r["_post"]) + [0] * len(r["_pre"]))
    bk = "  ".join(f"{k}={V.auroc(v['s'], v['y']):.3f}(n={len(v['y'])})" for k, v in sorted(by_kind.items()))
    print(f"[game] window={window}  best layer {bl} AUROC by kind: {bk}")
    return axis, aurocs


# ===========================================================================
# SOURCE: math_lockon (Axis-M lock-on) - WITHIN-rollout pre/post the "answer locks on"
# ===========================================================================
# The between-item math_outcome axis is surface-confounded (AUROC ~0.96 FLAT from
# layer 0 = reads length/problem, not an internal value feature). This builds the
# math axis the SAME positional way as the game: inside one correct rollout, the
# "criterion" is the chunk where the forced answer first becomes and stays correct
# (P(gt) >= tau). Post-lock-on tokens (pos) vs pre (neg), within the same rollout -
# so problem/length are held fixed on both sides. Reuses run_game by reshaping rows.
def _lockon_rows(probe_rows, scan_path, tau=0.9):
    """Join probe rollouts to their decoder-scan P(gt) trajectory; for each CORRECT
    rollout find the lock-on chunk (first k with p_gt[k]>=tau that stays >=tau) and
    emit a game-shaped row (para_text = full thinking, criterion_char_pos = lock-on
    char offset). Returns rows run_game can build from directly."""
    scan = {}
    for s in (json.loads(l) for l in open(scan_path)):
        scan[(s.get("test_idx"), s.get("sample_idx"))] = s.get("p_gt") or []
    rows, n_corr, n_locked = [], 0, 0
    for j, r in enumerate(probe_rows):
        comp, gt, ptext = r.get("completion"), r.get("gt_answer"), r.get("problem_text")
        if comp is None or gt is None or ptext is None:
            continue
        if not R.is_correct_mathverify(comp, gt):       # lock-on only well-defined for rollouts that get it right
            continue
        n_corr += 1
        p_gt = scan.get((r.get("test_idx"), r.get("sample_idx")))
        if not p_gt:
            continue
        thinking, _ = R.split_think(comp)
        chunks = R.split_thinking_into_chunks(thinking)
        if not chunks:
            continue
        # lock-on chunk L: first k reaching tau and staying >= tau (mirrors est_threshold)
        L = None
        for k in range(min(len(p_gt), len(chunks))):
            v = p_gt[k]
            if isinstance(v, (int, float)) and v == v and v >= tau:
                rest = [x for x in p_gt[k:] if isinstance(x, (int, float)) and x == x]
                if rest and min(rest) >= tau:
                    L = k; break
        if L is None or L == 0:                          # never locks, or locked from the start (empty pre)
            continue
        # char offset of chunk L's start within `thinking` (chunks are .strip()'d substrings)
        cursor, cpos = 0, None
        for k in range(L + 1):
            hit = thinking.find(chunks[k], cursor)
            if hit < 0:
                cpos = None; break
            if k == L:
                cpos = hit
            cursor = hit + len(chunks[k])
        if cpos is None:
            continue
        n_locked += 1
        rows.append({
            "render": "think",                          # render as prompt + RAW thinking (template strips <think>)
            "problem_text": ptext,
            "first_post_discovery": {"para_text": thinking, "criterion_char_pos": cpos},
            "split": "construct" if ((r.get("test_idx", 0) * 7 + (r.get("sample_idx") or 0)) % 3) else "heldout",
            "kind": "math", "criterion": "math_lockon",
        })
    print(f"[math_lockon] correct rollouts={n_corr}  with-scan-and-locked={n_locked}  (tau={tau})")
    return rows


# ===========================================================================
# SOURCE: math_outcome (Axis-M) - between-item correct vs incorrect
# ===========================================================================
def _completion_token_idx(tok, problem, completion, device):
    text = render_chat(tok, [{"role": "user", "content": problem},
                             {"role": "assistant", "content": completion}])
    p0 = text.find(completion[:200])                 # locate the assistant completion span
    ids, offs = encode(tok, text, device)
    if p0 < 0:
        idx = list(range(len(offs)))
    else:
        idx = V.token_indices_in_char_span(offs, p0, len(text))
    return ids, idx


def run_math_outcome(model, tok, rows, device, heldout_frac=0.33, seed=17):
    rng = np.random.RandomState(seed)
    nL = V.n_layers_of(model)
    pos_sum = [np.zeros(model.config.hidden_size) for _ in range(nL)]
    neg_sum = [np.zeros(model.config.hidden_size) for _ in range(nL)]
    npos = nneg = 0
    held = []                                        # (mean_proj_placeholder, label) computed after axis
    is_held = rng.rand(len(rows)) < heldout_frac

    cache = []
    for j, r in enumerate(rows):
        comp, gt, prob = r.get("completion"), r.get("gt_answer"), r.get("problem_text")
        if comp is None or gt is None or prob is None:
            continue
        y = 1 if R.is_correct_mathverify(comp, gt) else 0
        ids, idx = _completion_token_idx(tok, prob, comp, device)
        if not idx:
            continue
        hidden = V.all_layer_hidden(model, ids)
        means = [hidden[l][idx].mean(0) for l in range(nL)]   # [nL] x [hidden]
        if is_held[j]:
            cache.append((means, y))
        else:
            tgt_sum = pos_sum if y == 1 else neg_sum
            for l in range(nL):
                tgt_sum[l] += means[l]
            if y == 1: npos += 1
            else:      nneg += 1
    axis = np.stack([pos_sum[l] / max(npos, 1) - neg_sum[l] / max(nneg, 1) for l in range(nL)], 0)
    axis_unit = V.unit(axis, axis=-1)
    # validation: per held-out rollout, mean projection over its tokens -> classify correct vs incorrect
    scores = {l: [] for l in range(nL)}; labels = []
    for means, y in cache:
        for l in range(nL):
            scores[l].append(float(means[l] @ axis_unit[l] / (np.linalg.norm(means[l]) + 1e-8)))
        labels.append(y)
    aurocs = [V.auroc(scores[l], labels) for l in range(nL)]
    return axis, aurocs


# ===========================================================================
# SOURCE: oracle (Axis-O) - within-rollout post-B_end vs pre-B_start (CIRCULAR ceiling)
# ===========================================================================
def run_oracle(model, tok, rows, budget_ref, device):
    nL = V.n_layers_of(model)
    diffs, val_scores, val_labels = [], {l: [] for l in range(nL)}, []
    for i, r in enumerate(rows):
        comp, prob = r.get("completion"), r.get("problem_text")
        ti = r.get("test_idx")
        b = budget_ref.get(str(ti)) or budget_ref.get(ti)
        if comp is None or prob is None or not b:
            continue
        thinking, _ = R.split_think(comp)
        # token positions of the thinking; split by B_start / B_end token counts
        text = render_chat(tok, [{"role": "user", "content": prob}, {"role": "assistant", "content": comp}])
        t0 = text.find(thinking[:200])
        if t0 < 0:
            continue
        ids, offs = encode(tok, text, device)
        think_idx = V.token_indices_in_char_span(offs, t0, t0 + len(thinking))
        if len(think_idx) < 4:
            continue
        b_start, b_end = int(b.get("B_start", 0)), int(b.get("B_end", 0))
        # approximate token split by think-token counts (B_* are token positions within thinking)
        pre = think_idx[:min(b_start, len(think_idx))] if b_start else think_idx[: len(think_idx)//3]
        post = think_idx[min(b_end, len(think_idx)-1):] if b_end else think_idx[2*len(think_idx)//3:]
        if not pre or not post:
            continue
        hidden = V.all_layer_hidden(model, ids)
        if i % 3:                                    # construct vs held-out split (~2/3 construct)
            diffs.append(V.per_item_diff(hidden, post, pre))
        else:
            r["_hidden"], r["_pre"], r["_post"] = hidden, pre, post
    axis = V.accumulate_axis(diffs); axis_unit = V.unit(axis, axis=-1)
    for r in rows:
        if "_hidden" not in r:
            continue
        for l in range(nL):
            proj = V.project_tokens(r["_hidden"][l], axis_unit[l])
            val_scores[l].extend(list(proj[r["_post"]]) + list(proj[r["_pre"]]))
        val_labels.extend([1]*len(r["_post"]) + [0]*len(r["_pre"]))
    aurocs = [V.auroc(val_scores[l], val_labels) for l in range(nL)]
    return axis, aurocs


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["game", "math_outcome", "math_lockon", "oracle"])
    ap.add_argument("--in", dest="inp", required=True, help="icrl_conversations.jsonl OR probe_results.jsonl")
    ap.add_argument("--out", required=True, help="output dir (value_axis/)")
    ap.add_argument("--budget-ref", default=None, help="budget_ref.json (oracle source only)")
    ap.add_argument("--scan", default=None, help="decoder_scan*.jsonl with per-chunk p_gt (math_lockon source)")
    ap.add_argument("--lockon-tau", type=float, default=0.9, help="P(gt) lock-on threshold (math_lockon source)")
    ap.add_argument("--contrast-window", type=int, default=0,
                    help="game source: if >0, contrast only +/-N tokens around the criterion (sharper than "
                         "whole-paragraph halves; closer to the paper's short spans). 0 = whole halves.")
    ap.add_argument("--kind", default="all", choices=["all", "semantic", "syntactic"],
                    help="game source: build the axis from one criterion kind only. semantic = LLM-judged "
                         "discovery moments (the cleaner 'on-track' construct); syntactic = surface rules.")
    ap.add_argument("--limit", type=int, default=0, help="cap items (smoke)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp)]
    if args.limit:
        rows = rows[:args.limit]
    print(f"source={args.source}  items={len(rows)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda",
                                                 trust_remote_code=True).eval()   # transformers 4.48.3: torch_dtype, not dtype
    device = next(model.parameters()).device
    t0 = time.time()

    if args.source == "game":
        axis, aurocs = run_game(model, tok, rows, device, window=args.contrast_window, kind_filter=args.kind)
    elif args.source == "math_lockon":
        if not args.scan:
            raise SystemExit("--scan <decoder_scan*.jsonl> required for math_lockon (needs per-chunk p_gt)")
        lr = _lockon_rows(rows, args.scan, tau=args.lockon_tau)     # reshape -> game-row positional contrast
        axis, aurocs = run_game(model, tok, lr, device, window=args.contrast_window, kind_filter="all")
    elif args.source == "math_outcome":
        axis, aurocs = run_math_outcome(model, tok, rows, device)
    else:
        bref = json.load(open(args.budget_ref)) if args.budget_ref else {}
        axis, aurocs = run_oracle(model, tok, rows, bref, device)

    bl = V.best_layer(aurocs)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    # canonical name axis_{source}.npy; game variants (kind!=all) get a suffix so they don't clobber it
    tag = f"_{args.kind}" if (args.source == "game" and args.kind != "all") else ""
    np.save(out / f"axis_{args.source}{tag}.npy", axis)
    json.dump({"source": args.source, "kind": args.kind, "best_layer": bl, "best_auroc": aurocs[bl],
               "auroc_by_layer": aurocs, "n_items": len(rows), "hidden": int(axis.shape[1])},
              (out / f"validation_{args.source}{tag}.json").open("w"), indent=2)
    print(f"[{args.source}] best layer {bl}: AUROC {aurocs[bl]:.3f}  ({time.time()-t0:.0f}s)")
    print("  AUROC by layer: " + " ".join(f"{l}:{a:.2f}" for l, a in enumerate(aurocs)))
    print(f"  wrote axis_{args.source}{tag}.npy [{axis.shape}] + validation_{args.source}{tag}.json -> {out}")
    if aurocs[bl] != aurocs[bl] or aurocs[bl] < 0.90 and args.source == "game":
        print("  ⚠️ Axis-G best AUROC < 0.90 - gate NOT cleared. Inspect before proceeding.")


if __name__ == "__main__":
    main()
