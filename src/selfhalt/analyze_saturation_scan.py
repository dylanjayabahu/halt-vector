"""Local analysis of `live_sat_diagnostic_modal.saturation_scan` output.

Joins the per-rollout saturation scan (uncapped first P(gt)>=tau crossing) with
FIXED-grader correctness (wrapped gold; the scan does not grade, and the cached
probe_results `correct` field is the buggy full-completion grade)
and splits the WRONG-at-end pool into:

  * talk-out      : saturated (reached P(gt)>=tau) then wrong  -> RECOVERABLE by a
                    saturation reward (the prize).
  * genuine-fail  : fully scanned, never saturated, wrong      -> NOT recoverable.
  * undetermined  : unsaturated but scan hit max_chunks         -> ambiguous (should
                    be ~0 when scan is uncapped).

This is the gate measurement: a large RECOVERABLE pool on hard levels keeps
the saturation-reward approach viable; a pool dominated by genuine failures kills it.

Usage:
    python analyze_saturation_scan.py <scan.jsonl> <probe_results.jsonl>
"""
import argparse
import collections
import json
import re

from math_verify import parse as mv_parse, verify as mv_verify

BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")


def wrap_gold(gt):
    s = str(gt).strip()
    return s if (s.startswith("$") or s.startswith("\\boxed")) else f"${s}$"


def graded_correct(completion, gt):
    try:
        return bool(mv_verify(mv_parse(wrap_gold(gt)), mv_parse(completion or "")))
    except Exception:
        return False


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", help="live_sat_scan/<part>.jsonl")
    ap.add_argument("probe", help="probe_results.jsonl (for fixed-grader correctness)")
    args = ap.parse_args()

    corr = {}
    for r in (json.loads(l) for l in open(args.probe)):
        corr[(r["test_idx"], r.get("sample_idx"))] = graded_correct(
            r.get("completion"), r.get("gt_answer"))

    scan = [json.loads(l) for l in open(args.scan)]
    n = len(scan)
    acc = sum(1 for s in scan if corr.get((s["test_idx"], s.get("sample_idx")))) / n

    # Per-level tallies of the wrong-at-end pool.
    lvl = collections.defaultdict(lambda: collections.Counter())
    talk_tails = []
    for s in scan:
        k = (s["test_idx"], s.get("sample_idx"))
        ok = corr.get(k, False)
        c = lvl[s["level"]]
        c["n"] += 1
        if ok:
            continue
        c["wrong"] += 1
        if s["rollout_saturated"]:
            c["talk_out"] += 1
            if s.get("s_live_token") is not None and s.get("L_think"):
                talk_tails.append(max(0, s["L_think"] - s["s_live_token"]))
        elif s["n_chunks"] <= s["scored_chunks"]:
            c["genuine_fail"] += 1
        else:
            c["undetermined"] += 1

    tot = collections.Counter()
    for c in lvl.values():
        tot.update(c)

    print(f"rollouts: {n}   corrected accuracy: {acc:.3f}   wrong-at-end pool: "
          f"{tot['wrong']}/{n} = {tot['wrong']/n:.1%}")
    print("\nWRONG-AT-END POOL split (the gate):")
    print(f"  talk-out (saturated->wrong, RECOVERABLE): {tot['talk_out']}/{n} = "
          f"{tot['talk_out']/n:.1%}  ({tot['talk_out']}/{tot['wrong']}="
          f"{tot['talk_out']/max(tot['wrong'],1):.0%} of wrong)")
    print(f"  genuine-fail (never saturated, fully scanned): {tot['genuine_fail']}/{n} = "
          f"{tot['genuine_fail']/n:.1%}")
    print(f"  undetermined (scan hit cap): {tot['undetermined']}/{n}  "
          f"(should be ~0 if scan uncapped)")
    if talk_tails:
        print(f"  talk-out harmful tail (think tok after crossing): "
              f"median={median(talk_tails):.0f}")

    # Per-level table. AMC/AIME have no difficulty levels (level=None) -> a
    # single "-" row; only MATH splits into 1-5. Format the level as a string so
    # None doesn't blow up the f-string (the bug that crashed the first runs).
    levels = sorted(lvl, key=lambda x: (x is None, x))
    if levels == [None]:
        print("\n(no per-level breakdown - this benchmark has no difficulty levels)")
    else:
        print("\nby level (talk-out=recoverable, gf=genuine-fail):")
        print(f"  {'lvl':<5} {'n':>4} {'wrong':>6} {'talk-out':>9} {'gf':>5} {'undet':>6}")
        for L in levels:
            c = lvl[L]
            lbl = "-" if L is None else f"L{L}"
            print(f"  {lbl:<5} {c['n']:>4} {c['wrong']:>6} {c['talk_out']:>9} "
                  f"{c['genuine_fail']:>5} {c['undetermined']:>6}")


if __name__ == "__main__":
    main()
