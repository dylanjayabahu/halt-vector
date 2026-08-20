"""Aggregate the steering KNOB test across shards (CPU, seconds).

Reads steer_{source}.shard*.jsonl for each requested source, and for each (source, alpha) reports median /
mean think-tokens, %terminated (closed </think> vs hit the cap), accuracy, and mean backtracks. The headline
number is rho(alpha, think_tokens) - Spearman across the whole sweep: strongly NEGATIVE => the knob works
(more +alpha -> shorter thinking). Compares the math axis against the `game` negative control.

  python analyze_steer.py --dir /vol/value_axis --sources math_lockon,game --out-json steer_summary.json
"""
import argparse, glob, json
from pathlib import Path


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="dir holding steer_{source}.shard*.jsonl (or steer_{source}.jsonl)")
    ap.add_argument("--sources", default="math_lockon,game", help="comma list of axis sources to compare")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    summary = {}

    for source in args.sources.split(","):
        files = sorted(glob.glob(str(d / f"steer_{source}.shard*.jsonl"))) or \
                ([str(d / f"steer_{source}.jsonl")] if (d / f"steer_{source}.jsonl").exists() else [])
        if not files:
            print(f"\n[{source}] no steer_{source}.shard*.jsonl found - skipping")
            continue
        recs = [json.loads(l) for f in files for l in open(f)]
        alphas = sorted({r["alpha"] for r in recs})
        n_prob = len({r["test_idx"] for r in recs})
        print(f"\n================  SOURCE: {source}  ({len(recs)} gens, {n_prob} problems, layer "
              f"{recs[0].get('layer')})  ================")
        print("  alpha | n  | med think_tok | mean think_tok | %terminated | accuracy | mean backtracks")
        print("  ------+----+---------------+----------------+-------------+----------+----------------")
        per_alpha = {}
        for a in alphas:
            g = [r for r in recs if r["alpha"] == a]
            tt = sorted(r["think_tokens"] for r in g)
            med = tt[len(tt) // 2]
            mean = sum(tt) / len(tt)
            term = sum(r["terminated"] for r in g) / len(g)
            acc = sum(r["correct"] for r in g) / len(g)
            bt = sum(r["n_backtracks"] for r in g) / len(g)
            per_alpha[a] = {"n": len(g), "med_think": med, "mean_think": mean, "pct_terminated": term,
                            "accuracy": acc, "mean_backtracks": bt}
            print(f"  {a:+5.0f} | {len(g):>2} | {med:>13.0f} | {mean:>14.1f} | {term:>10.2%} | "
                  f"{acc:>7.2%} | {bt:>14.2f}")
        rho = spearman([r["alpha"] for r in recs], [r["think_tokens"] for r in recs])
        rho_bt = spearman([r["alpha"] for r in recs], [r["n_backtracks"] for r in recs])
        print(f"  rho(alpha, think_tokens) = {rho:+.3f}   (strongly NEGATIVE => knob works: +a shortens thinking)")
        print(f"  rho(alpha, backtracks)   = {rho_bt:+.3f}   (paper: +a should reduce backtracking)")
        summary[source] = {"n_gens": len(recs), "n_problems": n_prob, "layer": recs[0].get("layer"),
                           "rho_alpha_think": rho, "rho_alpha_backtracks": rho_bt, "per_alpha": per_alpha}

    print("\nREAD: math_lockon rho(alpha,think) strongly negative + game control ~0 => the value axis is a CAUSAL "
          "length knob on our model (the knob test answered). If math ~0 too, steering this axis does NOT move "
          "overthinking here (knob question negative).")
    if args.out_json:
        json.dump(summary, open(Path(args.dir) / args.out_json, "w"), indent=2)
        print(f"\n[persisted -> {Path(args.dir) / args.out_json}]")


if __name__ == "__main__":
    main()
