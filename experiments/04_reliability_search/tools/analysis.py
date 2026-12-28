"""Mean over seeds and paired bootstrap over queries. Usage: python -m tools.analysis --out outputs --seeds 0 1 2 3 4"""
import argparse, json
from pathlib import Path
import numpy as np

COMPARISONS = [("fuzzy", "none"), ("fuzzy", "mean"), ("fuzzy", "logistic"), ("fuzzy", "hard"), ("mean", "none"), ("logistic", "none"), ("hard", "none")]


def load(out, seeds):
    data = {}
    for s in seeds:
        z = np.load(Path(out) / f"seed{s}" / "per_query.npz")
        for k in z.files:
            kind, rate, method, what = k.split("|")
            v = 1.0 / z[k].astype(float) if what == "rank" else z[k].astype(float)
            data.setdefault((kind, float(rate), method, "mrr" if what == "rank" else "bad"), []).append(v)
    return {k: np.stack(v) for k, v in data.items()}                       # [seeds, queries]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs"); p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = p.parse_args()
    data = load(a.out, a.seeds)
    n = next(iter(data.values())).shape[1]
    # a fact asked in both directions is one unit: rows i and i + n/2
    half = n // 2
    draws = np.random.default_rng(0).multinomial(half, np.full(half, 1 / half), size=2000) / half
    lines, out = [], {"n_queries": n, "seeds": a.seeds, "means": [], "differences": []}
    for (kind, rate, method, what), v in sorted(data.items()):
        per_seed = v.mean(1)
        out["means"].append({"kind": kind, "rate": rate, "method": method, "metric": what, "mean": per_seed.mean(), "sd_seeds": per_seed.std(ddof=1) if len(per_seed) > 1 else None})
    for kind, rate in sorted({k[:2] for k in data}):
        for x, y in COMPARISONS:
            for what in ("mrr", "bad"):
                d = data[kind, rate, x, what] - data[kind, rate, y, what]
                unit = d.mean(0).reshape(2, half).mean(0)
                lo, hi = np.percentile(draws @ unit, [2.5, 97.5])
                out["differences"].append({"kind": kind, "rate": rate, "a": x, "b": y, "metric": what, "diff": unit.mean(), "ci": [lo, hi], "seeds_same_sign": int((np.sign(d.mean(1)) == np.sign(unit.mean())).sum())})
    (Path(a.out) / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    get = {(m["kind"], m["rate"], m["method"], m["metric"]): m["mean"] for m in out["means"]}
    for what in ("mrr", "bad"):
        lines += ["", f"## {what}", "| kind | rate | none | hard | mean | fuzzy | logistic |", "|---|---|---|---|---|---|---|"]
        for kind, rate in sorted({k[:2] for k in data}):
            lines.append(f"| {kind} | {rate:.0%} | " + " | ".join(f"{100 * get[kind, rate, m, what]:.2f}" for m in ("none", "hard", "mean", "fuzzy", "logistic")) + " |")
    lines += ["", "## differences (percentage points, 95% CI, seeds with the same sign)", "| kind | rate | a - b | metric | diff | CI | seeds |", "|---|---|---|---|---|---|---|"]
    for d in out["differences"]:
        lines.append(f"| {d['kind']} | {d['rate']:.0%} | {d['a']} - {d['b']} | {d['metric']} | {100 * d['diff']:+.2f} | [{100 * d['ci'][0]:+.2f}, {100 * d['ci'][1]:+.2f}] | {d['seeds_same_sign']}/{len(a.seeds)} |")
    (Path(a.out) / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
