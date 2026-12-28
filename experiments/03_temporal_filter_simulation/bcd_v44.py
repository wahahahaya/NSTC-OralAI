"""Parts B, C, D for v4.4 (planning only; assumptions, not data)."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import brentq
from scipy.stats import t as tdist, norm
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "validate_sample_size.py")).read().split("out = []")[0])   # delong_z, power

def part_b(job):
    rate, rho = job; e = round(1000 * rate); n = 1000 - e
    p = lambda g: power(e, n / e + 1e-9, 0.70, g, rho, sims=4000, seed=1)
    curve = {}
    for g in np.arange(0.02, 0.2, 0.005):
        curve[round(float(g), 3)] = p(g)
        if curve[round(float(g), 3)] >= 0.8: break
    rng = np.random.default_rng(2); mu = np.sqrt(2) * norm.ppf(0.70); d = []
    def auc(x, y): r = np.argsort(np.argsort(np.r_[x, y])) + 1; return (r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y))
    for _ in range(1500):
        a = rng.standard_normal(e); b = rho * a + np.sqrt(1 - rho**2) * rng.standard_normal(e)
        c = rng.standard_normal(n); f = rho * c + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        d.append(auc(b + mu, f) - auc(a + mu, c))
    return dict(rate=rate, events=e, rho=rho, gain80=round(float(g), 3), power_at_gain=round(p(g), 3), power_at_005=round(p(0.05), 3), ci_half_at_zero=round(1.96 * float(np.std(d)), 3), type1=round(p(0.0), 3))

SD = dict(reader=0.4, case=1.0, reader_cond=0.25, case_cond=0.6)                  # assumed values, from an earlier planning script (not included here)
TOTAL = np.sqrt(sum(v**2 for v in SD.values())); NOISE = np.random.default_rng(0).standard_normal(400000) * TOTAL
def intercept(p): return brentq(lambda m: (1 / (1 + np.exp(-(m + NOISE)))).mean() - p, -8, 8)

def study(readers, cases, gain, sims, seed, base=0.65, block=2000):
    """Rejection rates: random = readers and cases random; fixed = cases random only.
    'these' = reader x condition effects centred, so the average gain of exactly these readers is the planted gain;
    'pop' = reader x condition effects drawn from a population of dentists."""
    rng = np.random.default_rng([seed, readers, cases, round(gain * 1000)]); mb, mc = intercept(base), intercept(base + gain)
    hit = dict(random_pop=0, fixed_these=0, fixed_pop=0); half = dict(random=[], fixed=[]); left = sims
    while left > 0:
        s = min(block, left); left -= s
        common = rng.standard_normal((s, readers, 1)) * SD["reader"] + rng.standard_normal((s, 1, cases)) * SD["case"]
        rc = rng.standard_normal((2, s, readers, 1)) * SD["reader_cond"]; cc = rng.standard_normal((2, s, 1, cases)) * SD["case_cond"]; u = rng.random((2, s, readers, cases))
        for kind in ("pop", "these"):
            r = rc if kind == "pop" else (rc - rc.mean(2, keepdims=True)) * np.sqrt(readers / (readers - 1))
            y = [u[j] < 1 / (1 + np.exp(-(m + common + r[j] + cc[j]))) for j, m in enumerate((mb, mc))]
            d = y[1].astype(float) - y[0]; g = d.mean((1, 2)); rm, cm = d.mean(2), d.mean(1)
            se = cm.std(1, ddof=1) / np.sqrt(cases); crit = tdist.ppf(0.975, cases - 1)
            hit["fixed_" + kind] += (np.abs(g) > crit * se).sum()
            if kind == "these": half["fixed"].append(crit * se)
            else:
                msr = cases * ((rm - g[:, None])**2).sum(1) / (readers - 1); msc = readers * ((cm - g[:, None])**2).sum(1) / (cases - 1)
                mse = ((d - rm[:, :, None] - cm[:, None] + g[:, None, None])**2).sum((1, 2)) / ((readers - 1) * (cases - 1))
                v = np.maximum(msr + msc - mse, np.maximum(msr, msc)); df = v**2 / (msr**2 / (readers - 1) + msc**2 / (cases - 1) + mse**2 / ((readers - 1) * (cases - 1)))
                h = tdist.ppf(0.975, df) * np.sqrt(v / (readers * cases)); hit["random_pop"] += (np.abs(g) > h).sum(); half["random"].append(h)
    return {k: round(float(v / sims), 4) for k, v in hit.items()} | {"half_" + k: round(float(np.median(np.concatenate(v))), 4) for k, v in half.items()}

def part_c(job):
    readers, cases = job; grid = [0, .05, .08, .10, .12, .14, .15, .16, .18, .20, .22, .24, .26, .28, .30]
    rows = [dict(gain=g) | study(readers, cases, g, 20000 if g == 0 else 8000, 7) for g in grid]
    def detect(k):
        q = [(r["gain"], r[k]) for r in rows]
        for (g0, p0), (g1, p1) in zip(q, q[1:]):
            if p1 >= 0.8: return round(g0 + (0.8 - p0) / (p1 - p0) * (g1 - g0), 3)
        return None
    return dict(readers=readers, cases=cases, detect80_random=detect("random_pop"), detect80_fixed=detect("fixed_these"), rows=rows)

def part_d():
    out = []; z = norm.ppf(0.975)
    for n in (200, 400):
        for p in (0.8, 0.9):
            for deff in (1.0, 1.5, 2.0):
                m = n / deff; out.append(dict(n=n, accuracy=p, design_effect=deff, wald_half=round(z * np.sqrt(p * (1 - p) / m), 4), wilson_half=round(z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / (1 + z * z / m), 4)))
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        b = ex.map(part_b, [(r, h) for r in (.05, .10, .15, .20, .25, .30) for h in (.6, .8)])
        c = ex.map(part_c, [(4, 50), (4, 60), (4, 80), (4, 150), (8, 50), (8, 150)])
        res = dict(B=list(b), C=list(c), D=part_d())
    json.dump(res, open(os.path.join(HERE, "results", "bcd_v44.json"), "w"), indent=1)
    for r in res["B"]: print(r)
    for r in res["C"]:
        print({k: v for k, v in r.items() if k != "rows"}); [print("   ", x) for x in r["rows"]]
    for r in res["D"]: print(r)
