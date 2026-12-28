"""P8 rehearsal v4.4: 1,000 patients, five-fold cross-validation, p-value decision (two-sided 0.05), no sealed set.
Adapted from the rehearsal of 2026-12-26 (same features, scenarios, models). Real frozen image features, SIMULATED events.
Usage: python p8_v44.py REPS OUT.jsonl"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata, norm

D = np.load(str(__import__("paths").get("features")))
standard = lambda v: (v - v.mean(0)) / (v.std(0) + 1e-9)
KNOWN = np.c_[D["count"], np.log1p(D["area"]), (D["count"] > 0)]; KNOWN = standard(KNOWN[:, KNOWN.std(0) > 0])
Z, BRIGHT = D["z"].astype(float), standard(D["brightness"].astype(float))
N, PATIENTS, BOOT, REPEATS = len(Z), 1000, 1000, 5
Q, _ = np.linalg.qr(np.c_[np.ones(N), KNOWN, BRIGHT])
U, S, _ = np.linalg.svd(standard(Z), full_matrices=False); PCS = U[:, :20] * np.sqrt(N)
HIDDEN = standard(PCS - Q @ (Q.T @ PCS))
auc = lambda s, y: (rankdata(s)[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
SCEN = {"none": (0, 0.0), "signal": (1, 0.8), "shortcut": (2, 0.8), "signal_weak": (3, 0.5)}
MODELS = ("M2", "M3", "swap", "swap_fine")          # swap: 20 brightness bands of 50 (as before); swap_fine: 100 bands of 10

def ridge(x, y, penalty, steps=12):
    x1 = np.c_[np.ones(len(x)), x]; b = np.zeros(x1.shape[1]); b[0] = np.log(y.mean() / (1 - y.mean())); lam = np.r_[1e-6, np.full(x.shape[1], penalty)]
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x1 @ b, -30, 30))); w = np.maximum(p * (1 - p), 1e-6)
        step = np.linalg.solve((x1 * w[:, None]).T @ x1 + np.diag(lam), x1.T @ (y - p) - lam * b); b = b + step
        if np.abs(step).max() < 1e-4: break
    return b
score = lambda x, b: b[0] + x @ b[1:]

def folds(y, k, rng):
    f = np.empty(len(y), int)
    for c in (True, False): i = rng.permutation(np.flatnonzero(y == c)); f[i] = np.arange(len(i)) % k
    return f

def fit_predict(xtr, y, xte, rng):
    f, best = folds(y, 3, rng), None
    for pen in (3, 30, 300):
        a = np.mean([auc(score(xtr[f == k], ridge(xtr[f != k], y[f != k], pen)), y[f == k]) for k in range(3)])
        if best is None or a > best[0]: best = (a, pen)
    return score(xte, ridge(xtr, y, best[1]))

def crossval(y, known, views, dims, rng):
    f, out = folds(y, 5, rng), {k: np.zeros(len(y)) for k in MODELS}
    for k in range(5):
        tr, te = f != k, f == k; out["M2"][te] = fit_predict(known[tr], y[tr], known[te], rng)
        for name, v in views.items():
            m, sd = v[tr].mean(0), v[tr].std(0) + 1e-9; vt = (v[tr] - m) / sd; d = vt.shape[1]
            _, axes = eigh(vt.T @ vt, subset_by_index=[d - dims, d - 1])          # same leading axes as the SVD
            pc = vt @ axes; s = pc.std(0)
            out[name][te] = fit_predict(np.c_[known[tr], pc / s], y[tr], np.c_[known[te], ((v[te] - m) / sd) @ axes / s], rng)
    return f, out

def boot_auc(sc, y, groups, W):
    """AUC per row of patient weights W, computed inside each group, averaged by (weighted) number of events."""
    num, den = np.zeros(len(W)), np.zeros(len(W))
    for g in groups:
        P, M = g[y[g]], g[~y[g]]
        H = (sc[P][:, None] > sc[M][None]).astype(np.float32) + 0.5 * (sc[P][:, None] == sc[M][None])
        wp, wm = W[:, P], W[:, M]; e, n = wp.sum(1), wm.sum(1); ok = (e > 0) & (n > 0)
        a = ((wp @ H.astype(np.float32)) * wm).sum(1)
        num[ok] += a[ok] / n[ok]; den[ok] += e[ok]                                # e * a/(e n) = a/n
    return num / den

def pvals(point, d):
    p = min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
    return [round(float(point), 5), round(float(p), 5), round(float(2 * norm.sf(abs(point) / d.std(ddof=1))), 5), round(float(d.std(ddof=1)), 5)]

def replicate(job):
    scenario, events, seed = job; code, strength = SCEN[scenario]; rng = np.random.default_rng([44, seed, events, code])
    i = rng.choice(N, PATIENTS, replace=False)
    known = standard(KNOWN @ rng.standard_normal(KNOWN.shape[1]))
    if code in (1, 3): extra = standard(HIDDEN[:, rng.choice(20, 3, replace=False)] @ rng.standard_normal(3))
    else: extra = standard(BRIGHT - Q[:, :-1] @ (Q[:, :-1].T @ BRIGHT))
    eta = (0.75 * known + strength * extra)[i]
    lo, hi = -14.0, 6.0
    for _ in range(40):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if (1 / (1 + np.exp(-(eta + mid)))).mean() * PATIENTS < events else (lo, mid)
    y = rng.random(PATIENTS) < 1 / (1 + np.exp(-(eta + lo)))
    z = Z[i]; dims = max(5, int(y.sum() // 10)); rank = np.argsort(np.argsort(BRIGHT[i])); views = {"M3": z}
    for name, bands in (("swap", 20), ("swap_fine", 100)):
        v = np.empty_like(z); band = rank * bands // PATIENTS
        for b in range(bands): m = np.flatnonzero(band == b); v[m] = z[rng.permutation(m)]
        views[name] = v
    runs = [crossval(y, KNOWN[i], views, dims, rng) for _ in range(REPEATS)]
    W = np.r_[np.ones((1, PATIENTS)), rng.multinomial(PATIENTS, np.full(PATIENTS, 1 / PATIENTS), BOOT)].astype(np.float32)   # row 0 = observed
    per = [{n: boot_auc(o[n], y, [np.flatnonzero(f == k) for k in range(5)], W) for n in MODELS} for f, o in runs]
    allp = np.arange(PATIENTS)
    schemes = {"single": per[0], "rep_auc": {n: np.mean([p[n] for p in per], 0) for n in MODELS},
               "rep_pred": {n: boot_auc(np.mean([o[n] for _, o in runs], 0), y, [allp], W) for n in MODELS}}
    row = dict(scenario=scenario, target=events, events=int(y.sum()), seed=seed)
    for s, a in schemes.items():
        row[s] = {"m2": round(float(a["M2"][0]), 5)}
        for name, p, q in (("m3_m2", "M3", "M2"), ("m3_swap", "M3", "swap"), ("m3_fine", "M3", "swap_fine"), ("swap_m2", "swap", "M2")):
            d = a[p] - a[q]; row[s][name] = pvals(d[0], d[1:])                    # [difference, bootstrap p, normal p, bootstrap SE]
    return row

if __name__ == "__main__":
    reps, path = int(sys.argv[1]), sys.argv[2]; t = time.time()
    done = set()
    if os.path.exists(path): done = {(r["scenario"], r["target"], r["seed"]) for r in map(json.loads, open(path))}
    jobs = [(s, e, r) for r in range(reps) for s in SCEN for e in (50, 100, 150, 200, 250, 300) if (s, e, r) not in done]
    with ProcessPoolExecutor(6) as ex, open(path, "a") as fh:
        for n, row in enumerate(ex.map(replicate, jobs, chunksize=2), 1):
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if n % 240 == 0: print(n, len(jobs), round(time.time() - t), flush=True)
    print("seconds", round(time.time() - t))
