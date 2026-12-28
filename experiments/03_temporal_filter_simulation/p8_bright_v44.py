"""Extra check: is brightness as a covariate in BOTH models (M2b, M3b) a cleaner guard against the shortcut than the swapped control?
Same generator as p8_v44.py (new seeds). Usage: python p8_bright_v44.py REPS OUT.jsonl"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p8_v44 as P
import numpy as np
from concurrent.futures import ProcessPoolExecutor
P.MODELS = ("M2", "M3")
def replicate(job):
    scenario, events, seed = job; code, strength = P.SCEN[scenario]; rng = np.random.default_rng([45, seed, events, code]); n = P.PATIENTS
    i = rng.choice(P.N, n, replace=False); known = P.standard(P.KNOWN @ rng.standard_normal(P.KNOWN.shape[1]))
    if code in (1, 3): extra = P.standard(P.HIDDEN[:, rng.choice(20, 3, replace=False)] @ rng.standard_normal(3))
    else: extra = P.standard(P.BRIGHT - P.Q[:, :-1] @ (P.Q[:, :-1].T @ P.BRIGHT))
    eta = (0.75 * known + strength * extra)[i]; lo, hi = -14.0, 6.0
    for _ in range(40):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if (1 / (1 + np.exp(-(eta + mid)))).mean() * n < events else (lo, mid)
    y = rng.random(n) < 1 / (1 + np.exp(-(eta + lo))); dims = max(5, int(y.sum() // 10))
    base = np.c_[P.KNOWN[i], P.BRIGHT[i]]
    runs = [P.crossval(y, base, {"M3": P.Z[i]}, dims, rng) for _ in range(P.REPEATS)]
    W = np.r_[np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), P.BOOT)].astype(np.float32)
    per = [{m: P.boot_auc(o[m], y, [np.flatnonzero(f == k) for k in range(5)], W) for m in P.MODELS} for f, o in runs]
    sch = {"single": per[0], "rep_auc": {m: np.mean([p[m] for p in per], 0) for m in P.MODELS}, "rep_pred": {m: P.boot_auc(np.mean([o[m] for _, o in runs], 0), y, [np.arange(n)], W) for m in P.MODELS}}
    row = dict(scenario=scenario, target=events, events=int(y.sum()), seed=seed)
    for s, a in sch.items(): d = a["M3"] - a["M2"]; row[s] = P.pvals(d[0], d[1:])
    return row
if __name__ == "__main__":
    reps, path = int(sys.argv[1]), sys.argv[2]; t = time.time(); done = set()
    if os.path.exists(path): done = {(r["scenario"], r["target"], r["seed"]) for r in map(json.loads, open(path))}
    jobs = [(s, e, r) for r in range(reps) for s in ("shortcut", "signal", "signal_weak") for e in (100, 200) if (s, e, r) not in done]
    with ProcessPoolExecutor(6) as ex, open(path, "a") as fh:
        for row in ex.map(replicate, jobs, chunksize=2): fh.write(json.dumps(row) + "\n"); fh.flush()
    print("seconds", round(time.time() - t))
