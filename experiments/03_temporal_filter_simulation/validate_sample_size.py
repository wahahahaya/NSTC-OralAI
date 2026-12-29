"""Planning only: smallest AUC gain of M3 over M2 found with 80% power (paired DeLong, two-sided 5%).
Assumptions, not data: binormal scores, AUC of M2 = 0.70, correlation of the two scores 0.6 or 0.8."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm


def delong_z(x1, y1, x2, y2):
    """x: scores of events [sims, m]; y: of non-events [sims, n]; returns z of AUC2 - AUC1 per simulation."""
    m, n = x1.shape[1], y1.shape[1]
    def parts(x, y):
        order = np.argsort(np.argsort(np.concatenate([x, y], 1), 1), 1) + 1.0
        rx = np.argsort(np.argsort(x, 1), 1) + 1.0
        ry = np.argsort(np.argsort(y, 1), 1) + 1.0
        v10 = (order[:, :m] - rx) / n                     # share of non-events below each event
        v01 = 1 - (order[:, m:] - ry) / m
        return v10.mean(1), v10, v01
    a1, p1, q1 = parts(x1, y1); a2, p2, q2 = parts(x2, y2)
    d10, d01 = p2 - p1, q2 - q1
    var = d10.var(1, ddof=1) / m + d01.var(1, ddof=1) / n
    return (a2 - a1) / np.sqrt(var)


def power(events, ratio, base, gain, rho, sims=2000, seed=0):
    rng = np.random.default_rng(seed)
    mu = np.sqrt(2) * norm.ppf([base, base + gain])
    def pair(k, shift):
        a = rng.standard_normal((sims, k)); b = rho * a + np.sqrt(1 - rho**2) * rng.standard_normal((sims, k))
        return a + shift[0], b + shift[1]
    x1, x2 = pair(events, mu); y1, y2 = pair(int(events * ratio), (0, 0))
    return float((np.abs(delong_z(x1, y1, x2, y2)) > 1.96).mean())


Path("outputs").mkdir(exist_ok=True)                    # added 2026-12-29: a fresh copy has no outputs/
out = []
for rho in (0.6, 0.8):
    for events in (50, 75, 100, 150, 200):
        for gain in np.arange(0.01, 0.2, 0.005):
            p = power(events, 4, 0.70, gain, rho)
            if p >= 0.8:
                out.append({"events": events, "non_events": 4 * events, "rho": rho, "gain": round(float(gain), 3), "power": round(p, 3)}); break
print("type I error", power(100, 4, 0.70, 0.0, 0.8))
for row in out: print(row)
json.dump(out, open("outputs/sample_size.json", "w"), indent=1)
