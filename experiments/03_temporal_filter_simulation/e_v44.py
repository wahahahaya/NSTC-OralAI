"""Part E (planning only; exact enumeration, no random numbers).
H3.1: paired yes/no judgement of the first returned path, two methods on the same queries, one query per patient. McNemar, two-sided.
E1: paired hit/miss of the correct against the shuffled fact on the same image.
psi = share of pairs where the two methods disagree; d = difference; better-only = (psi+d)/2, worse-only = (psi-d)/2."""
import json, os
import numpy as np
from scipy.stats import binom, chi2
HERE = os.path.dirname(os.path.abspath(__file__))
def reject(m, alpha, kind):
    b = np.arange(m + 1)
    if m == 0: return np.zeros(1, bool)
    if kind == "exact": p = np.minimum(1, 2 * binom.cdf(np.minimum(b, m - b), m, 0.5))
    else: k = np.minimum(b, m - b); p = np.minimum(1, 2 * binom.cdf(k, m, 0.5) - binom.pmf(k, m, 0.5))       # mid-p
    return p < alpha
def power(n, psi, d, alpha, kind):
    pm = binom.pmf(np.arange(n + 1), n, psi); q = (psi + d) / (2 * psi)
    return float(sum(pm[m] * binom.pmf(np.arange(m + 1), m, q)[reject(m, alpha, kind)].sum() for m in range(n + 1) if pm[m] > 1e-10))
def detect(n, psi, alpha, kind):
    for d in np.arange(0.01, psi + 1e-9, 0.0025):
        if power(n, psi, min(d, psi), alpha, kind) >= 0.8: return round(float(d), 4)
    return None                                                                  # not reachable: a difference cannot exceed psi
h31 = []
for psi in (0.2, 0.3):
    for n in (100, 150, 200, 300):
        d = {k: detect(n, psi, 0.05, k) for k in ("exact", "midp")}
        row = dict(queries=n, discordant=psi, detect_exact=d["exact"], detect_midp=d["midp"], type1_exact=round(power(n, psi, 0, 0.05, "exact"), 4), type1_midp=round(power(n, psi, 0, 0.05, "midp"), 4), paths_one_reader=2 * n, readings_two_readers=4 * n)
        for base in (0.6, 0.7): row[f"feasible_base_{base}"] = d["midp"] is not None and (psi + d["midp"]) / 2 <= 1 - base and (psi - d["midp"]) / 2 <= base
        h31.append(row); print(row, flush=True)
e1 = []
for psi in (0.2, 0.3, 0.4):
    for per in (40, 100):
        row = dict(images_per_finding=per, discordant=psi, one_finding=detect(per, psi, 0.05, "midp"), one_finding_bonferroni8=detect(per, psi, 0.05 / 8, "midp"), pooled_eight=detect(8 * per, psi, 0.05, "midp"), pooled_eight_deff2=detect(4 * per, psi, 0.05, "midp"))
        e1.append(row); print(row, flush=True)
json.dump(dict(H31=h31, E1=e1), open(os.path.join(HERE, "results", "e_v44.json"), "w"), indent=1)
