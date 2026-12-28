
import sys, os; sys.path.insert(0, "."); import f_v44 as F, p8_v44 as P, numpy as np, torch
from scipy.optimize import minimize
torch.set_num_threads(1); jobs = [("weak", 150, 10001), ("signal", 250, 10002), ("none", 100, 10003)]
rows, g, pred, cols = F.run(jobs, keep=True)
def ref_fit(xtr, y, inn, xte):
    best = None
    for pen in F.PENS:
        a = np.mean([P.auc(P.score(xtr[inn == k], P.ridge(xtr[inn != k], y[inn != k], pen, 30)), y[inn == k]) for k in range(3)])
        if best is None or a > best[0]: best = (a, pen)
    return P.score(xte, P.ridge(xtr, y, best[1], 30))
def ref_w(X, y, lam):
    D = X.shape[1]
    def f(q):
        u, c = q[:-1], q[-1]; e = c + X @ u; r = 1 / (1 + np.exp(-e)) - y; m = u - u.mean()
        return np.logaddexp(0, e).sum() - (e * y).sum() + lam / 2 * (m ** 2).sum(), np.r_[X.T @ r + lam * m, r.sum()]
    u = minimize(f, np.r_[np.full(D, .1), -1.5], jac=True, method="L-BFGS-B", bounds=[(0, None)] * D + [(None, None)], options=dict(maxiter=3000, maxfun=4000, ftol=1e-11, gtol=1e-5)).x[:-1]
    return u / np.sqrt((u ** 2).mean())
for r, (d, job) in enumerate(zip(g, jobs)):
    i, y = d["i"], d["y"]; z = F.ZS[i]; zs = z[d["src"]]; base = F.BASE[i]; s1 = z @ d["a1"]; X = z * d["a1"] / s1.std(ddof=1); out = {k: np.zeros(1000) for k in ("M2", "M3", "M3s", "M4", "W1")}; cs = []
    for q in range(5):
        tr = d["tr"][q]; te = ~tr; inn = d["inner"][q][tr]; fit = lambda c: ref_fit(np.c_[base[tr], c[tr]], y[tr], inn, np.c_[base[te], c[te]])
        out["M2"][te] = ref_fit(base[tr], y[tr], inn, base[te]); out["W1"][te] = fit((s1 / s1.std(ddof=1))[:, None])
        for name, v in (("M3", z), ("M3s", zs)):
            m, sd = v[tr].mean(0), v[tr].std(0) + 1e-9; vt = (v[tr] - m) / sd; ax = np.linalg.svd(vt, full_matrices=False)[2][:max(5, int(y.sum() // 10))]; pc = ((v - m) / sd) @ ax.T; out[name][te] = fit(pc / (vt @ ax.T).std(0))
        S = []; a = []
        for lam in F.LAMS:
            o = np.zeros(1000)
            for k in range(3): v = d["inner"][q] == k; o[v] = X[v] @ ref_w(X[tr & ~v], y[tr & ~v], lam)
            o[te] = X[te] @ ref_w(X[tr], y[tr], lam); S.append(o); a.append(np.mean([P.auc(o[d["inner"][q] == k], y[d["inner"][q] == k]) for k in range(3)]))
        o = X.sum(1); S.append(o); a.append(np.mean([P.auc(o[d["inner"][q] == k], y[d["inner"][q] == k]) for k in range(3)])); o = S[int(np.argmax(a))]; o = (o - o[tr].mean()) / o[tr].std(); out["M4"][te] = fit(o[:, None])
        cs.append((int(np.argmax(a)), round(float(np.corrcoef(o, cols["M4"][r, q, :, 0].cpu().numpy())[0, 1]), 5)))
    print(job, "chosen lam, score correlation CPU-GPU:", cs, flush=True)
    for name in out:
        c = cols[name][r].cpu().numpy() if name != "M2" else np.zeros((25, 1000, 0)); gp = np.zeros(1000)
        for q in range(5): tr = d["tr"][q]; gp[~tr] = ref_fit(np.c_[base[tr], c[q][tr]], y[tr], d["inner"][q][tr], np.c_[base[~tr], c[q][~tr]])
        print("   ", name, "AUC repeat 1: CPU", round(P.auc(out[name], y), 5), "GPU columns", round(P.auc(gp, y), 5), "corr", round(float(np.corrcoef(out[name], gp)[0, 1]), 6))
    for name in ("M2", "M3", "M4"):
        c = cols[name][r].cpu().numpy(); gp = np.zeros(1000)
        for q in range(25): tr = d["tr"][q]; gp[~tr] += ref_fit(np.c_[base[tr], c[q][tr]], y[tr], d["inner"][q][tr], np.c_[base[~tr], c[q][~tr]]) / 5
        e = pred[name][r].cpu().numpy(); print("    averaged prediction", name, "max |CPU-GPU|", float(np.abs(gp - e).max()), "AUC", round(P.auc(gp, y), 5), rows[r]["auc"][name], flush=True)
