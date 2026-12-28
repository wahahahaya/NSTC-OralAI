"""Part F (v4.4): rehearsal with M4. Real frozen image features, SIMULATED events. GPU-batched.
Usage: CUDA_VISIBLE_DEVICES=2 python f_v44.py SEED_FROM SEED_TO OUT.jsonl [batch]
Every replicate splits the 3,386 patients at random into three disjoint groups:
  P1 (1,193) learns the frozen projection a1 of one finding from same-day labels;
  P2 (1,193) defines, for the 'weak' scenarios only, which features are weak today and their direction (a2); no model ever sees a2;
  cohort (1,000) carries the simulated future events; all of M2, M3, M4 and w are trained in its training folds only.
Common to all models: findings summary + whole-image brightness.  M3: + leading axes of z.
M4: + S = sum_j w_j a1_j z_j, w >= 0, mean(w^2) = 1, slope >= 0. With u = slope * w: logit = c + sum_j u_j a1_j z_j, u >= 0, penalty lam/2 * sum (u_j - mean u)^2
  (convex; pulls w towards 1). lam from inner folds, w = 1 is one candidate. Training patients get scores of a w that has not seen them.
M4c: as M4, but w is learned with the M2 columns in the same equation.   W1 (reported as M4_0): M2 + S with w = 1 (frozen projection, no filter)."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import json, sys, time
import numpy as np, torch
from scipy.stats import norm
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); DEV = "cuda" if torch.cuda.is_available() else "cpu"
D = np.load(str(__import__("paths").get("features")))
standard = lambda v: (v - v.mean(0)) / (v.std(0) + 1e-9)
KNOWN = np.c_[D["count"], np.log1p(D["area"]), (D["count"] > 0)]; KNOWN = standard(KNOWN[:, KNOWN.std(0) > 0])
Z, BRIGHT, PRES = D["z"].astype(float), standard(D["brightness"].astype(float)), D["count"] > 0
N, DIM, n, BOOT, REP = len(Z), Z.shape[1], 1000, 1000, 5
ZS = standard(Z); Q, _ = np.linalg.qr(np.c_[np.ones(N), KNOWN, BRIGHT])
U_, S_, _ = np.linalg.svd(ZS, full_matrices=False); PCS = U_[:, :20] * np.sqrt(N); HIDDEN = standard(PCS - Q @ (Q.T @ PCS))
BASE = np.c_[KNOWN, BRIGHT]; C = BASE.shape[1]
ELIG = [f for f in range(PRES.shape[1]) if 0.05 <= PRES[:, f].mean() <= 0.95]
SCEN = {"none": (0, 0.0), "signal": (1, 0.8), "shortcut": (2, 0.8), "weak": (4, 0.8), "strong": (6, 0.8), "now": (7, 0.8), "weak_rand": (5, 0.8)}
LAMS, PENS, PROJ_PEN, ITERS = (0.01, 0.1, 1.0, 10.0), (3.0, 30.0, 300.0), 300.0, 400
T = lambda x, t=torch.float64: torch.as_tensor(np.asarray(x), dtype=t, device=DEV)

def ridge(X, y, M, pen, steps=12):
    """X [G,n,d] (first column = 1), y [G,n], M [G,K,n] training masks, pen [G,K]; returns coefficients [G,K,d]. Intercept not penalised."""
    G, n_, d = X.shape; K = M.shape[1]; b = torch.zeros(G, K, d, dtype=X.dtype, device=X.device); Y = y[:, None]
    m = (M * Y).sum(-1) / M.sum(-1); b[..., 0] = torch.log(m / (1 - m)); lam = pen[..., None].expand(G, K, d).clone(); lam[..., 0] = 1e-6
    X32 = X.to(torch.float32)
    for _ in range(steps + 8):                                                  # curvature in single, gradient in double precision
        p = torch.sigmoid((b @ X.mT).clamp(-30, 30)); w = ((p * (1 - p)).clamp_min(1e-6) * M).to(torch.float32)
        g = (M * (Y - p)) @ X - lam * b
        A = torch.stack([(X32 * w[:, k, :, None]).mT @ X32 for k in range(K)], 1).double() + torch.diag_embed(lam)
        step = torch.cholesky_solve(g[..., None], torch.linalg.cholesky(A))[..., 0]; b = b + step
        if step.abs().max() < 1e-6: break
    return b

def auc(s, y, M):
    """s, y, M broadcast to [..., n]; AUC among M (no ties expected)."""
    s = torch.where(M > 0, s, torch.inf); r = torch.empty_like(s); o = s.argsort(-1)
    r.scatter_(-1, o, torch.arange(1, s.shape[-1] + 1, dtype=s.dtype, device=s.device).expand_as(s)); e = (M * y).sum(-1); k = (M * (1 - y)).sum(-1)
    return ((r * M * y).sum(-1) - e * (e + 1) / 2) / (e * k)

def fit_u(X, y, M, lam, iters=None, free=0):
    """X [G,n,D(+free)], M [G,K,n], lam [K]; first D coefficients u >= 0 pulled to their mean; 'free' further columns with ridge 3. FISTA with restart."""
    iters = iters or ITERS; G, n_, d = X.shape; K = M.shape[1]; dd = d - free; X1 = torch.cat([X, torch.ones_like(X[..., :1])], -1); lam = lam.view(1, K, 1)
    v = torch.ones(G, K, d + 1, dtype=X.dtype, device=X.device)
    for _ in range(30): v = ((v @ X1.mT) * M) @ X1; L = v.norm(dim=-1, keepdim=True); v = v / L     # largest curvature of each fit
    step = 1 / (0.27 * L + lam + 3.0 * (free > 0))
    x = torch.zeros(G, K, d + 1, dtype=X.dtype, device=X.device); x[..., :dd] = 0.1; m = (M * y[:, None]).sum(-1) / M.sum(-1); x[..., -1] = torch.log(m / (1 - m)); q, t = x.clone(), torch.ones(G, K, 1, dtype=X.dtype, device=X.device)
    for _ in range(iters):
        g = (M * (torch.sigmoid(q @ X1.mT) - y[:, None])) @ X1
        g[..., :dd] += lam * (q[..., :dd] - q[..., :dd].mean(-1, keepdim=True))
        if free: g[..., dd:d] += 3.0 * q[..., dd:d]
        new = q - step * g; new[..., :dd].clamp_(min=0)
        flip = ((q - new) * (new - x)).sum(-1, keepdim=True) > 0; t = torch.where(flip, torch.ones_like(t), t)
        t1 = (1 + torch.sqrt(1 + 4 * t * t)) / 2; q = new + torch.where(flip, torch.zeros_like(t), (t - 1) / t1) * (new - x); x, t = new, t1
    return x

def leading_axes(cov, k, V, sweeps=10):
    """Leading eigenvectors by block iteration from a warm start: single precision, then two rounds and the final rotation in double."""
    I = torch.eye(V.shape[-1], device=V.device, dtype=V.dtype) * 1e-5
    for it in range(sweeps + 2):
        if it == sweeps: cov, V, I = cov.double(), V.double(), I.double() * 0
        V = cov @ V; V = V / V.norm(dim=-2, keepdim=True)
        for _ in range(1 + (it >= sweeps)): V = torch.linalg.solve_triangular(torch.linalg.cholesky(V.mT @ V + I), V.mT, upper=False).mT
    lam, R = torch.linalg.eigh(V.mT @ cov @ V); return (V @ R).flip(-1)[..., :k].to(torch.float32)

def folds(y, k, rng):
    f = np.empty(len(y), int)
    for c in (True, False): i = rng.permutation(np.flatnonzero(y == c)); f[i] = np.arange(len(i)) % k
    return f

def project(groups, f):
    """Frozen projections: ridge logistic of same-day presence of finding f on z; groups [R,g] patient indices."""
    X = T(ZS[groups]); m, s = X.mean(1, keepdim=True), X.std(1, keepdim=True) + 1e-9; X = torch.cat([torch.ones_like(X[..., :1]), (X - m) / s], -1)
    y = T(np.stack([PRES[g, k] for g, k in zip(groups, f)])); b = ridge(X, y, torch.ones(len(f), 1, X.shape[1], dtype=X.dtype, device=DEV), torch.full((len(f), 1), PROJ_PEN, dtype=X.dtype, device=DEV))[:, 0, 1:]
    return (b / s[:, 0]).cpu().numpy(), m[:, 0].cpu().numpy()                    # coefficients for ZS

def generate(jobs):
    rngs = [np.random.default_rng([46, seed, ev, SCEN[s][0]]) for s, ev, seed in jobs]; perm = np.stack([r.permutation(N) for r in rngs]); f = [ELIG[r.integers(len(ELIG))] for r in rngs]
    a1, _ = project(perm[:, :1193], f); a2, _ = project(perm[:, 1193:2386], f); out = []
    for r, (s, ev, seed) in enumerate(jobs):
        rng, i, (code, strength) = rngs[r], perm[r, 2386:], SCEN[s]; known = standard(KNOWN @ rng.standard_normal(KNOWN.shape[1])); low = np.abs(a2[r]) < np.median(np.abs(a2[r]))
        if code == 1: extra = HIDDEN[:, rng.choice(20, 3, replace=False)] @ rng.standard_normal(3)
        elif code == 6: extra = ZS @ (a2[r] * ~low); extra = extra - Q @ (Q.T @ extra)
        elif code == 7: extra = ZS @ a1[r]; extra = extra - Q @ (Q.T @ extra)
        elif code >= 4: extra = ZS @ (a2[r] * low * (rng.choice([-1, 1], DIM) if code == 5 else 1)); extra = extra - Q @ (Q.T @ extra)
        else: extra = BRIGHT - Q[:, :-1] @ (Q[:, :-1].T @ BRIGHT)
        extra = standard(extra); eta = (0.75 * known + strength * extra)[i]; lo, hi = -14.0, 6.0
        for _ in range(40):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if (1 / (1 + np.exp(-(eta + mid)))).mean() * n < ev else (lo, mid)
        y = rng.random(n) < 1 / (1 + np.exp(-(eta + lo))); rank = np.argsort(np.argsort(BRIGHT[i])); src = np.arange(n)
        for b in range(100): m = np.flatnonzero(rank // 10 == b); src[m] = rng.permutation(m)
        outer = np.stack([folds(y, 5, rng) for _ in range(REP)]); tr = np.concatenate([[o != k for k in range(5)] for o in outer]); inner = np.full((REP * 5, n), -1)
        for q in range(REP * 5): inner[q, tr[q]] = folds(y[tr[q]], 3, rng)
        res = lambda v: standard(v - Q @ (Q.T @ v))[i]; cor = lambda u, v: float(np.corrcoef(u, v)[0, 1])
        diag = dict(finding=int(f[r]), sign_weak=float((np.sign(a1[r]) == np.sign(a2[r]))[low].mean()), sign_strong=float((np.sign(a1[r]) == np.sign(a2[r]))[~low].mean()), corr_s1=cor(res(ZS @ a1[r]), extra[i]), corr_ideal=cor(res(ZS @ (a1[r] * low)), extra[i]))
        p = PRES[i, f[r]]; v = (ZS @ a1[r])[i]; diag["auc_now"] = float((v[p][:, None] > v[~p][None]).mean())
        out.append(dict(i=i, y=y, src=src, tr=tr, inner=inner, a1=a1[r], W=rng.multinomial(n, np.full(n, 1 / n), BOOT), diag=diag))
    return out

def crossfit(X, y, tr, inn, free=0, dtype=torch.float32):
    """X [R,n,D+free] features already multiplied by a1. Returns S [R,25,n]: training patients out-of-fold, test patients from all training patients; and chosen lam index (last = w is 1)."""
    R = len(X); F = tr.shape[1]; G = len(LAMS); val = torch.stack([(inn == k).to(X) for k in range(3)], 2)                       # [R,25,3,n]
    M = torch.cat([tr[:, :, None] - val, tr[:, :, None]], 2)                                                            # 3 inner fits + 1 full
    K = F * 4; masks = M[:, :, :, None].expand(R, F, 4, G, n).reshape(R, K * G, n); lam = torch.tensor(LAMS, dtype=X.dtype, device=DEV).repeat(K)
    slow = lam < 0.05; u = torch.empty(R, K * G, DIM, dtype=X.dtype, device=DEV)
    for part, it in ((slow, 4 * ITERS), (~slow, ITERS)): u[:, part] = fit_u(X, y, masks[:, part], lam[part], it, free)[..., :DIM]
    rms = u.pow(2).mean(-1, keepdim=True).sqrt(); w = torch.where(rms > 1e-6, u / rms.clamp_min(1e-6), torch.ones_like(u))
    w = torch.cat([w.view(R, F, 4, G, DIM), torch.ones(R, F, 4, 1, DIM, dtype=X.dtype, device=DEV)], 3)
    S = (w.reshape(R, -1, DIM) @ X[..., :DIM].mT).view(R, F, 4, G + 1, n)
    a = auc(S[:, :, :3], y.view(R, 1, 1, 1, n).expand_as(S[:, :, :3]), val[:, :, :, None].expand_as(S[:, :, :3])).mean(2); pick = a.argmax(-1)     # [R,25]
    S = S.gather(3, pick.view(R, F, 1, 1, 1).expand(R, F, 4, 1, n))[:, :, :, 0]
    oof = (S[:, :, :3] * val).sum(2) + S[:, :, 3] * (1 - tr); wsd = w[:, :, 3].gather(2, pick.view(R, F, 1, 1).expand(R, F, 1, DIM))[:, :, 0].std(-1)
    return oof, pick, wsd

NAMES = ("M2", "M3", "M3s", "M4", "M4s", "W1")
@torch.no_grad()
def run(jobs, keep=False):
    g = generate(jobs); R = len(jobs); F = REP * 5; f32 = torch.float32
    y = T(np.stack([d["y"] for d in g])); tr = T(np.stack([d["tr"] for d in g])); inn = torch.as_tensor(np.stack([d["inner"] for d in g]), device=DEV); base = T(np.stack([BASE[d["i"]] for d in g]))
    z = T(np.stack([ZS[d["i"]] for d in g])); src = torch.as_tensor(np.stack([d["src"] for d in g]), device=DEV); zs = z.gather(1, src[..., None].expand_as(z)); a1 = T(np.stack([d["a1"] for d in g]))
    cols = {"M2": torch.zeros(R, F, n, 0, dtype=torch.float64, device=DEV)}; info = {}
    dims = [max(5, int(d["y"].sum() // 10)) for d in g]; kmax = max(dims)
    zc = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True); start = torch.linalg.eigh(zc.mT @ zc)[1][..., -(kmax + 25):].repeat_interleave(F, 0).to(f32)
    for name, v in (("M3", z), ("M3s", zs)):
        cnt = tr.sum(-1)[..., None]; mu = tr @ v / cnt; sd = (tr @ v.pow(2) / cnt - mu.pow(2)).clamp_min(0).sqrt() + 1e-9
        vt = ((v[:, None] - mu[:, :, None]) / sd[:, :, None]).to(f32); vm = vt * tr[..., None].to(f32); ax = leading_axes((vm.mT @ vm).flatten(0, 1), kmax, start).view(R, F, DIM, kmax)
        pc = (vt @ ax).double(); s = ((pc * tr[..., None]).pow(2).sum(2) / cnt).sqrt(); out = pc / s[:, :, None]
        for r in range(R): out[r, :, :, dims[r]:] = 0
        del vt, vm
        cols[name] = out
    sc = lambda v: (v @ a1[..., None])[..., 0]; s1 = sc(z); unit = s1.std(1, keepdim=True); a = (a1 / unit)[:, None]
    X4 = torch.cat([z * a, zs * a]).to(f32); two = lambda t: torch.cat([t, t]); B2 = two(base).to(f32)
    for tag, X, free in (("M4", X4, 0),) + ((("M4c", torch.cat([X4, B2], -1), C),) if "M4c" in NAMES else ()):
        S, pick, wsd = crossfit(X, two(y).to(f32), two(tr).to(f32), two(inn), free); S = S.double(); trr = two(tr); c = trr.sum(-1, keepdim=True); m = (S * trr).sum(-1, keepdim=True) / c; s = ((S - m).pow(2) * trr).sum(-1, keepdim=True).div(c).sqrt() + 1e-9
        S = ((S - m) / s)[..., None]; cols[tag], cols[tag + "s"] = S[:R], S[R:]; info[tag] = (pick[:R], wsd[:R])
    cols["W1"] = (s1 / unit)[:, None, :, None].expand(R, F, n, 1)
    val = torch.stack([(inn == k).double() for k in range(3)], 2); pred = {}
    for name in NAMES:
        c = cols[name]; X = torch.cat([torch.ones(R, F, n, 1, dtype=torch.float64, device=DEV), base[:, None].expand(R, F, n, C), c], -1).reshape(R * F, n, -1); P = len(PENS)
        M = torch.cat([(tr[:, :, None] - val), tr[:, :, None]], 2)[:, :, :, None].expand(R, F, 4, P, n).reshape(R * F, 4 * P, n); pen = torch.tensor(PENS, dtype=torch.float64, device=DEV).repeat(4)[None].expand(R * F, -1); yy = y[:, None].expand(R, F, n).reshape(R * F, n)
        s = (ridge(X, yy, M, pen) @ X.mT).view(R, F, 4, P, n); q = auc(s[:, :, :3], y.view(R, 1, 1, 1, n).expand_as(s[:, :, :3]), val[:, :, :, None].expand_as(s[:, :, :3])).mean(2).argmax(-1)
        s = s[:, :, 3].gather(2, q.view(R, F, 1, 1).expand(R, F, 1, n))[:, :, 0]; pred[name] = (s * (1 - tr)).sum(1) / REP
    rows = []
    for r, (sname, ev, seed) in enumerate(jobs):
        W = torch.cat([torch.ones(1, n, device=DEV), T(g[r]["W"], f32)]); P, Mn = torch.nonzero(y[r] > 0)[:, 0], torch.nonzero(y[r] == 0)[:, 0]; wp, wm = W[:, P], W[:, Mn]; den = (wp.sum(1) * wm.sum(1)).double(); A = {}
        for name in NAMES: s = pred[name][r]; H = (s[P][:, None] > s[Mn][None]).to(f32) + 0.5 * (s[P][:, None] == s[Mn][None]).to(f32); A[name] = (((wp @ H) * wm).sum(1).double() / den).cpu().numpy()
        row = dict(scenario=sname, target=ev, events=int(g[r]["y"].sum()), seed=seed, auc={k: round(float(v[0]), 5) for k, v in A.items()}, diag=g[r]["diag"], pick=torch.bincount(info["M4"][0][r], minlength=len(LAMS) + 1).tolist(), wsd=round(float(info["M4"][1][r].mean()), 3))
        for key, p, q in (("m3_m2", "M3", "M2"), ("m3_s", "M3", "M3s"), ("m4_m2", "M4", "M2"), ("m4_s", "M4", "M4s"), ("m4c_m2", "M4c", "M2"), ("m4c_s", "M4c", "M4cs"), ("w1_m2", "W1", "M2"), ("m4_w1", "M4", "W1"), ("m4c_w1", "M4c", "W1"), ("m4_m3", "M4", "M3"), ("m4c_m3", "M4c", "M3")):
            if p not in A or q not in A: continue
            d = A[p] - A[q]; b = d[1:]; row[key] = [round(float(d[0]), 5), round(min(1.0, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (BOOT + 1)), 5), round(float(b.std(ddof=1)), 5)]
        rows.append(row)
    return (rows, g, pred, cols) if keep else rows

if __name__ == "__main__":
    lo, hi, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; batch = int(sys.argv[4]) if len(sys.argv) > 4 else 12; names = sys.argv[5].split(",") if len(sys.argv) > 5 else list(SCEN); done = set(); t = time.time()
    if os.path.exists(path): done = {(r["scenario"], r["target"], r["seed"]) for r in map(json.loads, open(path))}
    jobs = [(s, e, r) for r in range(lo, hi) for s in names for e in (100, 150, 200, 250) if (s, e, r) not in done]; jobs.sort(key=lambda j: j[2])
    with open(path, "a") as fh:
        for k in range(0, len(jobs), batch):
            for row in run(jobs[k:k + batch]): fh.write(json.dumps(row) + "\n")
            fh.flush()
            if k // batch % 50 == 0: print(k + batch, len(jobs), round(time.time() - t), flush=True)
    print("seconds", round(time.time() - t))
