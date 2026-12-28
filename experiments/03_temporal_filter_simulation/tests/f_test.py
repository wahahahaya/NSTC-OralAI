
import sys, time; sys.path.insert(0, "."); import f_v44 as F, numpy as np, torch
print("eligible", F.ELIG, F.PRES.mean(0).round(3), "C", F.C)
# projection penalty: same-day AUC in held-out patients, pilot split
rng = np.random.default_rng(999); per = np.stack([rng.permutation(F.N) for _ in range(len(F.ELIG))])
for pen in (30., 300., 3000., 30000.):
    F.PROJ_PEN = pen; a, _ = F.project(per[:, :1193], F.ELIG); res = []
    for r, f in enumerate(F.ELIG): i = per[r, 1193:]; v = F.ZS[i] @ a[r]; p = F.PRES[i, f]; res.append((v[p][:, None] > v[~p][None]).mean())
    print("proj pen", pen, np.round(res, 3), round(float(np.mean(res)), 4), flush=True)
F.PROJ_PEN = 300.
jobs = [("weak", 150, 10001), ("signal", 250, 10002), ("none", 100, 10003), ("weak_rand", 200, 10004)]
t = time.time(); F.run(jobs); torch.cuda.synchronize(); print("first", time.time() - t); t = time.time(); rows = F.run(jobs); print("batch of 4: s", round(time.time() - t, 2), "peak GB", torch.cuda.max_memory_allocated() / 1e9)
for r in rows: print(r)
