
import sys, time; sys.path.insert(0, "."); import f_v44 as F, numpy as np, torch
from collections import defaultdict
T = defaultdict(float)
def wrap(name):
    f = getattr(F, name)
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.time(); r = f(*a, **k); torch.cuda.synchronize(); T[name] += time.time() - t; return r
    setattr(F, name, g)
for m in ("ridge", "auc", "fit_u", "leading_axes", "project", "generate", "crossfit"): wrap(m)
F.run([("weak", 150, 10001)])
for reps in (1, 2):
    jobs = [(s, e, 10010 + r) for r in range(reps) for s in ("none", "strong", "now") for e in (100, 150, 200, 250)]
    T.clear(); t = time.time(); rows = F.run(jobs); print("batch", len(jobs), round(time.time() - t, 2), {k: round(v, 2) for k, v in T.items()}, round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
for r in rows: print(r["scenario"], r["events"], r["auc"], r["pick"], {k: round(v, 2) for k, v in r["diag"].items()})
