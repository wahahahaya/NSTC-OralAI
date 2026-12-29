"""Resumable queue. python batch.py ; how many runs per GPU: parallel.txt, 'gpu:number' ; jobs in priority order; a finished run is skipped, a failed one is tried twice."""
import subprocess, sys, time, os
from pathlib import Path
H = Path(__file__).resolve().parent; PY = sys.executable
F = "caries periapical_radiolucency root_canal_filling implant filling crown_bridge root_remnant".split()
J = [("caries","shuffled",0)] + [(f,"shuffled",s) for s in (1,2,3,4) for f in F] + [(f,c,s) for c in ("facts",) for s in (1,2) for f in F]      # the queue of 2026-12-28 also held a names condition; dropped by decision, see logs/development_log.md
GPUS = (2, 3); live, tries = [], {}
done = lambda j: (H/"runs"/f"no-{j[0]}_{j[1]}_seed{j[2]}"/"metrics.json").exists()
def free(g): return int(subprocess.check_output(["nvidia-smi","-i",str(g),"--query-gpu=memory.free","--format=csv,noheader,nounits"]))
(H/"runs").mkdir(exist_ok=True)                                  # added 2026-12-29: a fresh copy has no runs/
t0 = time.time()
while True:
    for p in [p for p in live if p[0].poll() is not None]:
        live.remove(p); print(f"{(time.time()-t0)/60:6.1f} min", "ok  " if done(p[2]) else "FAIL", p[2], "gpu", p[1], flush=True)
    todo = [j for j in J if not done(j) and j not in [p[2] for p in live] and tries.get(j,0) < 2]
    if not todo and not live: break
    want = dict(tuple(map(int, x.split(':'))) for x in (H/'parallel.txt').read_text().split())      # 'gpu:parallel', can be changed while running
    for g in GPUS:
        N = want.get(g, 0)
        if todo and sum(p[1]==g for p in live) < N and free(g) > 10000:
            j = todo.pop(0); tries[j] = tries.get(j,0)+1
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="1")
            e = open(H/"runs"/"stderr.txt","a")
            live.append((subprocess.Popen([PY, str(H/"run_one.py"), "--held-out", j[0], "--condition", j[1], "--seed", str(j[2])], env=env, stderr=e, stdout=e), g, j))
    time.sleep(3)
print("finished", sum(map(done,J)), "of", len(J))
