"""Runs train.py for every (rel, seed) that is not done, on GPU 2 and 3 only, up to 10 per card. Safe to start again: train.py resumes."""
import fcntl, os, subprocess, sys, time
from pathlib import Path
lock = open("logs/queue.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
PY = sys.executable
jobs = [(r, s) for s in (0, 1, 2) for r in ("ones", "fuzzy")] + [(r, s) for s in (0, 1, 2) for r in ("logistic", "oracle")] + [(r, s) for s in (3, 4) for r in ("ones", "fuzzy", "logistic", "oracle")]
SLOTS, NEED, running, tries = 10, 8300 + 5000, [], {}
free = lambda gpu: int(subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
def say(*x): open("logs/queue.log", "a").write(time.strftime("%H:%M:%S ") + " ".join(map(str, x)) + "\n")
say("scheduler start")
while True:
    for x in running[:]:
        if x[0].poll() is not None:
            running.remove(x); say("end", x[1], x[2], "code", x[0].returncode)
            if x[0].returncode: tries[x[2]] = tries.get(x[2], 0) + 1
    active = {x[2] for x in running}
    todo = [j for j in jobs if j not in active and not Path(f"runs/{j[0]}_seed{j[1]}/done.json").exists() and tries.get(j, 0) < 3]
    if not todo and not running: break
    for gpu in "32":                                                             # GPU 3 first; GPU 2 belongs to another job unless idle
        if gpu == "2" and not any(x[1] == "2" for x in running) and free("2") < 90000: continue
        mine = [x for x in running if x[1] == gpu]
        young = sum(time.time() - x[3] < 60 for x in mine)                       # memory not yet taken
        if todo and len(mine) < SLOTS and free(gpu) - 8300 * young >= NEED:
            j = todo.pop(0); env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            f = open(f"logs/{j[0]}_seed{j[1]}.out", "a")
            running.append((subprocess.Popen([PY, "train.py", "--rel", j[0], "--seed", str(j[1])], env=env, stdout=f, stderr=f), gpu, j, time.time())); say("start gpu", gpu, j)
    time.sleep(5)
say("all finished"); print(open("logs/queue.log").read())
