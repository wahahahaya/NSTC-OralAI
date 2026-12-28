"""Mean-pool the frozen AIDPR features of each Dutch image and count its marked findings. Writes one array file, rows in random order, no image names."""
import glob, os, logging
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
R = str(paths.get("first_year_outputs"))
def one(path):
    stem = os.path.basename(path)[:-7]; split = path.split("/")[-2]
    p = np.load(f"{R}/prep/{split}/{stem}.npz"); f = np.load(path).astype(np.float32); h, w = p["image"].shape
    cells = [(192, 16), (384, 32)]; pooled, at = [], 0              # two backbone levels stored one after the other
    for c, cell in cells:
        n = c * -(-h // cell) * -(-w // cell); pooled.append(f[at:at + n].reshape(c, -1).mean(1)); at += n
    assert at == len(f), (at, len(f))
    kinds = p["lesion_finding"]; count = np.bincount(kinds, minlength=7)[:7]
    area = np.zeros(7); start = p["lesion_start"]
    for i, k in enumerate(kinds):
        if k < 7: area[k] += p["lesion_pixels"][start[i]:start[i + 1]].sum()
    return np.r_[np.concatenate(pooled), count, area, p["image"].mean(), stem.split("OPT")[0].__hash__() % (2**52)]
if __name__ == "__main__":
    os.environ["PYTHONHASHSEED"] = "0"
    files = sorted(glob.glob(f"{R}/features/aidpr/nl_*/*_v0.npy")); print(len(files))
    with ProcessPoolExecutor(6) as ex: x = np.stack(list(ex.map(one, files, chunksize=16)))
    x = x[np.random.default_rng(0).permutation(len(x))]
    _, person = np.unique(x[:, -1], return_inverse=True)
    first = np.unique(person, return_index=True)[1]                 # one image per person
    print("images", len(x), "persons", len(first)); x = x[np.sort(first)]
    os.makedirs("outputs", exist_ok=True)
    np.savez("outputs/features.npz", z=x[:, :576], count=x[:, 576:583], area=x[:, 583:590], brightness=x[:, 590])
    print(x[:, 576:583].mean(0), (x[:, 576:583] > 0).mean(0))
