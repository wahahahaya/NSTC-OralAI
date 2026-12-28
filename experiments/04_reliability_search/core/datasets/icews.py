"""Load an ICEWS temporal knowledge graph as integer arrays [subject, relation, object, day]."""
from pathlib import Path
import numpy as np


def load_split(path):
    return np.loadtxt(path, dtype=np.int64, usecols=(0, 1, 2, 3))


def load_dataset(data_path):
    root = Path(data_path)
    num_ent, num_rel = [int(x) for x in (root / "stat.txt").read_text().split()[:2]]
    splits = {name: load_split(root / f"{name}.txt") for name in ("train", "valid", "test")}
    return splits, num_ent, num_rel


def add_inverse(quads, num_rel):
    """Queries in both directions, as in the original RAPTOR code: inverse relation = r + num_rel + 1."""
    inverse = quads[:, [2, 1, 0, 3]].copy()
    inverse[:, 1] += num_rel + 1
    return np.concatenate([quads, inverse], axis=0)
