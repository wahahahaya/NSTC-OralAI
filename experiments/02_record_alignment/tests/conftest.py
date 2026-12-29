"""測試共用工具：把公開的程式原封不動複製到暫存資料夾再執行，並以固定種子產生假資料。"""
import importlib
import os
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stand_in                                                       # noqa: E402

sys.dont_write_bytecode = True
torch.set_num_threads(2)
TAUGHT = ["caries", "periapical_radiolucency", "residual_root", "bone_loss", "taught_five", "taught_six"]
UNTAUGHT = ["untaught_one"]
NAMES = TAUGHT + UNTAUGHT
CONFIG = {"taught": TAUGHT, "untaught": UNTAUGHT, "folds": 5, "bootstrap": 200, "inner_share": 0.25, "sentences_per_score": 2,
          "hot_share": 0.05, "lambda": [0.1, 1.0, 10.0], "epochs": 9, "seeds": 2, "shuffles": 3, "tooth": {}}


class Workspace:
    """程式的暫存複本，加上假的 configs/paths.yaml 與假的第一次實驗輸出。"""

    def __init__(self, root):
        self.exp, self.base = root / "exp", root / "base"
        for d in (self.exp / "configs", self.exp / "outputs", self.exp / "heat", self.exp / "folds", self.base / "experiments",
                  self.base / "findings", self.base / "extra", self.base / "z", root / "code"):
            d.mkdir(parents=True)
        for f in FOLDER.glob("*.py"):
            shutil.copy(f, self.exp / f.name)
        (self.exp / "configs/paths.yaml").write_text(yaml.safe_dump(
            {"oral_code": str(root / "code"), "second_year_outputs": str(self.base), "example_patient": "s013"}))

    def load(self, name="run_wfirst"):
        sys.path.insert(0, str(self.exp))
        return importlib.import_module(name)

    def run(self, script):
        sys.path.insert(0, str(self.exp))
        sys.argv = [script]
        os.chdir(self.exp)
        return runpy.run_path(str(self.exp / script), run_name="__main__")


@pytest.fixture
def ws(tmp_path):
    path, argv, cwd = list(sys.path), list(sys.argv), os.getcwd()
    ours = lambda n: n.split(".")[0] in ("methods", "tools", "paths", "run_wfirst")
    clean = lambda: [sys.modules.pop(n) for n in list(sys.modules) if ours(n)]
    clean()
    stand_in.install()
    yield Workspace(tmp_path)
    sys.path[:], sys.argv[:] = path, argv
    os.chdir(cwd)
    clean()


@pytest.fixture
def study(ws):
    """100 位假病人的第一次實驗輸出：病歷、句子、五折。"""
    rng = np.random.default_rng(0)
    patients = [f"s{k:03d}" for k in range(100)]
    fold = rng.permutation(100) % 5
    has = rng.random((100, len(NAMES))) < 0.4
    for k in range(5):                                                # 每折每種 finding 至少各有 4 位陽性與陰性
        own = np.flatnonzero(fold == k)
        has[own[:4]], has[own[4:8]] = True, False
    rows, sentences = [], [f"{n} sentence {j}" for n in NAMES for j in range(3)]
    for p, k in zip(patients, has):
        for l in np.flatnonzero(k):
            j = int(rng.integers(3))
            rows.append({"patient_id": p, "label": NAMES[l], "text": sentences[3 * l + j].upper(), "teeth": "35 36" if j else ""})
    rows += [{"patient_id": "s000", "label": "not_a_finding", "text": "x", "teeth": ""}, {"patient_id": "zzz", "label": "caries", "text": "x", "teeth": ""}]
    pd.DataFrame(rows).to_csv(ws.base / "findings/findings.csv", index=False)
    shuffled = rng.permutation(100)                                   # records.csv 的順序與存檔的病人順序不同
    pd.DataFrame({"patient_id": [patients[k] for k in shuffled], "age_band": [("young", "old")[k % 2] for k in shuffled]}).to_csv(ws.base / "records.csv", index=False)
    text = rng.normal(size=(len(sentences), 6)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    np.savez(ws.base / "extra/text.npz", sentences=np.array(sentences), scale=2.0, first=text)
    ws.patients, ws.fold, ws.has, ws.text = patients, fold, has, torch.from_numpy(text)
    ws.owner = torch.arange(len(NAMES)).repeat_interleave(3)
    ws.old = [{"patients": patients, "config": CONFIG, "test": np.flatnonzero(fold == k)} for k in range(5)]
    ws.save_old = lambda: [torch.save(o, ws.base / f"experiments/fold_{k}.pt") for k, o in enumerate(ws.old)]
    ws.save_old()
    return ws
