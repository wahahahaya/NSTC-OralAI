"""測試共用工具：把公開的程式原封不動複製到暫存資料夾再執行，並以固定種子產生 48 維的假特徵。

假特徵沒有醫學意義。用 48 維而不是正式的 576 維，讓 CPU 也能在一分鐘內跑完。
f_check.py、f_prof.py、f_test.py 是當天的核對程式，需要私人資料或 GPU，以下面的 collect_ignore 排除。"""
import ast
import importlib
import os
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

FOLDER = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
PATIENTS, DIMS = 3386, 48
collect_ignore = ["f_check.py", "f_prof.py", "f_test.py"]              # pytest 預設也會收集 *_test.py，因此 f_test.py 須明確排除


class Workspace:
    def __init__(self, root):
        self.exp = root / "exp"
        for f in [*FOLDER.glob("*.py"), *FOLDER.glob("tools/*.py")]:
            target = self.exp / f.relative_to(FOLDER)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, target)
        for d in ("configs", "outputs", "results/raw"):
            (self.exp / d).mkdir(parents=True)
        rng = np.random.default_rng(0)
        factor = rng.standard_normal((PATIENTS, 12))
        z = factor @ rng.standard_normal((12, DIMS)) + 2 * rng.standard_normal((PATIENTS, DIMS))
        present = factor[:, :7] + 0.5 * rng.standard_normal((PATIENTS, 7)) > np.array([0.9, 0.1, 1.1, 0.3, 0.6, -0.3, 1.4])
        count = present * rng.integers(1, 5, (PATIENTS, 7)).astype(float)
        np.savez(self.exp / "outputs/features.npz", z=z, count=count, area=count * rng.uniform(200, 4000, count.shape), brightness=rng.normal(110, 12, PATIENTS))
        self.set_paths(features=str(self.exp / "outputs/features.npz"))

    def set_paths(self, **values):
        (self.exp / "configs/paths.yaml").write_text(yaml.safe_dump(values))

    def run(self, script, *argv):
        """以 __main__ 執行一支程式，回傳它的全域變數。"""
        old, cwd = list(sys.argv), os.getcwd()
        sys.argv = [script, *map(str, argv)]
        os.chdir(self.exp)
        try:
            return runpy.run_path(str(self.exp / script), run_name="__main__")
        finally:
            sys.argv[:] = old
            os.chdir(cwd)


@pytest.fixture(scope="session")
def ws(tmp_path_factory):
    space = Workspace(tmp_path_factory.mktemp("work"))
    path = list(sys.path)
    sys.path.insert(0, str(space.exp))
    yield space
    sys.path[:] = path


@pytest.fixture(scope="session")
def F(ws):
    """f_v44.py：時間濾波的模擬。固定用 CPU，讓有無 GPU 的電腦結果一致。"""
    module = importlib.import_module("f_v44")
    module.DEV = "cpu"
    torch.set_num_threads(2)
    return module


@pytest.fixture(scope="session")
def P(ws):
    """p8_v44.py：樣本數的模擬，與 f_v44.py 各自獨立實作。"""
    return importlib.import_module("p8_v44")


def functions_of(script, *names, **given):
    """只取出一支程式中的幾個函式，不執行其餘內容（有些程式一匯入就開始計算並寫檔）。"""
    source = (FOLDER / script).read_text(encoding="utf-8")
    nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.FunctionDef) and n.name in names)]
    space = dict(given)
    exec(compile(ast.Module(nodes, []), script, "exec"), space)
    return [space[n] for n in names]
