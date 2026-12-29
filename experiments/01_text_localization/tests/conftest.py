"""測試共用工具：把公開的程式原封不動複製到暫存資料夾再執行，不會寫入本資料夾，也不需要私人資料。"""
import os
import runpy
import shutil
import sys
from pathlib import Path

import pytest
import yaml

FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stand_in                                                       # noqa: E402

sys.dont_write_bytecode = True


class Workspace:
    """程式的暫存複本，加上假的 configs/paths.yaml。"""

    def __init__(self, root):
        self.exp, self.old = root / "exp", root / "old"
        self.code, self.splits = root / "code", root / "splits"
        for d in (self.exp / "configs", self.old, self.code / "methods/NTSC/configs", self.splits):
            d.mkdir(parents=True)
        for f in FOLDER.glob("*.py"):
            shutil.copy(f, self.exp / f.name)
        (self.code / "methods/NTSC/configs/experiment.yaml").write_text("epochs: 3\nencoder: x\n")
        (self.exp / "configs/paths.yaml").write_text(yaml.safe_dump(
            {"oral_code": str(self.code), "first_year_outputs": str(self.old), "splits": str(self.splits)}))

    def run(self, script, *argv):
        """以 __main__ 執行一支程式，回傳它的全域變數。"""
        sys.argv = [script, *map(str, argv)]
        sys.path.insert(0, str(self.exp))
        os.chdir(self.exp)
        return runpy.run_path(str(self.exp / script), run_name="__main__")


@pytest.fixture
def isolated():
    """還原 sys.path、sys.argv、工作目錄與測試期間新增的模組。"""
    path, argv, cwd, env = list(sys.path), list(sys.argv), os.getcwd(), dict(os.environ)
    ours = lambda n: n.split(".")[0] in ("methods", "tools", "common", "paths", "fast")
    for name in [n for n in sys.modules if ours(n)]:
        del sys.modules[name]
    stand_in.install()
    yield
    sys.path[:], sys.argv[:] = path, argv
    os.chdir(cwd)
    os.environ.clear(); os.environ.update(env)
    for name in [n for n in sys.modules if ours(n)]:
        del sys.modules[name]


@pytest.fixture
def ws(tmp_path, isolated):
    return Workspace(tmp_path)
