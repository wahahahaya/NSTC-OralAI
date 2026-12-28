"""由您自己的 RAPTOR 原始碼複製兩個檔案。原始碼的授權尚未確定，所以本資料夾不附。
需要 configs/paths.yaml 的 raptor_code。只移除 agent.py 沒有用到的四行 import，其餘不變。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

UNUSED = ("import networkx as nx", "from more_itertools import chunked", "from model.environment import Env",
          "from dataset.baseDataset import baseDataset, QuadruplesDataset")
root, source = paths.ROOT, paths.get("raptor_code")
for name, target in (("model/a2c.py", "core/algorithms/a2c.py"), ("model/agent.py", "core/models/agent.py")):
    lines = (source / name).read_text(encoding="utf-8").splitlines(keepends=True)
    (root / target).write_text("".join(x for x in lines if x.strip() not in UNUSED), encoding="utf-8")
    print("wrote", target)
