"""batch.py 與 run_one.py：排隊、續跑與失敗重試。不訓練，也不需要 GPU。"""
import ast
import json
import logging
import os
import sys
import types

import pytest

from conftest import FOLDER

FAKE_RUN = """import sys, json
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
name = f"no-{a['--held-out']}_{a['--condition']}_seed{a['--seed']}"
here = Path(__file__).resolve().parent
with open(here / "calls.txt", "a") as f: f.write(name + "\\n")
if name == "no-implant_facts_seed1": sys.exit(1)
(here / "runs" / name).mkdir(parents=True, exist_ok=True)
(here / "runs" / name / "metrics.json").write_text("{}")
"""


@pytest.fixture
def queue(ws, tmp_path, monkeypatch):
    """假的 run_one.py 與 nvidia-smi；GPU 2、3 各同時執行 4 個。"""
    (ws.exp / "run_one.py").write_text(FAKE_RUN)
    (ws.exp / "parallel.txt").write_text("2:4 3:4")
    tool = tmp_path / "bin/nvidia-smi"
    tool.parent.mkdir(); tool.write_text("#!/bin/sh\necho 20000\n"); tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}{os.pathsep}{os.environ['PATH']}")
    import time
    pause = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: pause(0.01))
    return ws


def test_queue_skips_finished_runs_and_tries_a_failed_one_twice(queue):
    done = queue.exp / "runs/no-caries_facts_seed1"
    done.mkdir(parents=True); (done / "metrics.json").write_text("{}")
    env = queue.run("batch.py")
    calls = (queue.exp / "calls.txt").read_text().split()
    assert "no-caries_facts_seed1" not in calls                                # R5：已完成的略過
    assert calls.count("no-implant_facts_seed1") == 2                          # 失敗的共試兩次
    assert len(calls) == len(set(calls)) + 1
    names = {f"no-{f}_{c}_seed{s}" for f, c, s in env["J"]}
    assert set(calls) == names - {"no-caries_facts_seed1"}


def test_queue_starts_in_a_fresh_copy(queue):
    queue.run("batch.py")


def test_job_list_matches_the_spec():
    """R2：每種徵象補跑正確描述種子 1–2、隨機置換種子 1–4；種子 0 沿用第一次預試。"""
    tree = ast.parse((FOLDER / "batch.py").read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("F", "J"):
            exec(compile(ast.Module([node], []), "batch.py", "exec"), values)
    assert len(values["F"]) == 7 and len(set(values["J"])) == len(values["J"])
    wanted = {(f, "facts", s) for f in values["F"] for s in (1, 2)} | {(f, "shuffled", s) for f in values["F"] for s in (1, 2, 3, 4)}
    assert set(values["J"]) - wanted == {("caries", "shuffled", 0)}            # 另外重跑一次種子 0；summarize.py 不讀這一個
    assert wanted <= set(values["J"])


@pytest.fixture
def fake_trainer(ws):
    """替代的 trainer：記錄收到的設定，不訓練。"""
    import pandas as pd
    import torch
    seen = []
    trainer = sys.modules["methods.NTSC.engines.trainer"]
    def run(train, val, facts, encode, where, config, device):
        seen.append(dict(config=config, train=train, val=val, vectors=encode(["a", "b"]), loss=trainer.batch_loss, evaluate=trainer.evaluate))
        return {"auroc": 0.5}, {"x": torch.zeros(1)}, pd.DataFrame({"image_id": ["s0OPT1"], "auroc": [0.5]})
    trainer.run = run
    fast = types.ModuleType("fast")
    fast.batch_loss, fast.evaluate, fast.sleep_while_waiting = "quick loss", "quick evaluate", lambda: 0
    sys.modules["fast"] = fast
    for split in ("nl_train", "nl_val"):
        (ws.splits / f"{split}.txt").write_text(f"{split}0OPT1\n")
    (ws.old / "facts").mkdir(); (ws.old / "facts/facts.csv").write_text("fact_id,finding\nF1,caries\n")
    yield seen
    root = logging.getLogger()
    for h in [h for h in root.handlers if isinstance(h, logging.FileHandler)]:
        h.close(); root.removeHandler(h)


ARGS = ("--held-out", "caries", "--condition", "shuffled", "--seed", 3, "--fake-text")


def test_one_run_passes_its_settings_and_writes_metrics_last(ws, fake_trainer):
    ws.run("run_one.py", *ARGS, "--epochs", 1)
    (seen,) = fake_trainer
    assert {k: seen["config"][k] for k in ("held_out", "condition", "seed", "epochs")} == dict(held_out="caries", condition="shuffled", seed=3, epochs=1)
    assert seen["train"].split.unique().tolist() == ["nl_train"] and seen["val"].split.unique().tolist() == ["nl_val"]
    assert (seen["loss"], seen["evaluate"]) == ("quick loss", "quick evaluate")
    out = ws.exp / "runs/no-caries_shuffled_seed3"
    stored = json.loads((out / "metrics.json").read_text())
    assert stored["auroc"] == 0.5 and stored["config"]["seed"] == 3
    assert not (out / "metrics.tmp").exists() and (ws.exp / "outputs/models/no-caries_shuffled_seed3.pt").exists()


def test_finished_run_exits_before_training(ws, fake_trainer):
    out = ws.exp / "runs/no-caries_shuffled_seed3"
    out.mkdir(parents=True); (out / "metrics.json").write_text('{"kept": 1}')
    with pytest.raises(SystemExit) as stop:
        ws.run("run_one.py", *ARGS)
    assert stop.value.code == 0 and fake_trainer == []
    assert json.loads((out / "metrics.json").read_text()) == {"kept": 1}


def test_diagnosis_groups_cover_the_fifteen_facts_once():
    """單元 02 的分組表：4、5、2、3、1 條，互不重複，共 15 條。"""
    tree = ast.parse((FOLDER / "per_fact.py").read_text(encoding="utf-8"))
    groups = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "G")
    assert [len(v) for v in groups.values()] == [4, 5, 2, 3, 1]
    assert len(set(sum(groups.values(), []))) == 15
