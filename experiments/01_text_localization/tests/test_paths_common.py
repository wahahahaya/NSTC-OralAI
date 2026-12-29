"""paths.py 的錯誤訊息，以及 common.py 的資料清單規則。"""
import importlib
import sys

import pytest


@pytest.fixture
def paths(ws):
    sys.path.insert(0, str(ws.exp))
    return importlib.import_module("paths")


def test_missing_file_says_what_to_copy(paths, ws):
    (ws.exp / "configs/paths.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="paths.example.yaml"):
        paths.get("splits")


@pytest.mark.parametrize("text", ["", "other: /x\n", 'splits: ""\n'])
def test_missing_or_empty_key_is_an_error(paths, ws, text):
    (ws.exp / "configs/paths.yaml").write_text(text)
    with pytest.raises(KeyError, match="splits"):
        paths.get("splits")


def test_value_is_returned_with_home_expanded(paths, ws, monkeypatch):
    monkeypatch.setenv("HOME", str(ws.old))
    (ws.exp / "configs/paths.yaml").write_text("splits: ~/s\n")
    assert paths.get("splits") == ws.old / "s"


def test_manifest_keeps_order_and_reads_patient_from_name(ws):
    (ws.splits / "nl_val.txt").write_text("p2OPT1\np1OPT1\np2OPT2\n")
    sys.path.insert(0, str(ws.exp))
    table = importlib.import_module("common").manifest("nl_val")
    assert table.image_id.tolist() == ["p2OPT1", "p1OPT1", "p2OPT2"]
    assert table.patient_id.tolist() == ["p2", "p1", "p2"]


def test_manifest_refuses_the_test_split(ws):
    """R3：設定凍結前不讀測試集。"""
    (ws.splits / "nl_test.txt").write_text("p1OPT1\n")
    sys.path.insert(0, str(ws.exp))
    with pytest.raises(AssertionError):
        importlib.import_module("common").manifest("nl_test")
