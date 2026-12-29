"""paths.py 的錯誤訊息。"""
import pytest


def test_missing_file_says_what_to_copy(ws):
    paths = ws.load("paths")
    (ws.exp / "configs/paths.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="paths.example.yaml"):
        paths.get("oral_code")


@pytest.mark.parametrize("text", ["", "other: /x\n", 'oral_code: ""\n'])
def test_missing_or_empty_key_is_an_error(ws, text):
    paths = ws.load("paths")
    (ws.exp / "configs/paths.yaml").write_text(text)
    with pytest.raises(KeyError, match="oral_code"):
        paths.get("oral_code")


def test_value_is_returned_as_path(ws):
    assert ws.load("paths").get("second_year_outputs") == ws.base
