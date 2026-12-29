"""paths.py 的錯誤訊息，以及 pytest 不收集舊的核對程式。"""
import subprocess
import sys

import pytest

from conftest import FOLDER, functions_of


@pytest.fixture
def get(tmp_path):
    from pathlib import Path
    import yaml
    (function,) = functions_of("paths.py", "get", ROOT=tmp_path, Path=Path, yaml=yaml)
    (tmp_path / "configs").mkdir()
    return function, tmp_path / "configs/paths.yaml"


def test_missing_file_says_what_to_copy(get):
    with pytest.raises(FileNotFoundError, match="paths.example.yaml"):
        get[0]("features")


@pytest.mark.parametrize("text", ["", "other: /x\n", 'features: ""\n'])
def test_missing_or_empty_key_is_an_error(get, text):
    get[1].write_text(text)
    with pytest.raises(KeyError, match="features"):
        get[0]("features")


def test_value_is_returned_as_path(get):
    get[1].write_text("features: a/b.npz\n")
    assert get[0]("features").parts == ("a", "b.npz")


def test_old_scripts_are_not_collected():
    done = subprocess.run([sys.executable, "-m", "pytest", "tests", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=FOLDER, capture_output=True, text=True)
    assert done.returncode == 0 and "test_paths.py" in done.stdout
    assert not any(old in done.stdout for old in ("f_check.py", "f_prof.py", "f_test.py"))
