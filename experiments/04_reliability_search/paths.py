"""讀取 configs/paths.yaml。公開版的程式不寫任何電腦路徑。"""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent


def get(key):
    file = ROOT / "configs/paths.yaml"
    if not file.exists():
        raise FileNotFoundError(f"找不到 {file}：請複製 configs/paths.example.yaml 為 configs/paths.yaml，再填入自己的路徑")
    value = (yaml.safe_load(file.read_text(encoding="utf-8")) or {}).get(key)
    if not value:
        raise KeyError(f"configs/paths.yaml 沒有設定 {key}")
    return Path(value).expanduser()
