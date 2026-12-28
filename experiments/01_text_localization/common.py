"""Shared set-up of the P6 multi-seed runs: original NTSC modules, own output paths. No original file is changed."""
import sys, types, os, time
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import paths
sys.path.insert(0, str(paths.get("oral_code")))
# The tools folder of the original repository is no longer on this machine; only its log-file helper is imported, never called here.
for name, attr in (("tools", None), ("tools.psg", "psg_to_npa"), ("tools.run_with_log", "setup_file_logging")):
    m = types.ModuleType(name); m.__path__ = []
    if attr: setattr(m, attr, lambda *a, **k: None)
    sys.modules[name] = m
from pathlib import Path
import pandas as pd, yaml
OLD = paths.get("first_year_outputs")
HERE = Path(__file__).resolve().parent
SPLITS = paths.get("splits")
CODE = paths.get("oral_code") / "methods/NTSC"

def manifest(split):
    """image_id, patient_id, split in the order of the split file. Only nl_train / nl_val."""
    assert split in ("nl_train", "nl_val")
    ids = (SPLITS / f"{split}.txt").read_text().split()
    return pd.DataFrame({"image_id": ids, "patient_id": [i.split("OPT")[0] for i in ids], "split": split})

def base_config(**kw):
    c = yaml.safe_load((CODE / "configs/experiment.yaml").read_text())
    c.update(encoder="aidpr", text_encoder="embeddinggemma", **kw)
    return c

def facts():
    return pd.read_csv(OLD / "facts/facts.csv", keep_default_na=False)
