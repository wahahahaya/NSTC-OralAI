"""summarize_wfirst.py：以假的五折結果執行整支程式，再與另外計算的答案比較。"""
import json

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from conftest import CONFIG, NAMES

SHUFFLES = 4


@pytest.fixture
def summary(study):
    rng = np.random.default_rng(5)
    new_names = ["z", "F0_retrained", "F0", "F1", "wF0", "wF1", "no_textbook0"] + [f"{k}{s}" for s in range(SHUFFLES) for k in ("wF_shuffled", "F_shuffled")]
    old_names = ["z", "F0", "Fw0", "no_textbook0"] + [f"shuffled{s}" for s in range(SHUFFLES)]
    gain = {"F": 1.0, "wF": 1.5, "Fw": 1.2, "F0_retrained": 50}
    named = study.has & (rng.random(study.has.shape) < 0.7)
    def runs(names, test):
        out = {}
        for r in names:
            y = study.has[test]
            s = rng.normal(size=y.shape) + gain.get(r, gain.get(r.rstrip("0123456789"), 0)) * y
            missing = lambda v: np.where(named[test], v, np.nan)
            out[r] = {"score": s.round(1), "tooth": missing(rng.random(y.shape)), "lift": missing(rng.random(y.shape) * 3)}      # round：製造同分
        return out
    new = []
    for k, o in enumerate(study.old):
        o["runs"] = runs(old_names, o["test"])
        content = {"test": o["test"], "runs": runs(new_names, o["test"]), "chosen": [{"fold": k, "run": "wF, step w", "tau": 0.5, "lambda": 1.0, "epoch": 7, "inner": 0.8}], "facts": {"check": 0.0}, "models": {"wF0": (torch.eye(6), torch.ones(7, 6))}}
        torch.save(content, study.exp / f"folds/fold_{k}.pt")
        new.append(content)
    study.save_old()
    empty = {g: {c: {"mean": 0.0, "ci": [0.0, 0.0]} for c in NAMES} for g in ("z", "F", "Fw", "shuffled", "no_textbook")}
    (study.base / "experiments/results.json").write_text(json.dumps({p: {"values": empty} for p in ("alignment", "teeth", "lift")}))
    study.run("summarize_wfirst.py")
    return study, new, named, json.loads((study.exp / "results.json").read_text())


def test_auroc_is_the_mean_over_folds_and_seeds(summary):
    study, new, _, out = summary
    for l in (0, 6):
        folds = [[roc_auc_score(study.has[f["test"], l], f["runs"][r]["score"][:, l]) for f in new] for r in ("wF0", "wF1")]
        assert out["alignment"]["values"]["wF"][NAMES[l]]["mean"] == pytest.approx(np.mean(folds), abs=1e-4)
        assert out["alignment"]["per_run"]["wF"][NAMES[l]] == pytest.approx(np.mean(folds, 1).tolist(), abs=1e-4)


def test_interval_equals_resampling_patients_one_by_one(summary):
    """R5：每折內重抽病人。同一次抽樣用在所有模型，因此差值是配對的。"""
    study, new, _, out = summary
    rng = np.random.default_rng(0)
    value = {r: np.zeros(CONFIG["bootstrap"]) for r in ("z", "wF0", "wF1")}
    for f in new:
        m = len(f["test"]); y = study.has[f["test"], 0]
        drawn = rng.multinomial(m, np.full(m, 1 / m), CONFIG["bootstrap"])
        for b, times in enumerate(drawn):
            i = np.repeat(np.arange(m), times)
            for r in value:
                value[r][b] += (roc_auc_score(y[i], f["runs"][r]["score"][i, 0]) if 0 < y[i].sum() < len(i) else np.nan) / 5
    ci = lambda x: np.nanpercentile(x, [2.5, 97.5]).tolist()
    wF = (value["wF0"] + value["wF1"]) / 2
    assert out["alignment"]["values"]["z"]["caries"]["ci"] == pytest.approx(ci(value["z"]), abs=6e-4)
    assert out["alignment"]["values"]["wF"]["caries"]["ci"] == pytest.approx(ci(wF), abs=6e-4)
    assert out["alignment"]["differences"]["wF - z"]["caries"]["ci"] == pytest.approx(ci(wF - value["z"]), abs=6e-4)


def test_means_over_findings(summary):
    *_, out = summary
    for part in ("alignment", "teeth", "lift"):
        v = out[part]["values"]["F"]
        assert v["taught_mean"]["mean"] == pytest.approx(np.mean([v[c]["mean"] for c in NAMES[:6]]), abs=1e-4)      # 不含沒教過的
        assert v["four_mean"]["mean"] == pytest.approx(np.mean([v[c]["mean"] for c in NAMES[:4]]), abs=1e-4)


def test_tooth_measures_only_use_patients_with_a_named_tooth(summary):
    study, new, named, out = summary
    order = np.concatenate([f["test"] for f in new])
    for l in (1, 6):
        lift = np.concatenate([f["runs"]["z"]["lift"][:, l] for f in new])[named[order, l]]
        assert out["DPRs_with_named_tooth"][NAMES[l]] == named[:, l].sum() == len(lift)
        assert out["lift"]["values"]["z"][NAMES[l]]["mean"] == pytest.approx(lift.mean(), abs=1e-4)


def test_permutation_p_counts_the_run_itself(summary):
    """p =（1 + 不小於真實結果的打亂次數）/（1 + 打亂次數）；20 次時最小為 1/21。"""
    *_, out = summary
    for part in ("alignment", "lift"):
        r = out[part]
        for c in NAMES:
            better = sum(x >= r["values"]["wF"][c]["mean"] for x in r["per_run"]["wF_shuffled"][c])
            assert r["p_against_shuffled"]["wF"][c] == pytest.approx((1 + better) / (1 + SHUFFLES), abs=1e-4)
    assert out["alignment"]["p_against_shuffled"]["wF"]["caries"] == pytest.approx(1 / (1 + SHUFFLES))


def test_both_orders_and_controls_are_listed(summary):
    """R4。重新訓練後只供核對的 F0_retrained（這裡刻意設為極高分）不可混入 F。"""
    *_, out = summary
    values = out["alignment"]["values"]
    assert {"z", "F", "wF", "Fw", "wF_shuffled", "Fw_shuffled"} <= set(values)
    assert len(out["alignment"]["per_run"]["F"]["caries"]) == 2
    assert values["F"]["caries"]["mean"] < 0.95
