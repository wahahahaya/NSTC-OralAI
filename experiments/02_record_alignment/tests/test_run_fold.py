"""run_wfirst.py：讀取病歷，以及一折之內哪些病人用在哪一步。訓練由替代模組記錄，不真的訓練。"""
import numpy as np
import pytest
import torch

import stand_in
from conftest import CONFIG, NAMES


@pytest.fixture
def inputs(study):
    R = study.load()
    return R, R.read_inputs(CONFIG, torch.device("cpu"))


def test_records_are_matched_to_the_right_patient(study, inputs):
    _, (table, names, sentences, named, labels, vectors, scale) = inputs
    assert names == NAMES and scale == 2.0
    assert table.patient_id.tolist() == study.patients                         # 依存檔的順序，不依 records.csv
    assert table.age_band.tolist() == [("young", "old")[k % 2] for k in range(100)]
    assert (labels == study.has).all()                                         # 不在名單的 finding 與病人都不算
    assert (table.fold.to_numpy() == study.fold).all()
    for k, l in ((0, 0), (13, 3)):
        assert all(s // 3 == l for s in sentences[k][l])                       # 大寫句子仍對到自己的 finding
        assert named[k][l] in (set(), {35, 36})


@pytest.fixture
def one_fold(study, inputs):
    R, (table, names, sentences, named, labels, *_) = inputs
    R.use_new_order()
    z = torch.randn(100, 4, 6, generator=torch.Generator().manual_seed(1))
    spaces = {name: stand_in.Space(z, study.text, study.owner) for name in ("first", "random0", "random1")}
    fold = 2
    test = np.flatnonzero(study.fold == fold)
    A = torch.eye(6) + 0.2 * torch.randn(6, 6, generator=torch.Generator().manual_seed(2))
    step = {"tau": 0.5, "lambda": 3.0, "epoch": 4, "inner": 0.7}
    score = lambda A=None: {"score": R.E.scores_of(spaces["first"], test, 0.5, A)}
    old = {"test": test, "means": spaces["first"].means, "steps": {"F": [A]}, "runs": {"z": score(), "F0": score(A)},
           "chosen": [{"run": "z", "tau": 0.5}, {"run": "Fw, step F", **step}, {"run": "no_textbook, step F", **step}]}
    stand_in.CALLS.clear()
    result = R.run_fold(spaces, table, labels, sentences, None, fold, CONFIG, old, False)
    return dict(result=result, calls=list(stand_in.CALLS), test=test, labels=labels, bands=table.age_band.to_numpy(), A=A, spaces=spaces, sentences=sentences)


def test_test_patients_never_reach_training_or_selection(one_fold):
    test = set(one_fold["test"])
    for c in one_fold["calls"]:
        assert not test & set(c["index"])
        if c["check"] is not None:
            assert not test & set(c["check"][0]) and not set(c["index"]) & set(c["check"][0])
    index = one_fold["calls"][0]["index"]
    allowed = {s for k in index for x in one_fold["sentences"][k] for s in x}
    assert {s for pool in one_fold["spaces"]["first"].pools for s in pool} == allowed      # 句子也只來自訓練病人


def test_weights_are_trained_on_the_frozen_projection(one_fold):
    """R2：先訓練 F，再固定 F 訓練權重。種子 0 使用第一次存檔的 F。"""
    w_steps = [c for c in one_fold["calls"] if c["step"] == "w"]
    assert all(c["A"] is not None for c in w_steps) and all(c["A"] is None for c in one_fold["calls"] if c["step"] == "F")
    assert torch.equal(one_fold["result"]["models"]["wF0"][0], one_fold["A"])
    assert torch.equal(w_steps[0]["A"], one_fold["A"])


def test_best_inner_setting_is_reused_for_the_other_seeds(one_fold):
    chosen = next(c for c in one_fold["result"]["chosen"] if c["run"] == "wF, step w")
    assert (chosen["lambda"], chosen["epoch"], chosen["inner"]) == (1.0, 7, 0.8)            # 替代模組設定 λ＝1 的內層分數最高
    later = [c for c in one_fold["calls"] if c["step"] == "w" and c["check"] is None]
    assert later and all((c["lam"], c["epoch"]) == (1.0, 7) for c in later)


def test_shuffled_control_exchanges_records_inside_age_bands_of_training_patients(one_fold):
    """R3：打亂後重新訓練 F 與權重；訓練以外的病人不動，各年齡層的陽性數不變。"""
    labels, bands = one_fold["labels"], one_fold["bands"]
    wrong = [c for c in one_fold["calls"] if not (c["target"] == labels).all()]
    assert [c["step"] for c in wrong] == ["F", "w"] * CONFIG["shuffles"]
    for c in wrong:
        rest = np.setdiff1d(np.arange(100), c["index"])
        assert (c["target"][rest] == labels[rest]).all()
        for b in ("young", "old"):
            i = c["index"][bands[c["index"]] == b]
            assert (c["target"][i].sum(0) == labels[i].sum(0)).all()
    assert {f"wF_shuffled{s}" for s in range(3)} <= set(one_fold["result"]["runs"])


def test_built_in_checks_report_no_difference(one_fold):
    """程式自己記錄的核對值：w＝1 時與只有投影相同，且重現存檔的分數。"""
    facts = one_fold["result"]["facts"]
    for key in ("w1_wF_vs_F_score_max_abs", "w1_wF_vs_F_heat_max_abs"):
        assert facts[key] < 1e-5
    for key in ("means_max_abs_diff_to_stored", "z_score_max_abs_diff_to_stored", "F0_score_max_abs_diff_to_stored"):
        assert facts[key] == 0


def test_a_different_test_fold_stops_the_run(study, inputs):
    R, (table, names, sentences, named, labels, *_) = inputs
    with pytest.raises(AssertionError):
        R.run_fold({}, table, labels, sentences, None, 0, CONFIG, {"test": np.flatnonzero(study.fold == 1)}, False)
