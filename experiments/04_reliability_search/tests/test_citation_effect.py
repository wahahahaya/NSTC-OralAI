"""單元 02：以手算得出答案的小資料檢查。"""
import json

import numpy as np
import pytest

import citation_effect as C


def small():
    # 2 個種子 × 4 題（2 個事實，各兩個方向）
    right = np.array([[1, 1, 0, 0], [1, 0, 0, 1]], dtype=bool)
    bad = np.array([[0, 1, 1, 0], [1, 0, 1, 0]], dtype=bool)
    return right, bad


def test_four_groups_cover_every_question_once():                       # R2
    right, bad = small()
    groups = C.four_groups(right, bad)
    assert (sum(g.astype(int) for g in groups.values()) == 1).all()
    assert {k: int(v.sum()) for k, v in groups.items()} == {"right_clean": 2, "right_bad": 2, "wrong_clean": 2, "wrong_bad": 2}


def test_both_directions_of_a_fact_are_one_unit():                      # R5
    values = np.array([[1, 0, 1, 0], [1, 0, 0, 0]])                     # 第 0、2 題是同一事實
    assert C.by_fact(values).tolist() == [0.75, 0.0]


def test_hits_given_citation_matches_hand_count():                      # R3
    right = np.array([[1, 0, 0, 1, 1, 0]], dtype=bool)
    bad = np.array([[1, 1, 1, 0, 0, 0]], dtype=bool)
    out = C.hits_given_citation(right, bad, C.draws(3, 500))
    assert out["bad"]["value"] == pytest.approx(1 / 3)
    assert out["clean"]["value"] == pytest.approx(2 / 3)
    assert out["difference"]["value"] == pytest.approx(-1 / 3)


def test_empty_group_is_reported_as_not_computable():                   # R7
    right, _ = small()
    out = C.hits_given_citation(right, np.zeros_like(right), C.draws(2, 200))
    assert out["bad"]["value"] is None and "difference" not in out
    assert np.isnan(C.ratio(0, 0))


def test_paired_change_separates_removed_and_added():                   # R4
    before = {"right": np.array([[1, 0, 1, 0]], dtype=bool), "bad": np.array([[1, 1, 0, 0]], dtype=bool)}
    after = {"right": np.array([[1, 0, 1, 0]], dtype=bool), "bad": np.array([[0, 1, 1, 0]], dtype=bool)}
    out = C.paired_change(before, after, C.draws(2, 200))
    assert out["removed"]["value"] == pytest.approx(0.25)
    assert out["added"]["value"] == pytest.approx(0.25)
    assert out["change_bad"]["value"] == pytest.approx(0.0)
    assert out["change_right"]["value"] == pytest.approx(0.0)


def test_same_model_has_no_change_and_p_is_one():
    right, bad = small()
    d = {"right": right, "bad": bad}
    out = C.paired_change(d, d, C.draws(2, 200))
    assert out["change_bad"]["value"] == 0 and out["change_bad"]["p"] == 1.0


def test_load_reads_the_saved_arrays(tmp_path):
    for s in (0, 1):
        arrays = {}
        for arm in C.ARMS:
            arrays[f"test|{arm}|rank"] = np.array([1, 2, 1, 5], dtype=np.int16)
            arrays[f"test|{arm}|bad"] = np.array([0, 1, 0, 0], dtype=np.int16)
            arrays[f"test|{arm}|steps"] = np.array([2, 1, 0, 3], dtype=np.int16)
        np.savez(tmp_path / f"seed{s}.npz", **arrays)
    data = C.load(tmp_path, [0, 1])
    assert data["A"]["right"].tolist() == [[True, False, True, False]] * 2
    assert data["A"]["bad"].dtype == bool
    assert data["A"]["cited"].tolist() == [[True, True, False, True]] * 2
    with pytest.raises(FileNotFoundError):
        C.load(tmp_path, [0, 1, 2])


def test_stops_when_unit01_cannot_be_reproduced():                      # R6
    right, bad = small()
    result = C.analyse({arm: {"right": right, "bad": bad, "cited": np.ones_like(bad)} for arm in C.ARMS}, times=100)
    with pytest.raises(ValueError, match="題數"):
        C.check_against_unit01(result)
    result["n_questions"] = C.N_QUESTIONS
    with pytest.raises(ValueError, match="錯誤引用率"):
        C.check_against_unit01(result)


def test_two_denominators_of_the_wrong_citation_rate():
    """4 題中 1 題引用錯誤邊、1 題沒有查得路徑：占全部為 1/4，只計有路徑者為 1/3。"""
    d = {"right": np.zeros((1, 4), dtype=bool), "bad": np.array([[1, 0, 0, 0]], dtype=bool), "cited": np.array([[1, 1, 1, 0]], dtype=bool)}
    arm = C.analyse({"A": d}, times=100)["arms"]["A"]
    assert arm["wrong_citation_rate"]["value"] == pytest.approx(1 / 4)
    assert arm["wrong_citation_rate_with_path"]["value"] == pytest.approx(1 / 3)
    assert arm["no_path"]["value"] == pytest.approx(1 / 4)


def test_no_right_answer_is_reported_not_as_nan():                     # R7
    d = {"right": np.zeros((1, 4), dtype=bool), "bad": np.array([[1, 0, 0, 0]], dtype=bool), "cited": np.ones((1, 4), dtype=bool)}
    result = C.analyse({arm: d for arm in C.ARMS}, times=100)
    assert result["arms"]["A"]["right_answers_with_bad_evidence"]["value"] is None
    text = C.report(result)
    assert "無法計算" in text and "nan" not in text
    json.dumps(result, allow_nan=False)


def test_p_value_is_two_sided():
    samples = np.r_[np.full(975, 1.0), np.full(25, -1.0)]
    assert C.p_value(samples) == pytest.approx(2 * 26 / 1001)
