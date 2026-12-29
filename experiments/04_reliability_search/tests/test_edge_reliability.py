"""邊可靠度：每條邊是一個四元組（起始狀態、關係、後續狀態、日期）。"""
import numpy as np
import pytest

from core.algorithms.reliability import RULES, earlier_count, fit_logistic, fuzzy_score, probability, reliability_inputs
from core.datasets.corruption import corrupt


def graph(n=400, seed=0):
    rng = np.random.default_rng(seed)
    f = np.stack([rng.integers(0, 20, n), rng.integers(0, 4, n), rng.integers(0, 20, n), rng.integers(0, 100, n)], 1)
    return f[f[:, 0] != f[:, 2]]


def brute_force_score(x):
    """計畫書 2.6.2 節的公式：各規則評分 c_j 依符合程度 mu_j 加權平均。"""
    out = []
    for row in x:
        mu = [np.prod([1.0] + [v if part == 1 else 1 - v for v, part in zip(row, parts) if part is not None]) for parts, _ in RULES]
        c = [conclusion for _, conclusion in RULES]
        out.append(np.dot(mu, c) / np.sum(mu))
    return np.array(out)


def test_fuzzy_score_equals_the_formula():
    x = np.random.default_rng(1).uniform(size=(200, 4))
    assert np.allclose(fuzzy_score(x), brute_force_score(x))


def test_fuzzy_score_is_a_weighted_mean_of_the_rule_scores():
    x = np.random.default_rng(2).uniform(size=(500, 4))
    c = [conclusion for _, conclusion in RULES]
    assert (fuzzy_score(x) >= min(c)).all() and (fuzzy_score(x) <= max(c)).all()


def test_rules_cover_every_case():
    """任何輸入的符合程度總和都是 1，所以這組規則不會出現分母為 0。"""
    x = np.random.default_rng(3).uniform(size=(300, 4))
    total = sum(np.prod([np.ones(len(x))] + [x[:, i] if p == 1 else 1 - x[:, i] for i, p in enumerate(parts) if p is not None], axis=0) for parts, _ in RULES)
    assert np.allclose(total, 1.0)


@pytest.mark.parametrize("inputs, expected", [((1, 1, 1, 1), 0.95), ((0, 0, 0, 1), 0.10), ((0, 0, 0, 0), 0.50),
                                              ((1, 0, 1, 0), 0.80), ((1, 0, 0, 0), 0.60), ((0, 0, 1, 1), 0.35), ((0, 0, 1, 0), 0.60)])
def test_clear_cases_get_the_expected_rule(inputs, expected):
    """有佐證且近期發生：高分。紀錄很多卻沒有佐證：低分。紀錄太少：中間值，不當成錯誤。"""
    assert fuzzy_score(np.array([inputs], dtype=float))[0] == pytest.approx(expected)


def test_earlier_count_ignores_the_same_day_and_the_future():
    count, last = earlier_count(np.array([7, 7, 7, 7, 8]), np.array([3, 5, 5, 9, 9]))
    assert count.tolist() == [0, 1, 1, 3, 0]
    assert last.tolist() == [-1, 3, 3, 5, -1]


def test_reliability_never_reads_the_future():
    facts = graph()
    early = facts[:, 3] < 50
    changed = facts.copy()
    changed[~early, 2] = (changed[~early, 2] + 1) % 20
    assert np.allclose(reliability_inputs(facts, 20, 4)[early], reliability_inputs(changed, 20, 4)[early])


def test_inputs_and_probability_stay_in_range():
    facts = graph()
    x = reliability_inputs(facts, 20, 4)
    assert x.shape == (len(facts), 4) and (x >= 0).all() and (x <= 1).all()
    right = np.random.default_rng(0).uniform(size=len(x)) < 0.7
    p = probability(fit_logistic(x, right), x)
    assert (p >= 0.02).all() and (p <= 1).all()                         # 正值下限：避免對 0 取對數


def test_corruption_changes_only_the_object_of_marked_edges():
    facts = graph()
    before = facts.copy()
    recorded, marks = corrupt(facts, "false", 0.3, seed=5, last_day=99)
    assert np.array_equal(facts, before)                                # 不改動輸入
    assert marks.sum() == round(0.3 * len(facts))
    assert np.array_equal(recorded[~marks], facts[~marks])
    assert np.array_equal(recorded[marks][:, [0, 1, 3]], facts[marks][:, [0, 1, 3]])
    assert (recorded[marks, 2] != facts[marks, 2]).all() and (recorded[marks, 2] != recorded[marks, 0]).all()


def test_corruption_is_reproducible():
    a, b, c = (corrupt(graph(), "false", 0.3, seed=s, last_day=99)[0] for s in (5, 5, 6))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
