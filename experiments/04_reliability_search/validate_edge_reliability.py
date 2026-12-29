"""核對兩件事：文件上的示意數字算得對；專案的模糊評分與公式一致。直接執行：python validate_edge_reliability.py
搜尋時如何使用路徑可靠度，由 tests/test_path_search.py 檢查。"""
import numpy as np

from core.algorithms.reliability import RULES, fuzzy_score


def rule_score(mu, c):
    return float(np.dot(mu, c) / np.sum(mu))


def validate_rule_score():
    value = rule_score([0.8, 0.2], [0.9, 0.1])
    assert abs(value - 0.74) < 1e-9, value
    print(f"規則分數 (0.8×0.9 + 0.2×0.1) / (0.8 + 0.2) = {value:.2f}")


def validate_project_score_equals_formula():
    x = np.random.default_rng(1).uniform(size=(500, 4))
    c = [score for _, score in RULES]
    by_formula = []
    for row in x:
        mu = [np.prod([v if part else 1 - v for v, part in zip(row, parts) if part is not None]) for parts, _ in RULES]
        by_formula.append(rule_score(mu, c))
    gap = float(np.abs(fuzzy_score(x) - by_formula).max())
    print(f"專案的模糊評分與公式的最大差距：{gap:.1e}")
    assert gap < 1e-12, gap


def validate_figure_13():
    for name, edges, shown in (("a", (0.95, 0.90), 0.86), ("b", (0.95, 0.30), 0.29), ("d", (0.95, 0.92), 0.87)):
        product = float(np.prod(edges))
        assert abs(product - shown) <= 0.0051, (name, product, shown)
        print(f"路徑 {name}：{' × '.join(f'{e:.2f}' for e in edges)} = {product:.4f}，圖上寫 {shown}")


def validate_more_support_never_lowers_the_score():
    grid = np.linspace(0, 1, 21)
    others = np.random.default_rng(0).uniform(size=(200, 3))
    lowest = min(np.diff(fuzzy_score(np.column_stack([grid, np.tile(o, (21, 1))]))).min() for o in others)
    assert np.isfinite(lowest)
    print(f"佐證增加時，模糊分數的最小變化為 {lowest:+.4f}（不應小於 0）")
    assert lowest >= -1e-12, lowest


if __name__ == "__main__":
    validate_rule_score()
    validate_project_score_equals_formula()
    validate_figure_13()
    validate_more_support_never_lowers_the_score()
    print("全部通過")
