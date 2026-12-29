"""validate_sample_size.py、bcd_v44.py、e_v44.py：樣本數與檢定力的公式。"""
import importlib

import numpy as np
import pytest
from scipy.stats import binom, binomtest, norm

from conftest import FOLDER, functions_of

delong_z, power = functions_of("validate_sample_size.py", "delong_z", "power")


def test_delong_matches_the_pairwise_definition():
    """照 DeLong 的定義，用逐對比較計算兩個 AUC 之差的變異數。"""
    rng = np.random.default_rng(0)
    m, n = 25, 60
    base_e, base_n = rng.standard_normal((3, m)) + 0.8, rng.standard_normal((3, n))
    x1, y1, x2, y2 = base_e, base_n, base_e + rng.standard_normal((3, m)) + 0.5, base_n + rng.standard_normal((3, n))
    for k, z in enumerate(delong_z(x1, y1, x2, y2)):
        win = [(x[k][:, None] > y[k][None]).astype(float) for x, y in ((x1, y1), (x2, y2))]
        d = win[1] - win[0]
        variance = d.mean(1).var(ddof=1) / m + d.mean(0).var(ddof=1) / n
        assert z == pytest.approx(d.mean() / np.sqrt(variance))
    assert delong_z(x1, y1, x2, y2) == pytest.approx(-delong_z(x2, y2, x1, y1))


def test_power_at_zero_gain_is_the_nominal_level_and_grows_with_events():
    assert power(100, 4, 0.70, 0.0, 0.8) == pytest.approx(0.05, abs=0.02)
    values = [power(e, 4, 0.70, 0.05, 0.8) for e in (50, 100, 200)]
    assert values == sorted(values) and values[2] > values[0] + 0.2
    assert power(100, 4, 0.70, 0.05, 0.8) > power(100, 4, 0.70, 0.05, 0.6)     # 兩個分數愈相關，差異愈容易偵測
    assert power(50, 4, 0.7, 0.05, 0.8, seed=3) == power(50, 4, 0.7, 0.05, 0.8, seed=3)


def test_planted_auc_equals_the_requested_auc():
    """雙常態分數平移 √2·Φ⁻¹(AUC)，實際的 AUC 就是設定值。"""
    rng = np.random.default_rng(1)
    for a in (0.70, 0.75):
        x, y = rng.standard_normal(400000) + np.sqrt(2) * norm.ppf(a), rng.standard_normal(400000)
        assert (x > y).mean() == pytest.approx(a, abs=0.003)


def test_the_script_writes_its_table(ws):
    """整支程式執行一次；為了時間，只把模擬次數由 2000 減為 200。"""
    script = ws.exp / "quick_sample_size.py"
    script.write_text((ws.exp / "validate_sample_size.py").read_text(encoding="utf-8").replace("sims=2000", "sims=200"), encoding="utf-8")
    rows = ws.run("quick_sample_size.py")["out"]
    assert (ws.exp / "outputs/sample_size.json").exists()
    assert {(r["events"], r["rho"]) for r in rows} == {(e, r) for e in (50, 75, 100, 150, 200) for r in (0.6, 0.8)}
    gain = {(r["events"], r["rho"]): r["gain"] for r in rows}
    assert gain[200, 0.8] < gain[50, 0.8] and gain[50, 0.8] < gain[50, 0.6]


def test_the_script_runs_in_a_fresh_copy(tmp_path, monkeypatch):
    text = (FOLDER / "validate_sample_size.py").read_text(encoding="utf-8").replace("sims=2000", "sims=20")
    monkeypatch.chdir(tmp_path)
    exec(compile(text, "validate_sample_size.py", "exec"), {})


@pytest.fixture(scope="module")
def B(ws):
    return importlib.import_module("bcd_v44")


def test_wilson_half_width(B):
    rows = B.part_d()
    assert len(rows) == 12
    for r in rows:
        m = r["n"] / r["design_effect"]
        if m == int(m):
            ci = binomtest(round(m * r["accuracy"]), int(m)).proportion_ci(method="wilson")
            assert r["wilson_half"] == pytest.approx((ci.high - ci.low) / 2, abs=1e-4)
        assert r["wald_half"] == pytest.approx(1.96 * np.sqrt(r["accuracy"] * (1 - r["accuracy"]) / m), abs=1e-4)


def test_reader_study_baseline_and_type_one_error(B):
    """截距使平均正確率等於設定值；真差為 0 時，兩種分析的誤判率約為 5%。"""
    m = B.intercept(0.65)
    fresh = np.random.default_rng(9).standard_normal(400000) * B.TOTAL
    assert (1 / (1 + np.exp(-(m + fresh)))).mean() == pytest.approx(0.65, abs=0.002)
    null = B.study(4, 50, 0.0, 2000, 7)
    assert null["fixed_these"] == pytest.approx(0.05, abs=0.02)
    assert null["random_pop"] < 0.07
    assert null["fixed_pop"] > null["fixed_these"]                             # 用固定讀片者的算法推論到所有牙醫師，誤判較多
    assert B.study(4, 50, 0.2, 1000, 7)["fixed_these"] > 0.7


reject, pair_power, detect = functions_of("e_v44.py", "reject", "power", "detect")


def test_mcnemar_rejection_matches_scipy():
    for m in range(1, 41):
        p = np.array([binomtest(b, m, 0.5).pvalue for b in range(m + 1)])
        mid = p - binom.pmf(np.arange(m + 1), m, 0.5)
        for alpha in (0.05, 0.05 / 8):
            assert (reject(m, alpha, "exact") == (p < alpha)).all()
            assert (reject(m, alpha, "midp") == (mid < alpha)).all()


def test_pair_power_matches_enumerating_every_table():
    """列舉 n 對中『只有甲對、只有乙對』的所有組合，以多項分布加總。"""
    from math import comb
    n, psi, d = 30, 0.3, 0.2
    up, down = (psi + d) / 2, (psi - d) / 2
    total = sum(comb(n, b) * comb(n - b, c) * up**b * down**c * (1 - psi) ** (n - b - c)
                for b in range(n + 1) for c in range(n + 1 - b) if b + c and binomtest(b, b + c, 0.5).pvalue < 0.05)
    assert pair_power(n, psi, d, 0.05, "exact") == pytest.approx(total, abs=1e-8)


def test_exact_test_keeps_the_level_and_detectable_difference_is_the_smallest():
    assert all(pair_power(n, psi, 0, 0.05, "exact") <= 0.05 for n in (50, 100, 200) for psi in (0.2, 0.3))
    d = detect(100, 0.3, 0.05, "midp")
    assert pair_power(100, 0.3, d, 0.05, "midp") >= 0.8 > pair_power(100, 0.3, d - 0.0025, 0.05, "midp")
    assert detect(10, 0.2, 0.05, "exact") is None                              # 差異不可能超過不一致比例
