"""gk_heat.py：新舊熱圖的比較（相關、最熱 5% 重疊、名次）。

F(z)⊙g_k 的熱圖公式在未公開的 alignment.finding_heat 中，這裡用替代模組，因此只檢查比較方法，不檢查熱圖公式。"""
import json

import numpy as np
import pytest
import torch

from conftest import NAMES

PATIENT, WINDOW = 13, (slice(16, 136), slice(32, 232))                          # 程式比較的範圍


@pytest.fixture
def heat(study):
    rng = np.random.default_rng(3)
    A, g = torch.eye(6) + 0.2 * torch.randn(6, 6, generator=torch.Generator().manual_seed(0)), torch.exp(torch.randn(7, 6, generator=torch.Generator().manual_seed(1)))
    means = torch.nn.functional.normalize(torch.randn(7, 6, generator=torch.Generator().manual_seed(2)), dim=-1)
    for k, o in enumerate(study.old):
        lift = rng.random((len(o["test"]), 7)); lift[0, 1] = np.nan
        o.update(means=means, steps={"Fw": (A, g)}, runs={"Fw0": {"lift": lift}})
        torch.save({"models": {"wF0": (A, g)}}, study.exp / f"folds/fold_{k}.pt")
    own = study.old[study.fold[PATIENT]]
    study.row = int(np.flatnonzero(own["test"] == PATIENT)[0])
    own["runs"]["Fw0"]["lift"][study.row, [1, 2]] = [0.9, 5.0]                   # 殘根的倍數設為全部最高
    study.save_old()
    lab = np.arange(19 * 30).reshape(19, 30).repeat(8, 0).repeat(8, 1)
    inside = np.ones(19 * 30, bool); inside[:30] = False                        # 第一列區塊在評估範圍外
    np.savez(study.base / f"z/s{PATIENT:03d}.npz", lab=lab, inside=inside, z=rng.normal(size=(570, 6)).astype(np.float32))
    def compare(previous):
        np.savez(study.exp / f"heat/s{PATIENT:03d}_heat.npz", **{f"{n}_wF": previous(n) for n in NAMES[1:3]})
        study.run("gk_heat.py")
        with np.load(study.exp / f"outputs/s{PATIENT:03d}_gk_heat.npz") as f:
            grids = {n: f[f"{n}_Fg"] for n in NAMES[1:3]}
        return grids, json.loads((study.exp / "outputs/gk_heat.json").read_text())
    study.compare = compare
    return study


def test_same_map_has_correlation_one_and_full_overlap(heat):
    noise = np.random.default_rng(0).normal(size=(152, 240))
    grids, first = heat.compare(lambda n: noise)
    assert abs(first["residual_root"]["corr_with_wF"]) < 0.1
    _, same = heat.compare(lambda n: 3 * grids[n] + 1)                          # 線性變換不影響相關與排名
    _, opposite = heat.compare(lambda n: -grids[n])
    for n in NAMES[1:3]:
        assert same[n]["corr_with_wF"] == pytest.approx(1) and same[n]["hottest5pct_overlap"] == 1
        assert opposite[n]["corr_with_wF"] == pytest.approx(-1) and opposite[n]["hottest5pct_overlap"] == 0


def test_overlap_equals_counting_hot_cells(heat):
    noise = np.random.default_rng(1).normal(size=(152, 240))
    grids, out = heat.compare(lambda n: np.nan_to_num(noise + 2 * np.arange(152 * 240).reshape(152, 240) / 36480))
    new, old = grids["residual_root"][WINDOW], (noise + 2 * np.arange(152 * 240).reshape(152, 240) / 36480)[WINDOW]
    hot = lambda x: set(np.flatnonzero(x.ravel() >= np.percentile(x, 95)))
    a, b = hot(new), hot(old)
    assert out["residual_root"]["hottest5pct_overlap"] == pytest.approx(len(a & b) / len(a))


def test_place_among_all_patients(heat):
    """R3：名次以五折合併的所有病人計算，沒有牙位的病人（NaN）不算。"""
    _, out = heat.compare(lambda n: np.random.default_rng(2).normal(size=(152, 240)))
    lifts = [o["runs"]["Fw0"]["lift"][:, 1] for o in heat.old]
    lifts = [v for x in lifts for v in x if v == v]
    assert out["residual_root"]["place"] == 1 and out["residual_root"]["of"] == 100
    assert out["periapical_radiolucency"]["of"] == len(lifts) < 100
    assert out["periapical_radiolucency"]["place"] == 1 + sum(v > 0.9 for v in lifts)


def test_different_projection_stops_the_program(heat):
    """R4。"""
    k = heat.fold[PATIENT]
    torch.save({"models": {"wF0": (torch.eye(6), torch.ones(7, 6))}}, heat.exp / f"folds/fold_{k}.pt")
    with pytest.raises(AssertionError):
        heat.compare(lambda n: np.zeros((152, 240)))
