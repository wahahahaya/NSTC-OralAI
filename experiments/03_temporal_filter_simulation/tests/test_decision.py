"""f_v44.run 與 f_summary_v44.py：完整流程、重抽區間與三項條件的判定。"""
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

JOBS = [("weak", 150, 1), ("none", 100, 2)]


@pytest.fixture(scope="module")
def whole(F):
    F.ITERS, before = 100, F.ITERS                                            # 測試只查流程與統計，不需要完全收斂
    yield F.run(JOBS, keep=True)
    F.ITERS = before


def weighted(s, y, w):
    use = w > 0
    return roc_auc_score(y[use], s[use], sample_weight=w[use])


def test_reported_difference_interval_and_p(whole):
    rows, made, pred, _ = whole
    for r, (row, d) in enumerate(zip(rows, made)):
        assert row["events"] == d["y"].sum()
        for k in row["auc"]:
            assert row["auc"][k] == pytest.approx(roc_auc_score(d["y"], pred[k][r].numpy()), abs=1e-5)
    row, d = rows[0], made[0]
    drawn = {k: np.array([weighted(pred[k][0].numpy(), d["y"], w) for w in d["W"]]) for k in ("M2", "M4", "M4s", "W1")}
    for key, a, b in (("m4_m2", "M4", "M2"), ("m4_w1", "M4", "W1"), ("m4_s", "M4", "M4s")):
        gap = drawn[a] - drawn[b]
        p = min(1, 2 * (1 + min((gap <= 0).sum(), (gap >= 0).sum())) / (len(gap) + 1))
        assert row[key][0] == pytest.approx(row["auc"][a] - row["auc"][b], abs=2e-5)
        assert row[key][1] == pytest.approx(p, abs=5e-3)
        assert row[key][2] == pytest.approx(gap.std(ddof=1), abs=2e-5)


@pytest.mark.parametrize("penalties", [(30.0,), None])
def test_when_the_filter_is_all_ones_m4_equals_m40(F, monkeypatch, penalties):
    """極大的懲罰使每個候選都是 w = 1：M4 與 M4₀ 的分數欄相關為 1。

    最後的預測不會完全相同：M4 以訓練病人標準化，M4₀ 以全部病人標準化，第二層 ridge 的懲罰因此略有不同。
    ridge 懲罰固定時差異極小；由內層折挑選時，偶爾會挑到不同的懲罰，此時只要求 AUC 差小於 0.001。"""
    monkeypatch.setattr(F, "LAMS", (1e9,)); monkeypatch.setattr(F, "ITERS", 50)
    if penalties:
        monkeypatch.setattr(F, "PENS", penalties)
    rows, _, pred, cols = F.run([("now", 200, 5)], keep=True)
    for q in range(25):
        assert np.corrcoef(cols["M4"][0, q, :, 0], cols["W1"][0, q, :, 0])[0, 1] == pytest.approx(1, abs=1e-9)
    assert abs(rows[0]["m4_w1"][0]) < 1e-3
    if penalties:
        assert np.corrcoef(pred["M4"][0], pred["W1"][0])[0, 1] > 1 - 1e-5


def test_run_is_reproducible_and_batching_does_not_matter(F, whole):
    rows = whole[0]
    alone = F.run(JOBS[:1])[0]
    assert alone == F.run(JOBS[:1])[0]
    assert alone["auc"]["M2"] == rows[0]["auc"]["M2"]
    for k, v in alone["auc"].items():
        assert v == pytest.approx(rows[0]["auc"][k], abs=2e-3)


def test_command_line_resumes_without_repeating(ws, tmp_path, monkeypatch):
    out = tmp_path / "rows.jsonl"
    kept = [{"scenario": "none", "target": e, "seed": 0} for e in (100, 150, 200, 250)]
    out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    ws.run("f_v44.py", 0, 1, out, 4, "none")
    assert [json.loads(l) for l in out.read_text().splitlines()] == kept       # 四種事件數都已完成，不再計算


def fake_row(scenario, events, seed, **override):
    good = [0.05, 0.01, 0.02]
    keys = ("m3_m2", "m3_s", "m4_m2", "m4_s", "w1_m2", "m4_w1", "m4_m3")
    return {"scenario": scenario, "target": events, "events": events, "seed": seed, "auc": {"M2": 0.6, "M4": 0.65}, "wsd": 0.3, "pick": [5, 5, 5, 5, 5],
            "diag": dict(sign_weak=0.6, sign_strong=0.9, corr_s1=0.2, corr_ideal=0.5, auc_now=0.8), **{k: good for k in keys}, **override}


def test_claim_needs_all_three_comparisons(ws):
    """R4：四次模擬中只有一次三項都正向顯著；缺任何一項、或方向相反，都不算。"""
    rows = [fake_row("weak", 150, 0), fake_row("weak", 150, 1, m4_w1=[0.05, 0.06, 0.02]), fake_row("weak", 150, 2, m4_s=[-0.05, 0.01, 0.02]),
            fake_row("weak", 150, 3, m4_m2=[0.01, 0.4, 0.02])]
    rows += [fake_row(s, 150, 0, m4_w1=[-0.05, 0.01, 0.02]) for s in ("none", "shortcut", "signal", "strong", "now")]
    raw = ws.exp / "results/raw"
    lines = [json.dumps(r) + "\n" for r in rows]
    (raw / "f_rows_a.jsonl").write_text("".join(lines) + '{"scenario": "weak", "target"')      # 中斷時沒寫完的最後一列
    (raw / "f_rows_b.jsonl").write_text(lines[0])                                              # 同一個種子跑了兩次
    ws.run("f_summary_v44.py")
    table = {(r["scenario"], r["events"]): r for r in json.loads((ws.exp / "results/f_v44.json").read_text())}
    weak = table["weak", 150]
    assert (weak["n"], weak["m4_all"], weak["m4_m2"], weak["m4_m40"]) == (4, 0.25, 0.75, 0.75)
    assert (table["now", 150]["m4_all"], table["now", 150]["m4_m40_lose"]) == (0, 1)
    assert weak["w1_chosen"] == 0.2


def test_sample_size_claim_needs_the_control(P, ws):
    """單元 01 的判定：勝過 M2，且勝過陰性對照。"""
    (ws.exp / "results/raw/p8_rows_v44.jsonl").touch()                         # summary_v44.py 一匯入就讀這個檔
    import summary_v44 as S
    yes, no, worse = [0.05, 0.01, 0.02, 0.02], [0.05, 0.2, 0.02, 0.02], [-0.05, 0.01, 0.02, 0.02]
    def row(seed, m2, swap):
        block = dict(m2=0.6, m3_m2=m2, m3_swap=swap, m3_fine=swap, swap_m2=no)
        return dict(scenario="none", target=100, events=100, seed=seed, single=block, rep_auc=block, rep_pred=block)
    (t, *_) = S.table([row(0, yes, yes), row(1, yes, no), row(2, no, yes), row(3, worse, yes)])
    assert (t["claim"], t["m3_m2_win"], t["m3_m2_lose"], t["m3_swap_win"]) == (0.25, 0.5, 0.25, 0.75)


def test_p8_bootstrap_auc_and_p(P):
    rng = np.random.default_rng(0)
    y, s = rng.random(120) < 0.3, rng.standard_normal(120).round(1)            # round：製造同分
    W = np.r_[np.ones((1, 120)), rng.multinomial(120, np.full(120, 1 / 120), 20)].astype(np.float32)
    fold = np.arange(120) % 3
    assert P.boot_auc(s, y, [np.arange(120)], W) == pytest.approx([weighted(s, y, w) for w in W], abs=1e-6)
    groups = [np.flatnonzero(fold == k) for k in range(3)]
    e = np.array([[w[g][y[g]].sum() for g in groups] for w in W]); a = np.array([[weighted(s[g], y[g], w[g]) for g in groups] for w in W])
    assert P.boot_auc(s, y, groups, W) == pytest.approx((a * e).sum(1) / e.sum(1), abs=1e-6)      # 各折以事件數加權
    assert P.pvals(0.1, np.r_[np.full(995, 0.1), np.full(4, -0.1)])[1] == pytest.approx(2 * 5 / 1000)
    assert P.pvals(0.1, np.linspace(0.05, 0.15, 999))[1] == pytest.approx(2 / 1000)


def test_p8_replicate_is_reproducible(P, monkeypatch):
    monkeypatch.setattr(P, "REPEATS", 1); monkeypatch.setattr(P, "BOOT", 50)
    a = P.replicate(("signal", 100, 0))
    assert a == P.replicate(("signal", 100, 0)) and a != P.replicate(("signal", 100, 1))
    assert a["single"] == a["rep_auc"]                                         # 只重複一次時，兩種平均方式相同
