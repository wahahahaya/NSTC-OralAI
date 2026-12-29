"""f_v44.generate：病人分組、模擬事件、交叉驗證的切分與陰性對照。"""
import numpy as np
import pytest

JOBS = [("weak", 150, 1), ("none", 100, 2), ("shortcut", 200, 3)]


@pytest.fixture(scope="module")
def made(F):
    return F.generate(JOBS)


def test_same_seed_gives_the_same_study_and_another_seed_does_not(F, made):
    again = F.generate(JOBS)
    for a, b in zip(made, again):
        assert all((a[k] == b[k]).all() for k in ("i", "y", "src", "tr", "inner", "W", "a1"))
    alone = F.generate(JOBS[1:2])[0]                                           # 和哪些模擬放在同一批，不影響結果
    assert (alone["y"] == made[1]["y"]).all() and np.allclose(alone["a1"], made[1]["a1"])
    assert (F.generate([("weak", 150, 4)])[0]["i"] != made[0]["i"]).any()


def test_three_patient_groups_do_not_overlap(F, monkeypatch):
    """R1、R2：學投影、定義強弱訊號、研究對象三組互不重疊；研究對象不參與投影。"""
    seen, project = [], F.project
    monkeypatch.setattr(F, "project", lambda groups, f: seen.append(groups[0]) or project(groups, f))
    cohort = F.generate([("weak", 150, 1)])[0]["i"]
    first, second = seen
    assert (len(first), len(second), len(cohort)) == (1193, 1193, 1000)
    assert len(set(first) | set(second) | set(cohort)) == F.N == 3386


def test_number_of_events_is_on_target_on_average(F):
    for scenario, target in (("weak", 200), ("none", 100)):
        events = [d["y"].sum() for d in F.generate([(scenario, target, s) for s in range(30)])]
        assert abs(np.mean(events) - target) < 4 * np.sqrt(target) / np.sqrt(30)      # 四個標準誤


def test_events_follow_the_planted_signal_only_when_there_is_one(F):
    """以 corr_ideal 定義的弱特徵分數，在 weak 情境與事件有關，在 none 情境無關。"""
    def gap(scenario):
        out = []
        for d in F.generate([(scenario, 200, s) for s in range(20)]):
            v = F.ZS @ d["a1"]; v = F.standard(v - F.Q @ (F.Q.T @ v))[d["i"]]
            low = np.abs(d["a1"]) < np.median(np.abs(d["a1"]))
            u = F.ZS @ (d["a1"] * low); u = F.standard(u - F.Q @ (F.Q.T @ u))[d["i"]]
            out.append(u[d["y"]].mean() - u[~d["y"]].mean())
        return np.mean(out), np.std(out, ddof=1) / np.sqrt(20)
    signal, none = gap("weak"), gap("none")
    assert signal[0] > 5 * signal[1]
    assert abs(none[0]) < 4 * none[1]


def test_brightness_drives_events_only_in_the_shortcut_scenario(F):
    """扣除現況後的亮度：shortcut 情境與事件有關，none 情境無關。"""
    v = F.standard(F.BRIGHT - F.Q[:, :-1] @ (F.Q[:, :-1].T @ F.BRIGHT))
    def gap(scenario):
        out = [v[d["i"]][d["y"]].mean() - v[d["i"]][~d["y"]].mean() for d in F.generate([(scenario, 200, s) for s in range(20)])]
        return np.mean(out), np.std(out, ddof=1) / np.sqrt(20)
    shortcut, none = gap("shortcut"), gap("none")
    assert shortcut[0] > 0.4 and abs(none[0]) < 4 * none[1] and abs(none[0]) < 0.1


def test_folds_are_a_stratified_partition_and_inner_folds_stay_inside_training(F, made):
    for d in made:
        test = ~d["tr"].reshape(5, 5, 1000)
        assert (test.sum(1) == 1).all()                                        # 每次重複，每人剛好當一次測試病人
        events = (test & d["y"]).sum(-1)
        assert (events.max(1) - events.min(1) <= 1).all()                      # 各折事件數最多差 1
        assert ((d["inner"] == -1) == ~d["tr"]).all()
        assert set(np.unique(d["inner"])) == {-1, 0, 1, 2}


def test_control_swaps_patients_of_similar_brightness(F, made):
    for d in made:
        assert sorted(d["src"]) == list(range(1000))                           # 每人的特徵剛好被用一次
        rank = np.argsort(np.argsort(F.BRIGHT[d["i"]]))
        assert (rank // 10 == rank[d["src"]] // 10).all()                      # 只在亮度排名相鄰的 10 人內交換
        assert (d["src"] != np.arange(1000)).mean() > 0.8


def test_bootstrap_draws_whole_cohort(made):
    assert all((d["W"].sum(1) == 1000).all() and d["W"].shape == (1000, 1000) for d in made)


@pytest.mark.parametrize("scenario", ["weak", "strong"])
def test_step_by_step_example_gives_the_same_events(ws, F, scenario):
    """tools/example_five_patients.py 以另外寫的步驟重算事件，程式內的 assert 不成立就會停止。"""
    env = ws.run("tools/example_five_patients.py", scenario, 150)
    assert (env["sick"] == F.generate([(scenario, 150, 0)])[0]["y"]).all()
