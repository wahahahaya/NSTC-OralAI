"""summarize.py：以假的逐張影像分數執行整支程式，再與另外計算的答案比較。"""
import itertools
import json
import os

import numpy as np
import pandas as pd
import pytest

from stand_in import FINDINGS

RUNS = [("facts", 3), ("names", 3), ("shuffled", 5)]
PATIENTS = 30


def make_scores(seed, gap):
    """回傳 {(finding, condition, seed): 每張影像的分數}。前 10 位病人各有兩張影像。gap[f] 為正確描述的優勢。"""
    rng = np.random.default_rng(seed)
    images = [f"s{p:03d}OPT1" for p in range(PATIENTS)] + [f"s{p:03d}OPT2" for p in range(10)]
    scores = {}
    for k, f in enumerate(FINDINGS):
        own = [images[i] for i in np.sort(rng.choice(len(images), 25, replace=False))]
        level = rng.uniform(0.3, 0.6, len(own))
        for c, number in RUNS:
            for s in range(number):
                value = level + rng.normal(0, 0.05, len(own)) + (gap[k] if c == "facts" else 0)
                scores[f, c, s] = pd.DataFrame({"image_id": own, "patient_id": [i.split("OPT")[0] for i in own], "finding": f,
                                                "auroc": value, "hit": rng.random(len(own)) < 0.4})
    return images, scores


def write(ws, images, scores):
    (ws.splits / "nl_val.txt").write_text("\n".join(images) + "\n")
    for (f, c, s), table in scores.items():
        folder = ws.old / f"runs/aidpr_embeddinggemma_box_16384_no-{f}_{c}_seed0" if s == 0 else ws.exp / f"runs/no-{f}_{c}_seed{s}"
        folder.mkdir(parents=True, exist_ok=True)
        extra = table.assign(finding="other", auroc=9.9)                      # 其他徵象的列不可被算進來
        pd.concat([table, extra]).to_csv(folder / "val_images.csv", index=False)
        (folder / "metrics.json").write_text("{}")


def summarize(ws, images, scores):
    write(ws, images, scores)
    env = ws.run("summarize.py")
    return env, json.loads((ws.exp / "results.json").read_text())


GAP = [0.10, 0.08, -0.05, 0.06, 0.12, 0.09, 0.07]


def test_differences_and_intervals_match_an_independent_bootstrap(ws):
    images, scores = make_scores(0, GAP)
    env, out = summarize(ws, images, scores)
    patients = list(dict.fromkeys(i.split("OPT")[0] for i in images))
    drawn = np.random.default_rng(0).multinomial(PATIENTS, np.full(PATIENTS, 1 / PATIENTS), 10000)      # 與程式相同的抽樣
    for f in (FINDINGS[0], FINDINGS[2]):
        mean_of = lambda c, n: sum(scores[f, c, s].set_index("image_id").auroc for s in range(n)) / n
        d = mean_of("facts", 3) - mean_of("shuffled", 5)
        owner = [i.split("OPT")[0] for i in d.index]
        got = out["metrics"]["auroc"]["findings"][f]["facts-shuffled"]
        assert got["diff"] == pytest.approx(d.mean(), abs=1e-9)
        by_patient = {p: [v for v, o in zip(d, owner) if o == p] for p in patients}
        samples = []
        for row in drawn[:300]:                                               # 逐次把病人展開，病人的所有影像一起進出
            samples.append(np.mean([v for p, times in zip(patients, row) for v in by_patient[p] * times]))
        assert np.allclose(env["boot"](d.to_numpy(), pd.Series(owner))[:300], samples, atol=1e-12)
        full = env["boot"](d.to_numpy(), pd.Series(owner))
        assert got["ci"] == pytest.approx(np.quantile(full, [.025, .975]).tolist())
    assert out["n"][FINDINGS[0]]["images"] == 25


def test_constant_gain_has_a_known_answer(ws):
    """每張影像都剛好高 0.1：差值 0.1、區間寬度 0、p 為可能的最小值 2/(B+1)。"""
    images, scores = make_scores(1, GAP)
    for f in FINDINGS:
        base = scores[f, "shuffled", 0].auroc.to_numpy()
        for c, n in RUNS:
            for s in range(n):
                scores[f, c, s]["auroc"] = base + (0.1 if c == "facts" else 0)
    _, out = summarize(ws, images, scores)
    q = out["metrics"]["auroc"]["mean"]["facts-shuffled"]
    assert q["diff"] == pytest.approx(0.1)
    assert q["ci"] == pytest.approx([0.1, 0.1])
    assert q["p"] == pytest.approx(2 / 10001)
    assert q["ci_patients_and_runs"] == pytest.approx([0.1, 0.1])


def test_comparison_is_paired_by_patient_and_image(ws, tmp_path):
    """同一張影像在兩種條件同時加上任意數值、或打亂 CSV 的列順序，差值與區間都不變。"""
    images, scores = make_scores(2, GAP)
    _, before = summarize(ws, images, scores)
    rng = np.random.default_rng(3)
    for f in FINDINGS:
        shift = rng.normal(0, 5, 25)
        for c, n in RUNS:
            for s in range(n):
                t = scores[f, c, s]
                t["auroc"] = t["auroc"] + shift
                if c != "facts":
                    scores[f, c, s] = t.sample(frac=1, random_state=s)
    _, after = summarize(ws, images, scores)
    for f in FINDINGS:
        a, b = (x["metrics"]["auroc"]["findings"][f]["facts-shuffled"] for x in (before, after))
        assert a["diff"] == pytest.approx(b["diff"], abs=1e-9)
        assert a["ci"] == pytest.approx(b["ci"], abs=1e-9)


def test_identical_seeds_add_no_uncertainty_and_different_seeds_do(ws):
    """『連種子一起重抽』的區間：每個種子結果相同時等於只抽病人；種子差很多時較寬。"""
    images, scores = make_scores(4, GAP)
    same, wide = FINDINGS[0], FINDINGS[1]
    for c, n in RUNS:
        for s in range(n):
            scores[same, c, s]["auroc"] = scores[same, c, 0]["auroc"].to_numpy()
            scores[wide, c, s]["auroc"] += 0.3 * s
    _, out = summarize(ws, images, scores)
    row = out["metrics"]["auroc"]["findings"]
    assert row[same]["facts-shuffled"]["ci_patients_and_runs"] == pytest.approx(row[same]["facts-shuffled"]["ci"])
    width = lambda ci: ci[1] - ci[0]
    assert width(row[wide]["facts-shuffled"]["ci_patients_and_runs"]) > 3 * width(row[wide]["facts-shuffled"]["ci"])


def test_sign_flip_over_findings_matches_enumeration(ws):
    images, scores = make_scores(5, GAP)
    _, out = summarize(ws, images, scores)
    block = out["metrics"]["auroc"]
    x = [block["findings"][f]["facts-shuffled"]["diff"] for f in FINDINGS]
    count = 0
    for signs in itertools.product((1, -1), repeat=7):
        count += abs(sum(a * b for a, b in zip(x, signs))) >= abs(sum(x)) - 1e-9
    assert block["mean"]["facts-shuffled"]["p_findings_signflip"] == pytest.approx(count / 128)
    assert block["mean"]["facts-shuffled"]["findings_positive"] == sum(v > 0 for v in x) == 6


def test_sign_flip_smallest_p_when_all_seven_agree(ws):
    """七種都同方向時，只有全正與全負兩種組合一樣極端：2/128。"""
    images, scores = make_scores(6, [0.3] * 7)
    _, out = summarize(ws, images, scores)
    assert out["metrics"]["auroc"]["mean"]["facts-shuffled"]["p_findings_signflip"] == pytest.approx(2 / 128)


def test_rank_among_shuffles_and_every_finding_reported(ws):
    images, scores = make_scores(7, GAP)
    f = FINDINGS[3]
    for s in range(5):
        scores[f, "shuffled", s]["auroc"] = [0.9, 0.8, 0.2, 0.2, 0.2][s]
    for s in range(3):
        scores[f, "facts", s]["auroc"] = 0.5
    _, out = summarize(ws, images, scores)
    findings = out["metrics"]["auroc"]["findings"]
    assert list(findings) == FINDINGS                                          # R7：較差的徵象也要列出
    assert findings[f]["rank_of_facts_mean"] == 3
    assert not findings[f]["facts_mean_above_all_shuffles"]
    assert f not in out["metrics"]["auroc"]["mean"]["findings_facts_mean_above_all_shuffles"]


def test_public_table_drops_the_names_condition(ws):
    images, scores = make_scores(8, GAP)
    _, out = summarize(ws, images, scores)
    ws.run("public_table.py", ws.exp / "results.json", ws.exp / "results")
    text = (ws.exp / "results/p6_facts_vs_shuffled.json").read_text(encoding="utf-8")
    table = json.loads(text)
    assert '"names"' not in text and "facts-names" not in text
    for f in FINDINGS:
        assert table["auroc"][f]["facts"]["mean"] == out["metrics"]["auroc"]["findings"][f]["facts"]["mean"]
    md = (ws.exp / "results/p6_facts_vs_shuffled.md").read_text(encoding="utf-8")
    assert md.count("| mean |") == 2 and "names" not in md


def test_readme_warning_summary_needs_the_names_runs(ws):
    """README 寫明：公開的 batch.py 不含 names 條件，summarize.py 須先刪去 names 才能執行。"""
    images, scores = make_scores(9, GAP)
    write(ws, images, {k: v for k, v in scores.items() if k[1] != "names"})
    with pytest.raises((ValueError, KeyError)):
        ws.run("summarize.py")
    assert not os.path.exists(ws.exp / "results.json")
