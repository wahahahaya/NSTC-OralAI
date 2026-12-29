"""首條路徑引用錯誤邊時會怎樣？只讀單元 01 已存的逐題結果，不訓練也不搜尋。

    python citation_effect.py --eval eval --seeds 0 1 2 3 4 --log logs/citation_effect.txt
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np

from tools.run_with_log import setup_file_logging

logger = logging.getLogger("citation_effect")
ARMS = {"A": "不使用可靠度", "B-fuzzy": "模糊規則", "B-logistic": "邏輯迴歸"}
GROUPS = ("right_clean", "right_bad", "wrong_clean", "wrong_bad")
N_QUESTIONS = 14742                                                   # 單元 01 的題數
UNIT01_RATE = {"A": 12.51, "B-fuzzy": 9.44, "B-logistic": 8.67}      # 單元 01 的錯誤引用率（%）


def load(folder, seeds, arms=ARMS, graph="test"):
    """{組別: {"right", "bad", "cited": [種子, 題]}}，皆為布林值。cited：首條路徑至少用到一條邊。"""
    files = [np.load(Path(folder) / f"seed{s}.npz") for s in seeds]
    data = {}
    for arm in arms:
        rank = np.stack([f[f"{graph}|{arm}|rank"] for f in files])
        bad = np.stack([f[f"{graph}|{arm}|bad"] for f in files]).astype(bool)
        if rank.shape[1] % 2:
            raise ValueError("題數必須是偶數：每個事實有兩個方向")
        steps = np.stack([f[f"{graph}|{arm}|steps"] for f in files])
        data[arm] = {"right": rank == 1, "bad": bad, "cited": steps > 0}
    return data


def four_groups(right, bad):
    """答案對錯 × 有無引用錯誤邊。回傳四個布林陣列，每題恰好屬於一類。"""
    return dict(zip(GROUPS, (right & ~bad, right & bad, ~right & ~bad, ~right & bad)))


def by_fact(values):
    """[種子, 題] -> [事實]：先平均種子，再平均同一事實的兩個方向。"""
    mean = np.asarray(values, dtype=float).mean(0)
    return mean.reshape(2, -1).mean(0)


def ratio(top, bottom):
    """分母為 0 時回傳 NaN，不回傳 0。"""
    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    return np.divide(top, bottom, out=np.full(np.broadcast(top, bottom).shape, np.nan), where=bottom > 0)


def draws(n_facts, times, seed=0):
    """[times, n_facts] 重抽權重，每列合計為 1。"""
    return np.random.default_rng(seed).multinomial(n_facts, np.full(n_facts, 1 / n_facts), size=times).astype(np.float32) / n_facts


def interval(samples):
    return [float(q) for q in np.nanpercentile(samples, [2.5, 97.5])]


def p_value(samples):
    n = len(samples)
    return float(min(1.0, 2 * min((1 + (samples <= 0).sum()) / (n + 1), (1 + (samples >= 0).sum()) / (n + 1))))


def share_of(part, whole, weights):
    """part 占 whole 的比例；whole 沒有任何題目時回報無法計算。"""
    top, bottom = by_fact(part), by_fact(whole)
    if bottom.sum() == 0:
        return {"value": None, "ci": None}
    return {"value": float(top.sum() / bottom.sum()), "ci": interval(ratio(weights @ top, weights @ bottom))}


def share(values, weights):
    unit = by_fact(values)
    return {"value": float(unit.mean()), "ci": interval(weights @ unit)}


def hits_given_citation(right, bad, weights):
    """有引用與沒有引用錯誤邊時的正確率，以及兩者的差。"""
    out, resampled = {}, {}
    for name, where in (("bad", bad), ("clean", ~bad)):
        top, bottom = by_fact(right & where), by_fact(where)
        resampled[name] = ratio(weights @ top, weights @ bottom)
        value = float(ratio(top.sum(), bottom.sum()))
        out[name] = {"value": None if np.isnan(value) else value,
                     "ci": None if np.isnan(value) else interval(resampled[name])}
    if out["bad"]["value"] is not None and out["clean"]["value"] is not None:
        d = resampled["bad"] - resampled["clean"]
        out["difference"] = {"value": out["bad"]["value"] - out["clean"]["value"], "ci": interval(d), "p": p_value(d)}
    return out


def paired_change(before, after, weights):
    """同一批題目：加入可靠度後移除、新增的錯誤引用，以及答案對而證據錯的變化。"""
    removed, added = before["bad"] & ~after["bad"], ~before["bad"] & after["bad"]
    out = {"removed": share(removed, weights), "added": share(added, weights)}
    for name, a, b in (("bad", after["bad"], before["bad"]),
                       ("right", after["right"], before["right"]),
                       ("right_bad", after["right"] & after["bad"], before["right"] & before["bad"]),
                       ("wrong_bad", ~after["right"] & after["bad"], ~before["right"] & before["bad"])):
        unit = by_fact(a) - by_fact(b)
        samples = weights @ unit
        out[f"change_{name}"] = {"value": float(unit.mean()), "ci": interval(samples), "p": p_value(samples)}
    return out


def analyse(data, times=10000, seed=0):
    n_facts = next(iter(data.values()))["bad"].shape[1] // 2
    weights = draws(n_facts, times, seed)
    result = {"n_questions": 2 * n_facts, "bootstrap": times, "arms": {}, "against_A": {}}
    for arm, d in data.items():
        groups = four_groups(d["right"], d["bad"])
        result["arms"][arm] = {"wrong_citation_rate": share(d["bad"], weights),
                               "groups": {k: share(v, weights) for k, v in groups.items()},
                               "hits1": hits_given_citation(d["right"], d["bad"], weights),
                               "right_answers_with_bad_evidence": share_of(groups["right_bad"], d["right"], weights),
                               "no_path": share(~d["cited"], weights),
                               "wrong_citation_rate_with_path": share_of(d["bad"], d["cited"], weights)}
        if arm != "A":
            result["against_A"][arm] = paired_change(data["A"], d, weights)
    return result


def check_against_unit01(result):
    if result["n_questions"] != N_QUESTIONS:
        raise ValueError(f"題數為 {result['n_questions']}，與單元 01 的 {N_QUESTIONS} 不同")
    for arm, expected in UNIT01_RATE.items():
        got = round(100 * result["arms"][arm]["wrong_citation_rate"]["value"], 2)
        if got != expected:
            raise ValueError(f"{arm} 的錯誤引用率為 {got}%，與單元 01 的 {expected}% 不同")


def report(result):
    pct = lambda r, sign="": "無法計算" if r["value"] is None else f"{100 * r['value']:{sign}.1f} [{100 * r['ci'][0]:{sign}.1f}, {100 * r['ci'][1]:{sign}.1f}]"
    lines = ["# 首條路徑引用錯誤邊的影響", "",
             f"ICEWS14，{result['n_questions']:,} 題，五個種子平均。單位為 %，括號為 95% 信賴區間。", "",
             "| | " + " | ".join(ARMS[a] for a in result["arms"]) + " |", "|:--|" + ":-:|" * len(result["arms"])]
    rows = [("錯誤引用率（占全部題目）", lambda r: r["wrong_citation_rate"]),
            ("錯誤引用率（只計有查得路徑者）", lambda r: r["wrong_citation_rate_with_path"]), ("沒有查得路徑", lambda r: r["no_path"]),
            ("答案對、未引用錯誤邊", lambda r: r["groups"]["right_clean"]), ("**答案對、引用錯誤邊**", lambda r: r["groups"]["right_bad"]),
            ("答案錯、未引用錯誤邊", lambda r: r["groups"]["wrong_clean"]), ("答案錯、引用錯誤邊", lambda r: r["groups"]["wrong_bad"]),
            ("正確率：引用錯誤邊時", lambda r: r["hits1"]["bad"]), ("正確率：未引用錯誤邊時", lambda r: r["hits1"]["clean"]),
            ("答對的題目中，引用錯誤邊的比例", lambda r: r["right_answers_with_bad_evidence"])]
    lines += [f"| {name} | " + " | ".join(pct(get(r)) for r in result["arms"].values()) + " |" for name, get in rows]
    lines += ["", "## 與不使用可靠度相比（占全部題目，百分點）", "", "| | " + " | ".join(ARMS[a] for a in result["against_A"]) + " |", "|:--|" + ":-:|" * len(result["against_A"])]
    for key, name in (("removed", "移除的錯誤引用"), ("added", "新增的錯誤引用"), ("change_bad", "錯誤引用率的變化"),
                      ("change_right", "正確率的變化"), ("change_right_bad", "答案對、引用錯誤邊的變化"), ("change_wrong_bad", "答案錯、引用錯誤邊的變化")):
        cells = [pct(r[key], "+" if key.startswith("change") else "") + (f"，p = {r[key]['p']:.4f}" if "p" in r[key] else "") for r in result["against_A"].values()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "**限制：** 「引用錯誤邊時正確率較低」是描述性比較，難題可能同時較易答錯、也較易引用錯誤邊，不能當成因果。",
              "錯誤是人為隨機產生的，資料是國際事件，不是病歷。未引用錯誤邊，也不代表路徑在醫學上合理；其中也包含沒有查得路徑的題目。",
              "信賴區間只反映題目抽樣，先平均五個種子，不含種子之間的變異。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", default="eval"); parser.add_argument("--out", default=".")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4]); parser.add_argument("--log")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.log:
        setup_file_logging(args.log)
    data = load(args.eval, args.seeds)
    logger.info("seeds %s, questions %d", args.seeds, data["A"]["bad"].shape[1])
    result = analyse(data)
    check_against_unit01(result)
    out = Path(args.out)
    (out / "results_citation_effect.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "results_citation_effect.md").write_text(report(result), encoding="utf-8")
    logger.info("%s", report(result))


if __name__ == "__main__":
    main()
