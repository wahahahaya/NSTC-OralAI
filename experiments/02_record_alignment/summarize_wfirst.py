"""Numbers of the order F(z * w) next to the original order F(z) * w. Same formulas, bootstrap draws and seeds as summarize() of the original."""
import json, sys, logging
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_wfirst as R
from run_wfirst import AL, BASE, HERE

config = torch.load(BASE / "experiments/fold_0.pt", map_location="cpu", weights_only=False)["config"]
table, names, sentences, named, labels, *_ = R.read_inputs(config, torch.device("cpu"))
new = [torch.load(HERE / f"folds/fold_{k}.pt", map_location="cpu", weights_only=False) for k in range(5)]
old = [torch.load(BASE / f"experiments/fold_{k}.pt", map_location="cpu", weights_only=False) for k in range(5)]
assert all((a["test"] == b["test"]).all() for a, b in zip(new, old))
base = lambda r: r.rstrip("0123456789")                                                       # noqa: E731
OLD = {"Fw": "Fw", "shuffled": "Fw_shuffled", "no_textbook": "Fw_no_textbook", "F": "F_original"}
folds = []
for a, b in zip(new, old):
    runs = {r: v for r, v in a["runs"].items() if r != "F0_retrained"}
    runs.update({OLD[base(r)] + "@" + r[len(base(r)):]: v for r, v in b["runs"].items() if base(r) in OLD})
    folds.append({"test": a["test"], "runs": runs})
runs = list(folds[0]["runs"])
group_of = lambda r: r.split("@")[0] if "@" in r else base(r)                                # noqa: E731
GROUPS = ["z", "F", "wF", "wF_shuffled", "no_textbook", "F_shuffled", "F_original", "Fw", "Fw_shuffled", "Fw_no_textbook"]
member = {g: [k for k, r in enumerate(runs) if group_of(r) == g] for g in GROUPS}
assert sum(map(len, member.values())) == len(runs), runs
print({g: len(m) for g, m in member.items()})
PAIRS = [("wF", "z"), ("wF", "F"), ("wF", "wF_shuffled"), ("wF", "no_textbook"), ("wF", "Fw"), ("F", "z"), ("F", "F_shuffled"),
         ("Fw", "z"), ("Fw", "F_original"), ("Fw", "Fw_shuffled")]
FOUR = [names.index(x) for x in ("caries", "periapical_radiolucency", "residual_root", "bone_loss")]
taught, n = len(config["taught"]), config["bootstrap"]
columns = [*names, "taught_mean", "four_mean"]

rng = np.random.default_rng(0)
auc, drawn = np.zeros((len(runs), len(names))), np.zeros((n, len(runs), len(names)))
for f in folds:
    y = labels[f["test"]]
    counts = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), n).astype(float)
    for r, run in enumerate(runs):
        s = f["runs"][run]["score"]
        auc[r] += AL.label_auroc(s, y) / len(folds)
        for l in range(y.shape[1]):
            a, b = counts[:, y[:, l]], counts[:, ~y[:, l]]
            with np.errstate(invalid="ignore"):
                drawn[:, r, l] += ((a @ AL.wins(s[:, l], y[:, l])) * b).sum(1) / (a.sum(1) * b.sum(1)) / len(folds)
counts = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), n).astype(float)


def over_images(key):
    x = np.stack([np.concatenate([f["runs"][r][key] for f in folds]) for r in runs])
    used = ~np.isnan(x[runs.index("z")])
    x = np.where(used, np.nan_to_num(x), 0)
    with np.errstate(invalid="ignore"):
        return used, x.sum(1) / used.sum(0), np.stack([counts @ x[r] for r in range(len(runs))], 1) / (counts @ used)[:, None]


used, tooth_mean, tooth_drawn = over_images("tooth")
_, lift_mean, lift_drawn = over_images("lift")


def table_of(point, draws):
    point = np.concatenate([point, point[:, :taught].mean(1, keepdims=True), point[:, FOUR].mean(1, keepdims=True)], 1)
    draws = np.concatenate([draws, draws[:, :, :taught].mean(2, keepdims=True), draws[:, :, FOUR].mean(2, keepdims=True)], 2)
    ci = lambda x: np.nanpercentile(x, [2.5, 97.5]).round(3).tolist()                          # noqa: E731
    mean = {g: point[m].mean(0) for g, m in member.items()}
    spread = {g: draws[:, m].mean(1) for g, m in member.items()}
    p = lambda a, b: {c: round((1 + int((point[member[b], k] >= mean[a][k]).sum())) / (1 + len(member[b])), 4) for k, c in enumerate(columns)}      # noqa: E731
    return {"values": {g: {c: {"mean": round(float(mean[g][k]), 4), "ci": ci(spread[g][:, k])} for k, c in enumerate(columns)} for g in GROUPS},
            "per_run": {g: {c: point[member[g], k].round(4).tolist() for k, c in enumerate(columns)} for g in GROUPS},
            "differences": {f"{a} - {b}": {c: {"mean": round(float(mean[a][k] - mean[b][k]), 4), "ci": ci(spread[a][:, k] - spread[b][:, k])}
                                           for k, c in enumerate(columns)} for a, b in PAIRS},
            "p_against_shuffled": {"wF": p("wF", "wF_shuffled"), "F": p("F", "F_shuffled"), "Fw": p("Fw", "Fw_shuffled")}}


results = {"note": "wF = F(z * w): patch for finding l is A (w_l * z). Fw = original order. four_mean = caries, periapical_radiolucency, residual_root, bone_loss. "
                   "Smallest possible p with 20 shuffles: 1/21 = 0.0476.",
           "DPRs": {c: int(v) for c, v in zip(names, labels.sum(0))}, "DPRs_with_named_tooth": {c: int(v) for c, v in zip(names, used.sum(0))},
           "alignment": table_of(auc, drawn), "teeth": table_of(tooth_mean, tooth_drawn), "lift": table_of(lift_mean, lift_drawn),
           "chosen": [c for f in new for c in f["chosen"]], "facts": [{"fold": k, **f["facts"]} for k, f in enumerate(new)],
           "w_seed0": [{"fold": k, "abs_log_w_mean": float(f["models"]["wF0"][1].log().abs().mean()), "w_min": float(f["models"]["wF0"][1].min()),
                        "w_max": float(f["models"]["wF0"][1].max())} for k, f in enumerate(new)]}
# agreement with the original results.json for the runs taken from the stored folds
stored = json.loads((BASE / "experiments/results.json").read_text())
gap = {}
for part in ("alignment", "teeth", "lift"):
    for mine, theirs in (("z", "z"), ("F", "F"), ("F_original", "F"), ("Fw", "Fw"), ("Fw_shuffled", "shuffled"), ("Fw_no_textbook", "no_textbook")):
        gap[f"{part}: {mine} here - {theirs} in the original"] = {
            "max_abs_mean": round(max(abs(results[part]["values"][mine][c]["mean"] - stored[part]["values"][theirs][c]["mean"]) for c in names), 4),
            "max_abs_ci": round(max(abs(x - y) for c in names for x, y in zip(results[part]["values"][mine][c]["ci"], stored[part]["values"][theirs][c]["ci"])), 4)}
results["agreement_with_original"] = gap
(HERE / "results.json").write_text(json.dumps(results, indent=1))

md = lambda rows: "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0]), *("| " + " | ".join(map(str, r.values())) + " |" for r in rows)])      # noqa: E731
f3 = lambda v: f"{v['mean']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"                         # noqa: E731
d3 = lambda v: f"{v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" + ("" if v["ci"][0] <= 0 <= v["ci"][1] else " *")     # noqa: E731
text = ["# P7：先乘 w 再投影，F(z⊙w)，與原順序 F(z)⊙w 並列", "",
        "wF = F(z⊙w)：對 finding l，patch 向量 = A(w_l⊙z)。wF_shuffled：同年齡層內打亂病歷，A 與 w 都重新訓練，順序相同（20 次）。"
        "no_textbook：第一年模型為隨機權重，順序相同。Fw、Fw_shuffled、Fw_no_textbook：原實驗存檔。",
        "方括號為 95% CI（bootstrap 2000 次，重抽病人）；* = CI 不含 0。taught_mean = 教過的 6 種平均；four_mean = caries、periapical_radiolucency、residual_root、bone_loss 平均。"
        "p 為對打亂病歷的單側排列 p，20 次打亂時最小為 1/21 = 0.048。", ""]
for part, title in (("alignment", "實驗一：AUROC（隨機 0.5）"), ("lift", "實驗二：最熱 5% 落在病歷所寫牙位的倍數（隨機 1）"), ("teeth", "實驗二：牙位排名 tooth rank（隨機 0.5）")):
    r = results[part]
    number = results["DPRs" if part == "alignment" else "DPRs_with_named_tooth"]
    text += [f"## {title}", "", md([{"finding": c, "n": number.get(c, ""), **{g: f3(r["values"][g][c]) for g in ("z", "F", "wF", "wF_shuffled", "no_textbook")}} for c in columns]), "",
             md([{"finding": c, **{d: d3(r["differences"][d][c]) for d in ("wF - z", "wF - F", "wF - wF_shuffled", "wF - no_textbook")}, "p(wF 對打亂)": f"{r['p_against_shuffled']['wF'][c]:.3f}"} for c in columns]), "",
             "原順序 F(z)⊙w（存檔）：", "",
             md([{"finding": c, **{g: f3(r["values"][g][c]) for g in ("Fw", "Fw_shuffled", "Fw_no_textbook")}, "Fw - F": d3(r["differences"]["Fw - F_original"][c]), "wF - Fw": d3(r["differences"]["wF - Fw"][c])} for c in columns]), ""]
text += ["## 各折選到的設定", "", md([{k: (f"{c[k]:.4g}" if isinstance(c.get(k), float) else c.get(k, "")) for k in ("fold", "run", "tau", "lambda", "epoch", "inner")} for c in results["chosen"]]), "",
         "## 核對", "", md([{"fold": f["fold"], **{k: f"{v:.2g}" for k, v in f.items() if k != "fold"}} for f in results["facts"]]), "",
         md([{"項目": k, "平均最大差": v["max_abs_mean"], "CI 最大差": v["max_abs_ci"]} for k, v in gap.items()]), ""]
(HERE / "results.md").write_text("\n".join(text))
print("\n".join(text))
