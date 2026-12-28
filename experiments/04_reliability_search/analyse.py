"""python analyse.py S1 S2 ... -> results.json, results.md"""
import json, sys
import numpy as np
from scipy import stats
seeds = [int(x) for x in sys.argv[1:]]
Z = [np.load(f"eval/seed{s}.npz") for s in seeds]; J = [json.load(open(f"eval/seed{s}.json")) for s in seeds]
arms = [a for a in ("P9", "P9+B-fuzzy", "A", "B-fuzzy", "C-fuzzy", "D-fuzzy", "B-logistic", "C-logistic", "D-logistic", "B-oracle", "C-oracle", "D-oracle") if all(f"test|{a}|rank" in z.files for z in Z)]
METRICS = {"bad": "錯誤引用率", "mrr": "MRR", "hits1": "Hits@1", "hits10": "Hits@10"}
def metric(z, g, a, m):
    if m == "bad": return z[f"{g}|{a}|bad"].astype(float)
    r = z[f"{g}|{a}|rank"].astype(float); return 1 / r if m == "mrr" else (r <= int(m[4:])).astype(float)
V = {(g, a, m): 100 * np.stack([metric(z, g, a, m) for z in Z]) for g in ("test", "clean") for a in arms for m in METRICS}
n = V["test", "A", "mrr"].shape[1]; half = n // 2; B = 10000; rng = np.random.default_rng(0)
W = rng.multinomial(half, np.full(half, 1 / half), size=B).astype(np.float32) / half
SW = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=B) / len(seeds)
pv = lambda d: float(min(1, 2 * min((1 + (d <= 0).sum()) / (B + 1), (1 + (d >= 0).sum()) / (B + 1))))
def compare(g, a, b, m):
    d = (V[g, a, m] - V[g, b, m]).reshape(len(seeds), 2, half).mean(1); per = d.mean(1); q = W @ d.T.astype(np.float32)
    x, y = q.mean(1), (q * SW).sum(1)
    t = stats.ttest_1samp(per, 0).pvalue if len(seeds) > 1 and per.std() > 0 else None
    return {"graph": g, "a": a, "b": b, "metric": m, "diff": float(per.mean()), "ci": np.percentile(x, [2.5, 97.5]).tolist(), "p": pv(x),
            "ci_seeds_too": np.percentile(y, [2.5, 97.5]).tolist(), "p_seeds_too": pv(y), "seed_t_p": None if t is None else float(t),
            "per_seed": per.tolist(), "same_direction": int((np.sign(per) == np.sign(per.mean())).sum())}
means = [{"graph": g, "arm": a, **{m: float(V[g, a, m].mean()) for m in METRICS}, **{m + "_sd": float(V[g, a, m].mean(1).std(ddof=1)) for m in METRICS},
          "bad_per_seed": V[g, a, "bad"].mean(1).tolist(), "mrr_per_seed": V[g, a, "mrr"].mean(1).tolist(),
          "steps": float(np.mean([z[f"{g}|{a}|steps"].mean() for z in Z])), "has_evidence": float(100 * np.mean([(z[f"{g}|{a}|steps"] > 0).mean() for z in Z]))} for g in ("test", "clean") for a in arms]
pairs = [(f"{p}-{x}", q if q == "A" else f"{q}-{x}") for x in ("fuzzy", "logistic", "oracle") for p, q in (("C", "B"), ("C", "A"), ("D", "B"), ("D", "C"), ("D", "A"), ("B", "A"))] + [("A", "P9"), ("P9+B-fuzzy", "P9"), ("B-fuzzy", "P9+B-fuzzy")]
diffs = [compare(g, a, b, m) for g in ("test", "clean") for a, b in pairs if a in arms and b in arms for m in METRICS if not (g == "clean" and m == "bad")]
res = {"seeds": seeds, "n_queries": n, "bootstrap": B, "means": means, "differences": diffs, "chosen_lambda": {s: j["chosen"] for s, j in zip(seeds, J)},
       "auc_test_graph": [j["rows"][0]["auc"] for j in J], "best_epoch": {s: {r["arm"]: r["best_epoch"] for r in j["rows"] if r["graph"] == "test"} for s, j in zip(seeds, J)}}
json.dump(res, open("results.json", "w"), indent=1, ensure_ascii=False)
f = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
L = ["# 可靠度放進預訓練與強化學習：初步結果", "", f"ICEWS14，種子 {seeds}，測試問題 {n} 題（{half} 筆事實、兩個方向）。訓練歷史與測試歷史各自獨立植入 30% 錯誤。數值為 %，± 為種子間標準差。",
     "A＝原 RAPTOR；B＝只在搜尋時用可靠度；C＝放進預訓練標記與獎勵；D＝C＋搜尋。P9＝先前在乾淨歷史上訓練的模型。oracle＝用真實錯誤標籤當可靠度（天花板）。"]
from pathlib import Path
H = {(r, s): json.loads(Path(f"runs/{r}_seed{s}/done.json").read_text())["history"] for r in ("ones", "fuzzy", "logistic", "oracle") for s in seeds}
stage = {r: {f"{st} {e}": {k: [100 * next(h[k] for h in H[r, s] if (h["stage"], h["epoch"]) == (st, e)) for s in seeds] for k in ("bad_evidence", "mrr")} for st, e in (("SL", 20), ("SL", 40), ("RL", 20), ("RL", 60), ("RL", 100))} for r in ("ones", "fuzzy", "logistic", "oracle")}
res["validation_by_stage"] = stage; json.dump(res, open("results.json", "w"), indent=1, ensure_ascii=False)
L += ["", "**結論：放進訓練沒有比較好。** C 與 A 沒有差別，比 B 差；D 與 B 幾乎相同。連用真實錯誤標籤訓練（C-oracle）也只少約 0.6 個百分點。", "", "主要比較（事先訂定）：C-fuzzy − B-fuzzy 的錯誤引用率。其餘為次要，未做多重比較校正。",
 "", "## 驗證集，各訓練階段（搜尋不用可靠度，種子平均）", "", "| 階段 | " + " | ".join(f"{n} 錯誤引用率 / MRR" for n in ("A", "C-fuzzy", "C-logistic", "C-oracle")) + " |", "|---|---|---|---|---|"]
for e in stage["ones"]: L.append(f"| {e} | " + " | ".join(f"{np.mean(stage[r][e]['bad_evidence']):.1f} / {np.mean(stage[r][e]['mrr']):.1f}" for r in stage) + " |")
L += ["", "預訓練（SL）時差很多，強化學習（RL）後差距消失。"]
for g, title in (("test", "測試歷史含 30% 錯誤"), ("clean", "測試歷史乾淨")):
    L += ["", f"## {title}", "", "| 組別 | 錯誤引用率 | MRR | Hits@1 | Hits@10 | 有引用紀錄的比例 | 平均引用筆數 |", "|---|---|---|---|---|---|---|"]
    for r in means:
        if r["graph"] == g: L.append(f"| {r['arm']} | " + " | ".join(f"{r[m]:.2f} ± {r[m + '_sd']:.2f}" for m in METRICS) + f" | {r['has_evidence']:.1f} | {r['steps']:.2f} |")
for g, title in (("test", "含 30% 錯誤"), ("clean", "乾淨")):
    L += ["", f"## 配對差（百分點），測試歷史{title}", "", "| 比較 | 指標 | 差 | 95% CI（重抽問題） | 雙尾 p | 95% CI（問題與種子一起重抽） | 種子 t 檢定 p | 方向一致的種子 |", "|---|---|---|---|---|---|---|---|"]
    for d in diffs:
        if d["graph"] == g: L.append(f"| {d['a']} − {d['b']} | {METRICS[d['metric']]} | {d['diff']:+.2f} | {f(d['ci'])} | {d['p']:.4f} | {f(d['ci_seeds_too'])} | " + ("–" if d["seed_t_p"] is None else "<0.001" if d["seed_t_p"] < 0.001 else f"{d['seed_t_p']:.3f}") + f" | {d['same_direction']}/{len(seeds)} |")
L += ["", "選到的 λ：" + "；".join(f"種子 {s}：{c}" for s, c in res["chosen_lambda"].items())]
open("results.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
