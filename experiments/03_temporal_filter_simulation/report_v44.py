"""Writes RESULTS_v44.md from the json/jsonl files in this folder. Usage: python report_v44.py"""
import json, os
import numpy as np
from math import sqrt
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); J = lambda f: json.load(open(os.path.join(H, f)))
p8, bcd, e = J("p8_v44.json"), J("bcd_v44.json"), J("e_v44.json"); br = [json.loads(l) for l in open(os.path.join(H, "raw", "p8_bright_rows_v44.jsonl"))]
T = {(r["scheme"], r["scenario"], r["events"]): r for r in p8["bootstrap_p"]}; EV = (50, 100, 150, 200, 250, 300); SC = dict(single="單次五折", rep_auc="重複5次・平均各折AUC", rep_pred="重複5次・平均預測")
pc = lambda v: f"{100*v:.1f}%"; o = []; w = o.append
w("# 樣本數模擬 v4.4（A–E）\n\n影像特徵是 3,386 位荷蘭病人的真實凍結特徵；**事件全部是模擬的**。以下數字是規劃用，不是研究結果。\n")
w("## A. P8 預演\n\n每次抽 1,000 人、五折、每格 300 次模擬、每次 1,000 次病人重抽、雙尾 p。固定已完成的預測做重抽，不重新訓練。「宣稱」＝ M3 顯著高於 M2（p<0.05），且顯著高於陰性對照（p<0.05）。模擬誤差：80% 時約 ±4.5 個百分點，5% 時約 ±2.5 個百分點。\n")
for s, t in (("signal", "強訊號 0.8"), ("signal_weak", "弱訊號 0.5"), ("shortcut", "捷徑（事件只由亮度決定）"), ("none", "無訊號")):
    w(f"### {t}\n\n| 事件數 | 切法 | M3>M2 顯著 | 宣稱（20 組亮度） | 宣稱（100 組亮度） | 平均 AUC 增量 | M3 顯著低於 M2 |\n|---|---|---|---|---|---|---|")
    for ev in EV:
        for c in SC: r = T[c, s, ev]; w(f"| {ev} | {SC[c]} | {pc(r['m3_m2_win'])} | {pc(r['claim'])} | {pc(r['claim_fine'])} | {r['gain']:+.3f} | {pc(r['m3_m2_lose'])} |")
    w("")
S = {}
w("### 型一錯誤（六種事件數合併，每列 1,800 次）\n\n| 切法 | 無訊號：M3 對 M2 正向顯著 | 無訊號：M3 對陰性對照，雙尾合計（應為 5%） | 捷徑：錯誤宣稱，20 組 | 捷徑：錯誤宣稱，100 組 |\n|---|---|---|---|---|")
for c in SC:
    a = lambda s, k: float(np.mean([T[c, s, ev][k] for ev in EV]))
    S[c] = dict(null_m3_m2_positive=a("none", "m3_m2_win"), null_m3_swap_two_sided=a("none", "m3_swap_win") + a("none", "m3_swap_lose"), null_claim=a("none", "claim"), shortcut_claim=a("shortcut", "claim"), shortcut_claim_fine=a("shortcut", "claim_fine"))
    w(f"| {SC[c]} | {pc(S[c]['null_m3_m2_positive'])} | {pc(S[c]['null_m3_swap_two_sided'])} | {pc(S[c]['shortcut_claim'])} | {pc(S[c]['shortcut_claim_fine'])} |")
w("\n### 補充：亮度直接放進 M2 與 M3\n\n另一組種子，每格 300 次；比例為 M3＋亮度顯著高於 M2＋亮度。\n\n| 情境 | 事件數 | 單次五折 | 平均各折AUC | 平均預測 | 平均增量（平均預測） |\n|---|---|---|---|---|---|")
B = []
for s in ("shortcut", "signal", "signal_weak"):
    for ev in (100, 200):
        q = [r for r in br if r["scenario"] == s and r["target"] == ev]; f = {c: float(np.mean([r[c][0] > 0 and r[c][1] < 0.05 for r in q])) for c in SC}; g = float(np.mean([r["rep_pred"][0] for r in q]))
        B.append(dict(scenario=s, events=ev, n=len(q), gain=g, **f)); w(f"| {s} | {ev} | {pc(f['single'])} | {pc(f['rep_auc'])} | {pc(f['rep_pred'])} | {g:+.3f} |")
w("\n## B. 1,000 人可偵測的 AUC 增量（80% 檢定力，雙尾 5%，配對 DeLong）\n\n假設：雙常態分數、M2 AUC 0.70。這是單一固定模型的算法，不含訓練變異與陰性對照這道條件。\n\n| 事件率 | 事件數 | 相關 0.6 | 相關 0.8 |\n|---|---|---|---|")
b = {(r["events"], r["rho"]): r for r in bcd["B"]}
for ev in EV: w(f"| {ev/10:.0f}% | {ev} | {b[ev,.6]['gain80']:.3f} | {b[ev,.8]['gain80']:.3f} |")
w("\n## C. 讀片者研究（條件 B 對 C，基準正確率 65%）\n\n假設沿用 validate_reader_study.py：logit 標準差為讀片者 0.4、案例 1.0、讀片者×條件 0.25、案例×條件 0.6。\n\n| 讀片者×案例 | (i) 皆隨機：可偵測 | (ii) 讀片者固定：可偵測 | 95% CI 半寬 (i)／(ii) | 差 10 點時檢定力 (i)／(ii) | 真差 0 時顯著 (i)／(ii) | 用 (ii) 推論到所有牙醫師時的錯誤率 |\n|---|---|---|---|---|---|---|")
for r in bcd["C"]:
    z, t = r["rows"][0], next(x for x in r["rows"] if x["gain"] == 0.1)
    w(f"| {r['readers']}×{r['cases']} | {100*r['detect80_random']:.1f} 點 | {100*r['detect80_fixed']:.1f} 點 | ±{100*t['half_random']:.1f}／±{100*t['half_fixed']:.1f} | {pc(t['random_pop'])}／{pc(t['fixed_these'])} | {pc(z['random_pop'])}／{pc(z['fixed_these'])} | {pc(z['fixed_pop'])} |")
w("\n## D. 可靠度抽查，整體正確率的 95% CI 半寬（Wilson）\n\n設計效應 1 表示各筆獨立；同一病人抽多筆時會大於 1，1.5 與 2 是假設。\n\n| 筆數 | 正確率 | 設計效應 1 | 1.5 | 2 |\n|---|---|---|---|---|")
d = {(r["n"], r["accuracy"], r["design_effect"]): r["wilson_half"] for r in bcd["D"]}
for n in (200, 400):
    for a in (.8, .9): w(f"| {n} | {a:.0%} | " + " | ".join(f"±{100*d[n,a,x]:.1f}" for x in (1., 1.5, 2.)) + " |")
w("\n## E. 配對比例（McNemar，雙尾 5%，80% 檢定力）\n\n### H3.1 第一條路徑有效的比例\n\n每位病人最多一個查詢。固定不一致比例後，檢定力與基準有效比例（60% 或 70%）無關，所以兩者同一個答案。\n\n| 查詢數 | 不一致 20%：mid-p（精確） | 不一致 30%：mid-p（精確） | 路徑數 | 兩位醫師都讀時的總評讀次數 |\n|---|---|---|---|---|")
h = {(r["queries"], r["discordant"]): r for r in e["H31"]}
for n in (100, 150, 200, 300): x, y = h[n, .2], h[n, .3]; w(f"| {n} | {100*x['detect_midp']:.1f}（{100*x['detect_exact']:.1f}）點 | {100*y['detect_midp']:.1f}（{100*y['detect_exact']:.1f}）點 | {2*n} | {4*n} |")
w("\n路徑數是上限；兩方法回傳同一條路徑時只需讀一次。\n\n### E1 命中率差（正確對打亂 fact，mid-p）\n\n合併八種時假設各影像獨立；最右欄是同一張影像重複計入時的情況（設計效應 2，假設）。\n\n| 每種張數 | 不一致比例 | 單一 finding | 單一 finding，校正 8 次 | 八種合併 | 八種合併，設計效應 2 |\n|---|---|---|---|---|---|")
z = lambda v: "達不到" if v is None else f"{100*v:.1f} 點"
for r in e["E1"]: w(f"| {r['images_per_finding']} | {r['discordant']:.0%} | {z(r['one_finding'])} | {z(r['one_finding_bonferroni8'])} | {z(r['pooled_eight'])} | {z(r['pooled_eight_deff2'])} |")
w("\n## 檔案\n\n`p8_v44.py`、`summary_v44.py`、`p8_bright_v44.py`（A）；`bcd_v44.py`（B–D）；`e_v44.py`（E）；`report_v44.py`（本表）。種子寫在各程式內。原定每格 400 次，為了早點完成在滿 300 次時停止（停止點與結果無關），只用前 300 個種子。")
open(os.path.join(H, "RESULTS_v44.md"), "w").write("\n".join(o) + "\n"); json.dump(dict(pooled_type1=S, brightness_covariate=B), open(os.path.join(H, "p8_extra_v44.json"), "w"), indent=1)
print("\n".join(o))
