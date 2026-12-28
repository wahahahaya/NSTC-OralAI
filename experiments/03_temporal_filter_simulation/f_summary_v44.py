"""Summary of part F -> f_v44.json and RESULTS_F_v44.md"""
import json, os, glob
import numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); rows = list({(r["scenario"], r["target"], r["seed"]): r for f in sorted(glob.glob(os.path.join(H, "raw", "f_rows_[abc].jsonl"))) for r in map(json.loads, (l for l in open(f) if l.endswith("}\n")))}.values())   # one row per seed; a few seeds were run twice when the two GPUs shared the work
SC = [("none", "無訊號"), ("shortcut", "捷徑：只由亮度決定"), ("signal", "一般訊號 0.8（方向不受限）"), ("weak", "當下弱、方向一致的特徵"), ("strong", "當下的強特徵"), ("now", "當下分數本身（w＝1 即正解）")]
out, o = [], []; w = o.append; win = lambda r, k: r[k][1] < .05 and r[k][0] > 0; lose = lambda r, k: r[k][1] < .05 and r[k][0] < 0; pc = lambda v: f"{100*v:.1f}%"
for s, _ in SC:
    for ev in (100, 150, 200, 250):
        q = [r for r in rows if r["scenario"] == s and r["target"] == ev]
        if not q: continue
        m = lambda f: round(float(np.mean([f(r) for r in q])), 4)
        out.append(dict(scenario=s, events=ev, n=len(q), auc={k: m(lambda r: r["auc"][k]) for k in q[0]["auc"]}, m3_m2=m(lambda r: win(r, "m3_m2")), m3_claim=m(lambda r: win(r, "m3_m2") and win(r, "m3_s")), m4_m2=m(lambda r: win(r, "m4_m2")), m4_claim=m(lambda r: win(r, "m4_m2") and win(r, "m4_s")),
            m4_m40=m(lambda r: win(r, "m4_w1")), m4_m40_lose=m(lambda r: lose(r, "m4_w1")), m40_m2=m(lambda r: win(r, "w1_m2")), m4_all=m(lambda r: win(r, "m4_w1") and win(r, "m4_m2") and win(r, "m4_s")), m4_m3_win=m(lambda r: win(r, "m4_m3")), m4_m3_lose=m(lambda r: lose(r, "m4_m3")),
            g_m3=m(lambda r: r["m3_m2"][0]), g_m4=m(lambda r: r["m4_m2"][0]), g_m40=m(lambda r: r["w1_m2"][0]), g_filter=m(lambda r: r["m4_w1"][0]), diag={k: m(lambda r: r["diag"][k]) for k in ("sign_weak", "sign_strong", "corr_s1", "corr_ideal", "auc_now")}, w1_chosen=round(float(np.mean([r["pick"][-1] / 25 for r in q])), 3), wsd=m(lambda r: r["wsd"])))
json.dump(out, open(os.path.join(H, "f_v44.json"), "w"), indent=1)
w("## F. M4 預演（事件是模擬的）\n\n1,000 人、重複 5 次五折後平均預測、雙尾 p<0.05（病人重抽 1,000 次）、每格 " + "–".join(str(x) for x in sorted({min(r['n'] for r in out), max(r['n'] for r in out)})) + " 次。所有模型都含整張影像亮度。陰性對照：100 組亮度配對。M4₀＝w 固定為 1。\n")
w("| 情境 | 事件數 | M3>M2 | M3>M2 且>對照 | M4>M2 | M4>M2 且>對照 | **M4>M4₀** | M4<M4₀ | **M4 同時>M4₀、M2、對照** | M4₀>M2 | 增量 M3−M2 | M4−M2 | M4−M4₀ |\n|" + "---|" * 13)
for r in out: w(f"| {dict(SC)[r['scenario']]} | {r['events']} | {pc(r['m3_m2'])} | {pc(r['m3_claim'])} | {pc(r['m4_m2'])} | {pc(r['m4_claim'])} | {pc(r['m4_m40'])} | {pc(r['m4_m40_lose'])} | {pc(r['m4_all'])} | {pc(r['m40_m2'])} | {r['g_m3']:+.3f} | {r['g_m4']:+.3f} | {r['g_filter']:+.3f} |")
w("\n### 型一錯誤（四種事件數合併，每列 1,200 次；單邊名目值 2.5%）\n\n| 情境 | M3>M2 | M4>M2 | M4₀>M2 | M4>M4₀ | M4<M4₀ | M4 三項同時成立 |\n|---|---|---|---|---|---|---|")
for s in ("none", "shortcut", "strong", "now"):
    q = [r for r in out if r["scenario"] == s]; f = lambda k: pc(np.mean([r[k] for r in q])); w(f"| {dict(SC)[s]} | {f('m3_m2')} | {f('m4_m2')} | {f('m40_m2')} | {f('m4_m40')} | {f('m4_m40_lose')} | {f('m4_all')} |")
w("\n### 情境對哪個模型有利\n\n| 情境 | 弱特徵方向一致率（兩批病人） | 強特徵方向一致率 | 真訊號與當下分數（w＝1）的相關 | 真訊號與「只留弱特徵」分數的相關 | 選到 w＝1 的比例 |\n|---|---|---|---|---|---|")
for s, t in SC:
    q = [r for r in out if r["scenario"] == s]
    if q: d = {k: np.mean([r["diag"][k] for r in q]) for k in q[0]["diag"]}; w(f"| {t} | {pc(d['sign_weak'])} | {pc(d['sign_strong'])} | {d['corr_s1']:+.2f} | {d['corr_ideal']:+.2f} | {pc(np.mean([r['w1_chosen'] for r in q]))} |")
w("""
### 定義與限制

- 每次模擬把 3,386 位病人隨機分成互不重疊的三組：1,193 人學凍結投影（一種 finding 的同期標註）；1,193 人只用來定義「弱／強特徵」與方向（以係數絕對值的中位數切分），任何模型都看不到；1,000 人帶有模擬的未來事件。
- M4 的分數為 Σ w·a·z，w ≥ 0、均方為 1、斜率 ≥ 0，並向 w＝1 收縮；收縮強度與 w 都只在訓練折內決定，訓練病人使用折外分數。
- 「當下的強特徵」不是純粹的虛無情境：強特徵由另一批病人定義，凍結投影與它不完全一致，濾波有時確實有幫助。「當下分數本身」才是 w＝1 恰好正確的情境，但它直接使用 M4₀ 的投影，對 M4₀ 有利。
- M4 與 M4₀ 多用了 1,193 位病人的同期標註，M3 沒有，因此 M3 與 M4 的比較對 M4 有利。
- 只測訊號強度 0.8、整張影像特徵、單一 finding 分數；沒有模擬區塊、多個時間區間與輔助目標。""")
open(os.path.join(H, "RESULTS_F_v44.md"), "w").write("\n".join(o) + "\n"); print(len(rows)); print("\n".join(o))
