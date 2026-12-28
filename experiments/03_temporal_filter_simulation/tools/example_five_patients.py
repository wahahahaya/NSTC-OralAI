"""說明「發病」怎麼產生：印出一次模擬中五位病人的分數、風險、抽籤與結果。只需 CPU。
用法：python tools/example_five_patients.py [情境 weak|strong] [目標事件數]"""
import sys
sys.path.insert(0, ".")
import numpy as np
import f_v44 as f

scenario, events = (sys.argv[1] if len(sys.argv) > 1 else "weak"), int(sys.argv[2]) if len(sys.argv) > 2 else 200
made = f.generate([(scenario, events, 0)])[0]
rng = np.random.default_rng([46, 0, events, f.SCEN[scenario][0]])
order = rng.permutation(f.N); finding = f.ELIG[rng.integers(len(f.ELIG))]
f.project([order[:1193]], [finding]); today, _ = f.project([order[1193:2386]], [finding]); cohort = order[2386:]
known = f.standard(f.KNOWN @ rng.standard_normal(f.KNOWN.shape[1]))
weak = np.abs(today[0]) < np.median(np.abs(today[0]))
signal = f.ZS @ (today[0] * (weak if scenario == "weak" else ~weak))
signal = f.standard(signal - f.Q @ (f.Q.T @ signal))
score = (0.75 * known + 0.8 * signal)[cohort]
low, high = -14.0, 6.0
for _ in range(40):
    middle = (low + high) / 2
    low, high = (middle, high) if (1 / (1 + np.exp(-(score + middle)))).mean() * f.n < events else (low, middle)
risk = 1 / (1 + np.exp(-(score + low))); draw = rng.random(f.n); sick = draw < risk
assert (np.asarray(made["y"]) == sick).all(), "與主程式產生的事件不同"
print(f"情境 {scenario}，1,000 人中 {int(sick.sum())} 人發病，基準 {low:.2f}")
print("現況分數  訊號分數  風險%   抽到    發病")
for a, b in ((0, -1.5), (0, 0), (0, 1.5), (1.5, 1.5), (-1, -1)):
    j = int(np.argmin((known[cohort] - a) ** 2 + (signal[cohort] - b) ** 2))
    print(f"{known[cohort][j]:7.2f} {signal[cohort][j]:9.2f} {100 * risk[j]:7.1f} {100 * draw[j]:7.1f}    {'是' if sick[j] else '否'}")
