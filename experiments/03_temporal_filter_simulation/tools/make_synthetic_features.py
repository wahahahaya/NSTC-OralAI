"""產生假的影像特徵，讓沒有原始資料的人也能執行程式。數值沒有任何醫學意義，結果不會等於計畫書的數字。
用法：python tools/make_synthetic_features.py outputs/synthetic_features.npz"""
import sys
from pathlib import Path
import numpy as np

rng = np.random.default_rng(0)
patients, dims, findings = 3386, 576, 7
factors = rng.standard_normal((patients, 40))
z = factors @ rng.standard_normal((40, dims)) + 2 * rng.standard_normal((patients, dims))
rate = np.array([0.20, 0.45, 0.15, 0.40, 0.30, 0.60, 0.10])
score = factors[:, :findings] + 0.5 * rng.standard_normal((patients, findings))
present = score > np.stack([np.quantile(score[:, k], 1 - rate[k]) for k in range(findings)])
count = present * rng.integers(1, 5, (patients, findings))
area = count * rng.uniform(200, 4000, (patients, findings))
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, z=z, count=count.astype(float), area=area, brightness=rng.normal(110, 12, patients))
print("wrote", out, z.shape)
