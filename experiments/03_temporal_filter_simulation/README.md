# 03 時間濾波的模擬驗證與樣本數（P8）

**問題：** 如果微弱訊號真的能預測未來，分析方法找得到嗎？需要多少事件？
**對應計畫書：** 1.5 節（3）與圖 5b、2.5.5 節與表 8。
**資料：** 3,386 位荷蘭病人的影像特徵（不公開）。**未來事件全部由電腦產生。**

## 結果與限制

結果見計畫書表 8 與圖 5b，這裡不放結果表。

**限制：** 這是規劃用的模擬，不能證明微弱訊號能預測未來。只測一種訊號強度（0.8）。簡化之處見 [設計文件](specs/02-temporal-filter/design.md)。

## 沒有原始資料也能試跑

以下使用假特徵，只能確認程式可以執行，**數字不會等於計畫書的表 8**。

```bash
python tools/make_synthetic_features.py outputs/synthetic_features.npz
cp configs/paths.example.yaml configs/paths.yaml
# 把 paths.yaml 的 features 填成 outputs/synthetic_features.npz
python tools/example_five_patients.py                        # 發病怎麼產生（CPU 即可）
python f_v44.py 0 1 outputs/try.jsonl 4 weak,none            # 小規模模擬
```

## 完整執行

需要原始影像特徵與 GPU。輸出都在 `results/`，不會進版本庫。

```bash
mkdir -p results/raw
python f_v44.py 0 300 results/raw/f_rows_a.jsonl            # 時間濾波的模擬
python f_summary_v44.py                                      # 統計
```
