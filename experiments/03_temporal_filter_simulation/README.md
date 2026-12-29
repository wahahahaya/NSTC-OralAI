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

## 測試

```bash
python -m pytest tests -q        # 約 25 秒；只用 CPU，不需要影像特徵或 configs/paths.yaml
```

全部使用固定種子的 48 維假特徵。`tests/` 中的 `f_check.py`、`f_prof.py`、`f_test.py` 是當天的核對程式，需要影像特徵，pytest 不會執行。

| 檔案 | 檢查什麼 |
|:--|:--|
| `test_events.py` | 三組病人不重疊；事件數符合目標；同一種子結果相同；陰性對照只在亮度相近的 10 人內交換 |
| `test_filter.py` | 濾波權重與 scipy 的最佳解相同，不為負且平方和固定；w 全為 1 時等於未濾波的分數；測試病人的標籤不影響結果 |
| `test_decision.py` | 差值、區間與 p 值等於另外計算的答案；三項條件缺一就不算有效 |
| `test_sample_size.py` | DeLong、McNemar、Wilson 區間等於照定義計算或 scipy 的結果；沒有差異時誤判率約 5% |
| `test_paths.py` | 路徑設定的錯誤訊息；pytest 不收集上述三支舊程式 |

**沒有涵蓋：** 計畫書表 8 的數字（需要真實影像特徵與每格 300 次模擬）、GPU 上的執行結果、`p8_bright_v44.py`、`report_v44.py` 與 `tools/extract_features.py`。
