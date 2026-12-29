# 02 影像與同期病歷的對應（P7）

**問題：** 只訓練一層投影，能不能讓影像特徵對上同一時間的病歷？
**對應計畫書：** 1.5 節（3）與圖 5a、2.5.2 節第一階段、圖 11。
**資料：** 資料集 DentEMR-Pano 的 428 例，五折交叉驗證。資料請向原作者的發布頁取得，授權以該頁為準；本資料夾不轉載。

## 結果與限制

結果見計畫書 1.5 節（3）、2.5.2 節與圖 5a，這裡不放結果表。**名稱要注意：** 程式中的 `Fw` 就是 F(z)⊙g_k，見 [名稱對照](specs/01-weight-before-projection/design.md)。

**限制：** 資料只有同一時間點的病歷，不能說明未來風險。加上 g_k 沒有提高平均 AUROC。齲齒為 0.52，接近隨機。

## 執行

需要第一次 P7 實驗的輸出與程式。先填好 `configs/paths.yaml`。

```bash
python run_wfirst.py --folds 1 --debug        # 試跑
python run_wfirst.py --folds 0 1 2 3 4
python summarize_wfirst.py
mkdir -p heat outputs
python heat_export.py && python gk_heat.py    # 圖 11 的熱圖數值
```

`heat_export.py` 只為圖 11 的那一位病人而寫，牙位寫死在程式中，不能直接用在其他病人。

## 測試

```bash
python -m pytest tests -q            # 約 5 秒；不需要 GPU、資料集或 configs/paths.yaml
python validate_weight_order.py      # 核對 F(w⊙z) 的相似度公式
```

全部使用固定種子的假資料。未公開的第二年程式以 `tests/stand_in.py` 的簡化版本代替。

| 檔案 | 檢查什麼 |
|:--|:--|
| `test_cosines.py` | F(w⊙z) 的相似度等於逐句照定義計算；w＝1 時等於只有投影；w 乘上任意正數結果不變 |
| `test_run_fold.py` | 測試病人不參與訓練與選擇設定；先固定投影再訓練權重；只在同年齡層的訓練病人之間打亂病歷 |
| `test_summarize.py` | AUROC、95% 區間與打亂病歷的 p 值，等於另外計算的答案 |
| `test_gk_heat.py` | 新舊熱圖的相關、重疊與名次；投影矩陣不同時停止 |
| `test_paths.py` | 路徑設定的錯誤訊息 |

**沒有涵蓋：** 真正的訓練、F(z)⊙g_k 的熱圖公式與牙位計算（都在未公開的程式中），以及只為一位病人而寫的 `heat_export.py`。
