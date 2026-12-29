# Development Log：影像與同期病歷的對應（P7）

> 時間取自檔案的修改時間（台北時間）。本紀錄於 2026-12-28 晚間**事後整理**。

## 2026-12-28 10:54–11:13 - 單元 01：權重放在投影之前

### Goal
測試 F(w⊙z)，並與第一次實驗的 F(z)⊙w 並列。

### Commands Run
```bash
python run_wfirst.py --folds 1 --debug
python run_wfirst.py --folds 0 1 2 3 4      # 當天分成兩批執行
python summarize_wfirst.py
```

### Result
```text
六種 finding 的平均 AUROC
- 投影前                0.559
- 只有投影 F(z)          0.703
- F(z)⊙w（計畫書採用）    0.701
- F(w⊙z)（本單元）        0.704
- 打亂病歷               0.543
```

### Observations
- 進步來自投影，不是權重。權重放在前面或後面，結果都差不多。
- 有兩折的權重停在第 0 輪，也就是剛好等於 1。

## 2026-12-28 17:50–18:12 - 設計決定

### Reasoning
這組權重放在投影之前，會佔用時間濾波的位置，也容易被誤認為時間濾波。討論後決定：

```text
- 每種 finding 的權重放在投影之後，改稱類別特定權重 g_k
- 「濾波」只指第二階段、投影之前的時間濾波
- 計畫書改列 F(z)⊙g_k 的既有結果，不需要重新訓練
```

## 2026-12-28 18:14 - 單元 02：重算圖 11 的熱圖

### Result
```text
- 根尖透射影：與舊熱圖相關 0.953，最熱 5% 重疊 85.5%，55 例中第 3
- 殘根：相關 0.959，重疊 85.0%，42 例中第 2
```

### Next Action
重疊不是 100%，因此重畫圖 11。

## 2026-12-29 12:23–12:46 - 單元 03：可直接執行的測試

> 本筆紀錄當天寫成。

### Goal
核對 F(w⊙z) 的公式、五折的資料切分與統計方法。

### Current Unit
```text
03-tests
```

### Files Changed
```text
新增 tests/、validate_weight_order.py、specs/03-tests/
修改 README.md（測試一節）、requirements.txt（加入 pytest）
公開的實驗程式沒有更動
```

### Operations
```text
- 把 cosines_wfirst 與逐句照定義計算的結果比較
- 以只記錄、不訓練的替代模組執行 run_fold，檢查每一步用到哪些病人
- 以假的五折結果執行 summarize_wfirst.py 與 gk_heat.py
- 在暫存複本中故意改錯 13 處，確認測試會失敗
```

### Reasoning
報告的數字來自目前的程式，因此只加測試，不改程式。

### Commands Run
```bash
python -m pytest tests -q
python validate_weight_order.py
```

### Result
```text
30 passed in 3.53s
validate_weight_order.py：三項的最大差異為 1.8e-07、2.5e-07、2.1e-07，全部通過
環境：Python 3.10.20，套件版本同 requirements.txt，只用 CPU
故意改錯的 13 處全部被測出
```

### Errors
```text
None
```

### Observations
- F(z)⊙g_k 的熱圖公式與牙位計算在未公開的程式中，測試沒有涵蓋。
- 投影為對角矩陣時，F(w⊙z) 與 F(z)⊙w 相同；一般情況下不同。

### Next Action
沒有。
