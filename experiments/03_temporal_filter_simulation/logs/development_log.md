# Development Log：時間濾波的模擬與樣本數（P8）

> 時間取自檔案的修改時間（台北時間）。本紀錄於 2026-12-28 晚間**事後整理**。

## 2026-12-28 10:53–11:45 - 單元 01：樣本數與判定規則

### Goal
計畫改為 1,000 人、五折交叉驗證與 p 值判定，因此重算樣本數。

### Commands Run
```bash
python p8_v44.py 300 results/raw/p8_rows_v44.jsonl
python p8_bright_v44.py 300 results/raw/p8_bright_rows_v44.jsonl
python summary_v44.py && python bcd_v44.py && python e_v44.py && python report_v44.py
```

### Observations
- 原定每格 400 次，為了早點完成，滿 300 次時停止；停止點與結果無關，只用前 300 個種子。
- 只有亮度差異時，若不納入亮度、也不看陰性對照，會把捷徑當成新資訊。因此所有模型都納入亮度，並保留陰性對照。

## 2026-12-28 11:49–13:46 - 單元 02：時間濾波

### Operations
```text
- 11:49 f_test.py：選定投影的懲罰強度
- 11:54 f_check.py：與獨立計算比較
- 11:59 f_v44.py 定稿，之後未再修改
- 13:30–13:46 完成每格 300 次並統計
```

### Result
```text
判定時間濾波有效的比例（100／150／200／250 件事件）
- 微弱訊號    65／80／91／95%
- 強訊號       9／13／16／19%
- 當下分數    0.3／0／0／0%
- 只有亮度    2.0／0／0.7／0.3%
- 無訊號      0.7／0.7／0／0.3%
```

### Reasoning
- 無訊號時，只比較有無濾波會誤判 3.9%；三項條件都要成立則為 0.4%。因此採用三項條件。
- 主要終點至少 150 件事件，目標 200 件。
- 未來由強訊號決定時，也有 9–19% 判定有效。所以預測變準不等於找到微弱訊號，必須另外檢查放大的是哪些特徵。

### Next Action
第一年改用影像區塊向量重做。模擬結果只用於規劃，不能當作時間濾波有效的證據。

## 2026-12-29 12:23–12:46 - 單元 03：可直接執行的測試

> 本筆紀錄當天寫成。

### Goal
以 CPU 與假特徵檢查模擬、時間濾波、判定規則與樣本數公式。

### Current Unit
```text
03-tests
```

### Files Changed
```text
新增 tests/、specs/03-tests/
修改 README.md（測試一節）、requirements.txt（加入 pytest）
公開的實驗程式沒有更動
```

### Operations
```text
- 與 scipy、scikit-learn 及照定義列舉的結果比較
- 檢查三組病人不重疊，以及測試病人的標籤不影響權重
- 在暫存複本中故意改錯 14 處，確認測試會失敗
```

### Reasoning
報告的數字來自目前的程式，因此只加測試，不改程式。

### Commands Run
```bash
python -m pytest tests -q
```

### Result
```text
46 passed, 1 xfailed in 22.70s
環境：Python 3.10.20，套件版本同 requirements.txt，只用 CPU
故意改錯的 14 處中，起初有 2 處沒有被測出；補上測試後全部被測出
```

### Errors
```text
Error: pytest 收集到舊的 f_test.py，因沒有 paths.yaml 而停止
Cause: pytest 預設也收集 *_test.py
Fix: 在 tests/conftest.py 以 collect_ignore 排除三支舊程式

Error: 全新下載後執行 validate_sample_size.py，會在最後寫檔時停止
Cause: 沒有先建立 outputs/
Fix: 未修改程式；測試標為預期失敗，README 註明先執行 mkdir outputs
```

### Observations
- w 全為 1 時，時間濾波模型與未濾波模型的分數完全成比例，但最後預測的 AUC 仍可相差約 0.0007，因為兩者的標準化方式不同。
- README 的小規模模擬以 2 核心 CPU 執行，8 次模擬約需 2 分鐘。
- 測試不能重現計畫書表 8 的數字。

### Next Action
由使用者決定是否讓 validate_sample_size.py 自動建立 outputs/。

## 2026-12-29 12:46 - 補上缺少的輸出資料夾

### Operations
```text
- validate_sample_size.py 開始時自動建立 outputs/；計算沒有更動，也不影響已報告的數字
- 對應的測試由「預期失敗」改為一般測試，已通過
```
