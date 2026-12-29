# Design: 可直接執行的測試（P8）

> 2026-12-29 補寫。測試先寫好並通過，本文件依實際的測試檔整理，不是執行前寫好的規格。

## Purpose

確認模擬的分組、時間濾波的最佳化、三項條件的判定與樣本數公式都正確。

## 做法

```text
1. conftest.py 把公開的程式複製到暫存資料夾，並產生 3,386 人、48 維的假特徵
2. f_v44.py、p8_v44.py 直接匯入；一匯入就開始計算的程式，只從原始碼取出需要的函式
3. 比較對象：scipy 的最佳化與檢定、scikit-learn 的 AUC、照定義列舉
```

用 48 維而不是 576 維，是為了在 CPU 上於一分鐘內完成。程式的算法與維度無關。

## Main files

```text
tests/test_events.py           分組、事件、切分、陰性對照
tests/test_filter.py           時間濾波的權重與防止資料洩漏
tests/test_decision.py         重抽區間、p 值與判定
tests/test_sample_size.py      樣本數與檢定力公式
tests/test_paths.py            路徑設定與收集範圍
```

## 說明

- w 全為 1 時，兩個模型的分數完全成比例，但最後的預測不會逐位相同。原因是時間濾波模型以訓練病人標準化，未濾波模型以全部病人標準化，第二層 ridge 的懲罰因此略有不同。測試中 AUC 相差小於 0.001。
- pytest 預設也會收集 `*_test.py`，所以 f_test.py 要以 conftest.py 的 collect_ignore 排除。

## Failure cases

```text
- 全新下載時沒有 outputs/：validate_sample_size.py 原本會在最後寫檔時停止；2026-12-29 已改為自動建立
```
