# Design: 可直接執行的測試（P7）

> 2026-12-29 補寫。測試先寫好並通過，本文件依實際的測試檔整理，不是執行前寫好的規格。

## Purpose

確認權重放在投影之前的公式、五折的資料切分與統計方法都正確。

## 做法

```text
1. conftest.py 把公開的 *.py 複製到暫存資料夾，並產生 100 位假病人的第一次實驗輸出
2. stand_in.py 代替未公開的 methods.NTSC_p7；train 只記錄收到哪些病人與設定，不訓練
3. validate_weight_order.py 從 run_wfirst.py 的原始碼取出 cosines_wfirst，單獨核對公式
```

## Main files

```text
validate_weight_order.py       公式核對，直接執行
tests/test_cosines.py          相似度公式
tests/test_run_fold.py         資料切分與訓練順序
tests/test_summarize.py        統計
tests/test_gk_heat.py          熱圖比較
tests/test_paths.py            路徑設定
```

## 限制

F(z)⊙g_k 的熱圖公式在未公開的 finding_heat 中。測試只檢查 gk_heat.py 如何比較兩張熱圖，不檢查熱圖本身。
