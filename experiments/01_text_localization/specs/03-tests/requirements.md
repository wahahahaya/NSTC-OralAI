# Requirements: 可直接執行的測試（P6）

> 2026-12-29 補寫。測試先寫好並通過，本文件依實際的測試檔整理，不是執行前寫好的規格。

## Context

```text
前一單元：02-root-canal-diagnosis
下一單元：以八種徵象、逐一配對的資料重做（計畫第一年）
```

## Requirements

- **R1** The tests shall 不需要私人資料、GPU 或 configs/paths.yaml，並在一分鐘內完成。
- **R2** The tests shall 不修改公開的程式，也不在實驗資料夾寫入檔案。
- **R3** The tests shall 把統計結果與另外計算的答案、已知答案或不變性比較，不只檢查能否匯入。
- **R4** WHERE 程式需要未公開的模組，the tests shall 使用替代模組，並註明它不是原始程式。
- **R5** IF 測試發現程式的問題，THEN the test shall 標為預期失敗並寫明原因，不放寬條件。
