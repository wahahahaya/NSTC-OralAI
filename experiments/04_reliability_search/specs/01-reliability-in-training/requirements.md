# Requirements: 可靠度放在訓練或搜尋（P9）

> 執行前寫下的規格是 `SPEC_original.md`；本文件於當天晚間依規範格式整理。

## Context

```text
前一單元：只在搜尋時使用可靠度（12/26）
下一單元：以臨床病歷比較兩種可靠度估計
```

## Requirements

- **R1** The experiment shall 隨機替換 30% 歷史紀錄的事件對象；問題與答案保持正確。
- **R2** The experiment shall 讓校準、訓練、驗證與測試的錯誤各自獨立產生。
- **R3** The reliability estimator shall 只使用該紀錄之前的歷史，不讀取錯誤標記。
- **R4** WHERE 所有可靠度都等於 1，the program shall 與原本的 RAPTOR 完全相同。
- **R5** The experiment shall 比較只在搜尋使用、只在訓練使用、兩者都用，各 5 個隨機種子。
- **R6** The search weight shall 只由驗證集決定。
- **R7** The report shall 照實報告結果，包括不如預期的結果。
