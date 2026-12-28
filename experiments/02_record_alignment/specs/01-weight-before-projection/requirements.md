# Requirements: 把 finding 權重放在投影之前（P7 重跑）

> 本文件於 2026-12-28 晚間依實際執行的程式與檔案時間**事後整理**，不是執行前寫好的規格。

## Context

```text
前一單元：P7 第一次實驗 F(z)⊙w（12/24）
下一單元：02-finding-weight-heat
```

## Requirements

- **R1** The program shall 沿用第一次實驗的五折、投影 F 的設定與資料，只改變權重的位置。
- **R2** The program shall 先訓練 F，再凍結 F 訓練每種 finding 一組的權重，由全為 1 開始。
- **R3** The control shall 在同年齡層內打亂病歷 20 次，並重新訓練 F 與權重。
- **R4** The summary shall 同時列出兩種順序、只有投影、投影前與打亂病歷的結果。
- **R5** The summary shall 以病人為單位重抽 2,000 次，計算 95% 區間。
