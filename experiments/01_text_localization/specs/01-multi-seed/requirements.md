# Requirements: 正確描述對隨機置換描述，多種子重跑（P6）

> 本文件於 2026-12-28 晚間依實際執行的程式與檔案時間**事後整理**，不是執行前寫好的規格。

## Context

```text
前一單元：單一種子的第一次預試（12/23）
下一單元：02-root-canal-diagnosis
```

## Requirements

- **R1** The runner shall 使用原本的訓練程式、設定與資料切分，不修改原始檔案。
- **R2** The experiment shall 輪流留出 7 種徵象，每種各有正確描述 3 個種子、隨機置換描述 5 種配法；種子 0 沿用 12/23 第一次預試的執行，只補跑其餘種子。
- **R3** The evaluation shall 只讀 nl_val；測試集在設定凍結前不讀。
- **R4** WHERE 使用較快的損失計算，the program shall 與原本的計算結果一致。
- **R5** IF 某次執行已有 metrics.json，THEN the runner shall 略過，讓中斷後可以續跑。
- **R6** The summary shall 以病人為單位重抽 10,000 次，並另外報告把種子與配法一起重抽的區間。
- **R7** The summary shall 報告每一種徵象，包括正確描述較差的徵象。
