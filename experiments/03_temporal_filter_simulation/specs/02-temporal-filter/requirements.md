# Requirements: 時間濾波的模擬驗證（F，計畫書表 8）

> 本文件於 2026-12-28 晚間依實際執行的程式與檔案時間**事後整理**，不是執行前寫好的規格。

## Context

```text
前一單元：01-sample-size
下一單元：以影像區塊、256 維特徵與追蹤病歷重做
```

## Requirements

- **R1** The simulation shall 每次把病人隨機分成三組，彼此不重疊：學投影、定義強弱訊號、研究對象。
- **R2** The simulation shall 不讓任何模型看到定義強弱訊號的那一組。
- **R3** The simulation shall 只在訓練折內決定濾波權重；訓練病人的分數來自沒看過他的權重。
- **R4** The decision rule shall 同時要求時間濾波模型優於未濾波模型、判讀與量測模型、陰性對照，且三項都是 p < 0.05。
- **R5** The simulation shall 包含不應判定有效的情境：無訊號、只有亮度、當下分數本身。
- **R6** The report shall 列出簡化之處與對時間濾波模型有利的假設。
