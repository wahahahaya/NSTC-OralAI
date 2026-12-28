# Requirements: 樣本數與判定規則（A–E）

> 本文件於 2026-12-28 晚間依實際執行的程式與檔案時間**事後整理**，不是執行前寫好的規格。

## Context

```text
前一單元：第一版預演（12/26）
下一單元：02-temporal-filter
```

## Requirements

- **R1** The simulation shall 使用 1,000 位病人、五折交叉驗證與雙尾 p < 0.05。
- **R2** The simulation shall 每種情境與事件數重複 300 次。
- **R3** The report shall 說明影像特徵是真的，事件全部是模擬的。
- **R4** WHERE 事件只和影像亮度有關，the report shall 比較加入亮度變項與陰性對照的效果。
- **R5** The planning scripts shall 估計讀片者研究、路徑評讀與命中率比較可偵測的差異。
