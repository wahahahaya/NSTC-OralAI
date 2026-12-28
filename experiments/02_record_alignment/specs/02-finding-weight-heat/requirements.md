# Requirements: 以 F(z)⊙g_k 重算圖 11 的熱圖

> 需求與設計在執行前已寫好簡短版本；本文件為整理後的版本。

## Context

```text
前一單元：01-weight-before-projection
下一單元：第二階段：時間濾波（需要追蹤病歷）
```

## Requirements

- **R1** The script shall 使用已存檔的權重，不重新訓練。
- **R2** The script shall 報告新舊熱圖的相關係數與最熱 5% 區域的重疊比例。
- **R3** The script shall 報告這位病人的熱區集中程度在所有病人中的名次。
- **R4** IF 投影矩陣與前一單元不同，THEN the script shall 停止。
