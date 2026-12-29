# Requirements: 可直接執行的測試（P7）

> 2026-12-29 補寫。測試先寫好並通過，本文件依實際的測試檔整理，不是執行前寫好的規格。

## Context

```text
前一單元：02-finding-weight-heat
下一單元：第二階段：時間濾波（需要追蹤病歷）
```

## Requirements

- **R1** The tests shall 不需要資料集、GPU 或 configs/paths.yaml，並在一分鐘內完成。
- **R2** The tests shall 不修改公開的程式，也不在實驗資料夾寫入檔案。
- **R3** The tests shall 把 F(w⊙z) 的相似度與逐句照定義計算的結果比較，並檢查 w＝1 與倍數不變性。
- **R4** The tests shall 確認測試病人不參與訓練、選擇設定與打亂病歷。
- **R5** WHERE 程式需要未公開的模組，the tests shall 使用替代模組，並註明它不是原始程式。
