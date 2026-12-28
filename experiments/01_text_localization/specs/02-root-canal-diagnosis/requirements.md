# Requirements: 根管充填的分數為什麼低（事後診斷）

> 本文件於 2026-12-28 晚間依實際執行的程式與檔案時間**事後整理**，不是執行前寫好的規格。

## Context

```text
前一單元：01-multi-seed
下一單元：由牙醫師確認每條描述是否在描述該徵象
```

## Requirements

- **R1** The script shall 先重現原本的分數（3 個種子平均 0.418），再做任何拆解。
- **R2** The script shall 分別計算 15 條描述各自的 AUROC，以及依內容分組後的 AUROC。
- **R3** The script shall 計算 15 條平均所定位的區域，與每一種徵象標註的 AUROC。
- **R4** The report shall 標明這是看過結果後的診斷，不得用挑選後的描述取代原本的 0.418。
