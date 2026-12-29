# Requirements: 首條路徑引用錯誤邊的影響

> 2026-12-29 執行前寫下。

## Context

```text
前一單元：01-reliability-in-training（可靠度放在訓練或搜尋）
本單元：首條路徑引用錯誤邊時，答案與證據各會怎樣？加入邊可靠度後，減少的是哪一種錯誤？
```

單元 01 只回答「引用錯誤的比例」，沒有回答「引用錯誤之後會怎樣」。

## Requirements

- **R1** The analysis shall 只使用單元 01 已存的逐題結果（`eval/seed*.npz`），不重新訓練，也不重新搜尋。
- **R2** The analysis shall 把每一題的首條路徑分成四類：答案對或錯 × 有或沒有引用錯誤邊。
- **R3** The analysis shall 分別計算有引用與沒有引用錯誤邊時，首選答案的正確率（Hits@1）。
- **R4** The analysis shall 以同一批題目配對比較：加入邊可靠度後，移除與新增了多少錯誤引用。
- **R5** The uncertainty shall 以同一事實的兩個方向為一單位重抽 10,000 次，先平均五個種子；差值另報告雙尾 p 值。
- **R6** WHEN 重算錯誤引用率，the analysis shall 得到與單元 01 相同的數字；不同時立即停止。
- **R7** IF 某一組的分母為 0，THEN the analysis shall 回報「無法計算」，不可回報 0。
- **R8** The report shall 註明 R3 是描述性比較：難題可能同時較易答錯、也較易引用錯誤邊，不能寫成因果。
