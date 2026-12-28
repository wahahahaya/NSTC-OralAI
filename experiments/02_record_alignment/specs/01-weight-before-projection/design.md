# Design: 把 finding 權重放在投影之前（P7 重跑）

> 本文件於 2026-12-28 晚間依實際執行的程式與檔案時間**事後整理**，不是執行前寫好的規格。

## Purpose

第一次實驗的順序是 F(z)⊙w。本單元測試先乘權重、再投影 F(w⊙z)，看結果是否不同。

## 名稱對照

| 檔案中的名稱 | 意思 |
|:--|:--|
| `z` | 投影前 |
| `F` | 只有投影 |
| `Fw` | F(z)⊙g：計畫書採用的順序。檔案中的 w 就是計畫書的類別特定權重 g_k |
| `wF` | F(w⊙z)：本單元測試的順序 |
| `*_shuffled` | 打亂病歷後重新訓練的對照 |
| `taught_mean` | 六種 finding 的平均 |

這裡的 w **不是**時間濾波，資料只有同一時間點的病歷。

## Main files

```text
run_wfirst.py        訓練；重用第一次實驗的函式，不改原始檔案
summarize_wfirst.py  統計，產生 results.json 與 results.md
heat_export.py       匯出一位病人的熱圖數值（不公開）
```

## Failure cases

```text
- 投影 F 與第一次實驗不同：程式記錄兩者的最大差異；種子 0 直接使用第一次存檔的 F
```
