# Design: 可靠度放在訓練或搜尋（P9）

> 執行前寫下的規格是 `SPEC_original.md`；本文件於當天晚間依規範格式整理。

## Purpose

臨床紀錄的可靠程度不一。先用公開資料測試：可靠度應該放在訓練，還是放在搜尋？模糊規則和邏輯迴歸哪個較好？

## Data

公開的國際事件時序知識圖譜 ICEWS14，和醫療無關。測試問題 14,742 題。

## 組別

| 組別 | 訓練時使用可靠度 | 搜尋時使用可靠度 |
|:-:|:-:|:-:|
| A | 否 | 否 |
| B | 否 | 是 |
| C | 是 | 否 |
| D | 是 | 是 |

可靠度的估計方式：`fuzzy`（模糊規則）、`logistic`（邏輯迴歸）、`oracle`（直接使用真實錯誤標記，只當作上限）。

## 判斷可靠度的四個線索

```text
support     以前是否有類似紀錄
recency     最近一次是否離現在不久
typicality  這種事件對這個對象是否常見
coverage    過去紀錄是否足以判斷
```

## 主要指標

錯誤引用率：首條路徑（排名第一的答案所用的路徑）至少包含一條錯誤邊的題目比例。以全部題目為分母。

## Main files

```text
core/algorithms/reliability.py  四個線索、模糊規則、邏輯迴歸
core/datasets/corruption.py     產生錯誤
soft.py                         把可靠度放進訓練標記與獎勵
train.py、queue_runs.py         訓練與排隊
eval_seed.py、analyse.py        測試與統計
check.py、check_rl.py           確認可靠度為 1 時與原本相同
```

執行前寫下的原始規格見 [SPEC_original.md](SPEC_original.md)。
