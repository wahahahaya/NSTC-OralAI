# 04 邊可靠度與證據搜尋（P9）

**問題：** 圖譜裡有錯誤的邊時，讓模型知道每條邊的可靠度，能不能減少引用錯誤？引用錯誤之後會怎樣？
**對應計畫書：** 1.5 節（4）與圖 6c、2.6.2 節。
**資料：** 公開的國際事件圖譜 ICEWS14，把 30% 的邊隨機改接至錯誤的對象。不使用病人資料。
**用詞：** 一條「邊」就是一個四元組（起始狀態、關係、後續狀態、日期）。程式裡寫作 `fact`，與計畫書的 fact（醫學知識陳述）不同。

## 結果與限制

錯誤引用率見計畫書 1.5 節（4）、2.6.2 節與圖 6c，這裡不放結果表。`A` 到 `D` 的意思見 [設計文件](specs/01-reliability-in-training/design.md)。

**限制：** 錯誤是人為隨機產生的，資料也不是病歷，不能直接推論到臨床。校準可靠度時，用了另一份已知哪些邊錯誤的資料；臨床上需要專家複核才有這種答案。所有邊都正確時，使用邊可靠度會讓 MRR 略降（模糊規則 41.73 → 41.65，邏輯迴歸 41.73 → 41.47）。

## 執行

本資料夾**不附** RAPTOR 的 `agent.py` 與 `a2c.py`，因為原始碼的授權尚未確定。RAPTOR 是團隊成員共同開發的時序知識圖譜推理方法；`core/env_gpu.py` 是依它的動作規則改寫的 GPU 版本。填好 `configs/paths.yaml` 後，先由您自己的 RAPTOR 原始碼複製：

```bash
python tools/get_raptor_code.py
mkdir -p logs runs eval
python check.py && python check_rl.py                 # 確認與原本的 RAPTOR 相同
python train.py --rel fuzzy --seed 0 --debug 1 --out runs_debug   # 試跑
python queue_runs.py                                  # 20 個模型
for s in 0 1 2 3 4; do python eval_seed.py $s; done
python analyse.py 0 1 2 3 4
python citation_effect.py --log logs/citation_effect.txt          # 單元 02：引用錯誤邊的影響，不需要 GPU
```

## 單元

| 單元 | 回答什麼 | 狀態 |
|:--|:--|:--|
| [01-reliability-in-training](specs/01-reliability-in-training/requirements.md) | 邊可靠度要放在訓練，還是搜尋？ | 2026-12-28 完成 |
| [02-wrong-citation-effect](specs/02-wrong-citation-effect/requirements.md) | 首條路徑引用錯誤的邊時，答案與證據各會怎樣？ | 2026-12-29 完成；尚未寫入計畫書 |

## 測試

```bash
python -m pytest tests -q                # 不需要 GPU，也不需要 ICEWS14 或 RAPTOR 原始碼
python validate_edge_reliability.py      # 核對圖 13 的示意數字，以及模糊評分與公式一致
```

| 檔案 | 檢查什麼 |
|:--|:--|
| `test_edge_reliability.py` | 模糊分數等於公式的加權平均；不讀取未來的邊；植入錯誤時只改被標記的邊 |
| `test_path_search.py` | 不引用查詢當天或之後的邊；可靠度權重為 0 或可靠度全為 1 時排序不變；選擇機率相同時 a 優先於 b；首條路徑只要有一條錯誤的邊就算錯誤引用 |
| `test_citation_effect.py` | 四類比例、條件正確率、兩種分母、配對變化與手算相同；題數或錯誤引用率與單元 01 不同就停止 |

沒有涵蓋：RAPTOR 代理本身的訓練與推理。這部分由 `check.py`、`check_rl.py` 檢查，需要 GPU、ICEWS14 與 RAPTOR 原始碼。
