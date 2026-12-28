# 04 紀錄可靠度與證據搜尋（P9）

**問題：** 歷史紀錄有錯時，讓模型知道每筆紀錄的可靠度，能不能減少引用錯誤？
**對應計畫書：** 1.5 節（4）與圖 6c、2.6.2 節。
**資料：** 公開的國際事件圖譜 ICEWS14，隨機替換 30% 紀錄。不使用病人資料。

## 結果與限制

結果見計畫書 1.5 節（4）、2.6.2 節與圖 6c，這裡不放結果表。`A` 到 `D` 的意思見 [設計文件](specs/01-reliability-in-training/design.md)。

**限制：** 錯誤是人為隨機產生的，資料也不是病歷，不能直接推論到臨床。校準可靠度時，用了另一份已知哪些紀錄錯誤的資料；臨床上需要專家複查才有這種答案。歷史紀錄都正確時，使用可靠度會讓 MRR 略降（模糊規則 41.73 → 41.65，邏輯迴歸 41.73 → 41.47）。

## 執行

本資料夾**不附** RAPTOR 的 `agent.py` 與 `a2c.py`，因為原始碼的授權尚未確定。RAPTOR 是團隊成員共同開發的時序圖譜推理方法；`core/env_gpu.py` 是依它的動作規則改寫的 GPU 版本。填好 `configs/paths.yaml` 後，先由您自己的 RAPTOR 原始碼複製：

```bash
python tools/get_raptor_code.py
mkdir -p logs runs eval
python check.py && python check_rl.py                 # 確認與原本的 RAPTOR 相同
python train.py --rel fuzzy --seed 0 --debug 1 --out runs_debug   # 試跑
python queue_runs.py                                  # 20 個模型
for s in 0 1 2 3 4; do python eval_seed.py $s; done
python analyse.py 0 1 2 3 4
```
