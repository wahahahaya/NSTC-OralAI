# Design: 正確描述對隨機置換描述，多種子重跑（P6）

> 本文件於 2026-12-28 晚間依實際執行的程式與檔案時間**事後整理**，不是執行前寫好的規格。

## Purpose

第一次預試只有一個種子、一種置換配法，結果會受隨機配對影響。本單元用多個種子與多種配法重做，看「正確描述定位較好」是否仍成立。

## Inputs

```text
- 凍結的 AIDPR 前幾層影像特徵（256 維投影前）
- 7 種徵象的教科書描述與文字向量（embeddinggemma-biomed）
- 有像素標註的 DPR：nl_train 訓練、nl_val 評估
```

## Outputs

```text
- runs/<名稱>/metrics.json、val_images.csv、train.log（不公開，含影像編號）
- results/p6_facts_vs_shuffled.json、.md（彙總，不公開）
```

## 分數

區塊對某徵象的分數 ＝ 該徵象各描述的平均相似度 − **參與訓練的**各徵象平均相似度的平均。
指標為區塊 AUROC，以及最熱 5% 面積是否蓋住至少一半病灶（命中率）。

## 判讀結果時要注意

- 區塊只要沾到病灶就算陽性。這條規則是第一次預試看過結果後才定的（12/23），不是事先訂定；本單元全部執行都用同一條規則。
- nl_val 也用來決定何時停止訓練，但只看參與訓練的徵象，不看留出的徵象。

## 「隨機置換」的意思

訓練時把描述與徵象的對應打亂；測試時，留出的徵象一律使用它自己的正確描述。

## Main files

```text
common.py       共用設定，載入原始模組
encode_once.py  先算好所有描述的文字向量
fast.py         較快但數學相同的損失與評估
run_one.py      一次訓練
batch.py        在 GPU 2、3 上排隊執行，可續跑
summarize.py    統計；public_table.py 整理成表格
```

## Failure cases

```text
- 伺服器重啟：重新執行 batch.py，已完成的會略過
- 描述檔被更動：encode_once.py 檢查雜湊值，不符就停止
```

## Testing strategy

```text
- check_old.py：用新的文字向量重算舊模型的分數，與存檔比較
- bench.py、bench2.py：比較原本與較快計算的損失與速度
- perms.py：確認每種徵象的 5 種配法都不同
```
