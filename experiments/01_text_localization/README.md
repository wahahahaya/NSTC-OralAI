# 01 文字引導的病灶定位（P6）

**問題：** 給模型正確的醫學描述，是否比給錯的描述更能找到病灶？
**對應計畫書：** 1.5 節（2）與圖 4、2.4.3–2.4.4 節。
**資料：** 有像素標註的荷蘭 DPR。影像不公開。

## 結果與限制

結果見計畫書 1.5 節（2）與圖 4，這裡不放結果表。根管充填的定位明顯較差，事後診斷見 [單元 02](specs/02-root-canal-diagnosis/design.md)。命中率則有 3 種 finding 較差：植體、根管充填與齲齒。

**限制：** 7 種徵象中，只有 3 種勝過全部 5 種置換；以徵象為單位未達顯著（p = 0.109）。評估用的影像也用來決定何時停止訓練，細節見 [設計文件](specs/01-multi-seed/design.md)。

## 執行

需要原始影像特徵與第一年的程式，沒有資料無法執行。先把 `configs/paths.example.yaml` 複製為 `configs/paths.yaml` 並填入路徑。

```bash
python encode_once.py                                             # 文字向量
python run_one.py --held-out caries --condition facts --seed 1    # 執行一次
python batch.py                                                   # 依 parallel.txt（GPU 編號:同時執行數）排隊，可續跑
python summarize.py                                               # 統計，寫出 results.json
python public_table.py results.json results                       # 整理成表格
python per_fact.py                                                # 根管充填的診斷
```

`summarize.py` 保留當天執行的原始版本，由當天的執行紀錄可算出完全相同的區間。公開版 `batch.py` 少一個條件，重新訓練後需先刪去 `summarize.py` 中的 `names` 才能執行；抽樣順序改變，區間會有些微差異。
