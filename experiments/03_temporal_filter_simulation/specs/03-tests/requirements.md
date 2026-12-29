# Requirements: 可直接執行的測試（P8）

> 2026-12-29 補寫。測試先寫好並通過，本文件依實際的測試檔整理，不是執行前寫好的規格。

## Context

```text
前一單元：02-temporal-filter
下一單元：以影像區塊、256 維特徵與追蹤病歷重做
```

## Requirements

- **R1** The tests shall 只用 CPU 與假特徵，不需要 configs/paths.yaml，並在一分鐘內完成。
- **R2** The tests shall 不修改公開的程式，也不在實驗資料夾寫入檔案。
- **R3** The tests shall 把時間濾波的權重、重抽區間與檢定力，和獨立的算法比較。
- **R4** The tests shall 確認 w 全為 1 時，時間濾波模型的分數等於未濾波模型。
- **R5** The tests shall 確認三組病人不重疊，且測試病人的標籤不影響權重。
- **R6** pytest shall 不收集 f_check.py、f_prof.py、f_test.py。
- **R7** IF 測試發現程式的問題，THEN the test shall 標為預期失敗並寫明原因，不放寬條件。
