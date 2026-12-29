# Design: 可直接執行的測試（P6）

> 2026-12-29 補寫。測試先寫好並通過，本文件依實際的測試檔整理，不是執行前寫好的規格。

## Purpose

讓沒有資料的人也能確認統計方法正確，並防止日後修改時改變結果。

## 做法

```text
1. conftest.py 把公開的 *.py 複製到暫存資料夾，產生假的 paths.yaml，再執行整支程式
2. stand_in.py 代替未公開的 methods.NTSC，只有匯入時需要的函式
3. 以固定種子產生假的逐張影像分數與假的影像區塊
```

## Main files

```text
tests/conftest.py、tests/stand_in.py                 共用工具與替代模組
tests/test_summarize.py                             統計
tests/test_fast.py                                  較快的損失與評估
tests/test_queue.py                                 排隊、續跑、診斷分組
tests/test_paths_common.py                          路徑與資料清單
```

沒有另外寫 validate_*.py：統計公式都寫在 summarize.py 的主流程中，由 pytest 執行整支程式檢查。

## 限制

- `fast.py` 的比較對象是測試中另外寫的直接算法，不是原始 trainer。
- `fast.py` 以 bfloat16 計算，因此損失只要求相差 2% 以內，梯度 5% 以內。

## Failure cases

```text
- 全新下載時沒有 runs/：batch.py 原本會停止；2026-12-29 已改為自動建立
- 缺少 names 條件的結果：summarize.py 會停止，與 README 的說明一致
```
