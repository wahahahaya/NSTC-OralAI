# Design: 以 F(z)⊙g_k 重算圖 11 的熱圖

> 需求與設計在執行前已寫好簡短版本；本文件為整理後的版本。

## Purpose

計畫書改用 F(z)⊙g_k，但圖 11 的熱圖是以 F(w⊙z) 算的。本單元確認兩者差多少，決定圖要不要重畫。

## Outputs

```text
- results/gk_heat.json：相關、重疊與名次（不公開）
- outputs/*.npz：熱圖數值（不公開）
```
