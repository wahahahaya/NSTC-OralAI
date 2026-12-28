"""由 outputs/ 的完整統計產生公開結果表：正確描述（facts）對隨機置換描述（shuffled）。
用法：python public_table.py <results.json> <輸出資料夾>"""
import json, sys
from pathlib import Path

source, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
KEEP = ("facts", "shuffled", "facts-shuffled", "facts_mean_above_all_shuffles")
result, lines = {}, ["# P6：正確描述對隨機置換描述（nl_val，留出的徵象）", ""]
for metric, title in (("auroc", "區塊 AUROC"), ("hit", "命中率")):
    block = source["metrics"][metric]
    rows = {**block["findings"], "mean": block["mean"]}
    result[metric] = {name: {k: v for k, v in row.items() if k in KEEP} for name, row in rows.items()}
    lines += [f"## {title}", "", "| 留出的徵象 | 正確描述（3 個種子） | 隨機置換（5 種配法） | 差值 |", "|:--|:-:|:-:|:-:|"]
    for name, row in result[metric].items():
        a, b = row["facts"], row["shuffled"]
        lines.append(f"| {name} | {a['mean']:.3f} | {b['mean']:.3f}（{min(b['each']):.3f}–{max(b['each']):.3f}） | {a['mean'] - b['mean']:+.3f} |")
    lines.append("")
out.mkdir(parents=True, exist_ok=True)
(out / "p6_facts_vs_shuffled.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
(out / "p6_facts_vs_shuffled.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
