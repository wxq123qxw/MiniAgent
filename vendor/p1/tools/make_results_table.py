"""汇总各阶段指标产物，输出报告用的对比表（Markdown）。

用法：
    python tools/make_results_table.py                 # 读 reports/metrics_*.json
    python tools/make_results_table.py --markdown      # 输出 Markdown 表格

表格口径与报告第七节一致：
  轨道 A（验证集，有金标）：零样本 → LoRA A/B/C
  轨道 B（测试集）：task1 不可评，task2 用 125 条人工标注
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

# 阶段标签 → 展示名
DEV_ROWS = [
    ("zero_shot", "零样本基线"),
    ("lora_A", "LoRA A（r16/2ep）"),
    ("lora_B", "LoRA B（r32/3ep）"),
    ("lora_C", "LoRA C（r64/3ep）"),
]


def load(tag: str) -> dict | None:
    p = REPORTS / f"metrics_{tag}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def dev_table() -> list[list[str]]:
    head = ["组别", "Task1", "Task2", "Score_2task", "bleu_w", "sim_w", "emo_acc",
            "flag_acc", "ans_BS"]
    rows = [head]
    for tag, label in DEV_ROWS:
        m = load(tag)
        if not m:
            continue
        s = m.get("summary", {})
        rows.append([
            label,
            f"{s.get('Task1_score', 0):.4f}",
            f"{s.get('Task2_score', 0):.4f}",
            f"{s.get('Score_2task', 0):.4f}",
            f"{m['task1'].get('bleu_words', 0):.4f}",
            f"{m['task1'].get('sim_words', 0):.4f}",
            f"{m['task1'].get('emo_acc', 0):.4f}",
            f"{m['task2'].get('flag_acc', 0):.4f}",
            f"{m['task2'].get('answer_bertscore', 0):.4f}",
        ])
    return rows


def test_table() -> list[list[str]]:
    head = ["版本", "task1", "task2 flag_acc", "task2 ans_BS", "Task2", "金标条数"]
    rows = [head]
    for p in sorted(REPORTS.glob("metrics_final_*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        t1, t2 = m.get("task1", {}), m.get("task2", {})
        cov = t2.get("coverage", {})
        t1_state = "不可评（无金标）" if t1.get("available") is False else f"{t1.get('Task1_score', 0):.4f}"
        rows.append([
            p.stem.replace("metrics_", ""),
            t1_state,
            f"{t2.get('flag_acc', 0):.4f}",
            f"{t2.get('answer_bertscore', 0):.4f}",
            f"{t2.get('Task2_score', 0):.4f}",
            str(cov.get("n_gold_records", "-")),
        ])
    return rows


def judge_table() -> list[list[str]]:
    rows = [["裁判产物", "n", "关键指标"]]
    for p in sorted(REPORTS.glob("judge_*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("mode") == "pointwise":
            detail = (f"overall={m.get('overall')} 长度比={m.get('length_ratio_pred_over_ref')} "
                      f"parse_rate={m.get('parse_rate')}")
            rows.append([p.stem, str(m.get("n", "-")), detail])
        else:
            rows.append([
                p.stem, str(m.get("n_valid", "-")),
                f"零样本胜率={m.get('score_a')} 位置一致率={m.get('position_agreement_rate')}",
            ])
    return rows


def md(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    out = ["| " + " | ".join(rows[0]) + " |",
           "|" + "|".join(["---"] * len(rows[0])) + "|"]
    for r in rows[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def plain(rows: list[list[str]]) -> str:
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for r in rows:
        lines.append("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true", help="输出 Markdown 表格")
    args = ap.parse_args()

    blocks = [("轨道 A：验证集（有金标）", dev_table()),
              ("轨道 B：测试集", test_table()),
              ("LLM 裁判（辅助维度）", judge_table())]
    for title, rows in blocks:
        if len(rows) < 2:
            continue
        print(f"\n=== {title} ===")
        print(md(rows) if args.markdown else plain(rows))


if __name__ == "__main__":
    main()
