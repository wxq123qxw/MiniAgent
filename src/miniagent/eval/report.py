"""§9.4 对照表的产出：过程指标汇总 + CSV / Markdown 写手。

过程指标（L3）全部来自各 run 自己的 ``items.jsonl`` 与 ``summary.json``，
**不**从预测文件反推——预测文件里没有调用数、token、延迟这些信息。

对照表的行（方案 §9.4）：任务成功率、平均 LLM 调用数、平均 token、
P50/P95 延迟、工具调用准确率、失败模式分布。

**关于「工具调用准确率」**：``items.jsonl`` 只有 ``tool_calls`` 计数，没有逐次
调用的 schema/命中明细，所以准确率只能从 ``summary.json`` 的
``tool_call_validity_rate``（或 ``tool_call_accuracy``）取；两者都没有时写
``None``（CSV 里留空），**不**用任何近似值冒充。
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    "COMPARISON_COLUMNS",
    "read_run_meta",
    "collect_process_metrics",
    "build_comparison_rows",
    "write_csv",
    "write_markdown",
    "percentile",
]

#: 对照表列（顺序即 CSV 列序）。
COMPARISON_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "track",
    "framework",
    "task",
    "eval_set",
    "split",
    "seed",
    "n_items",
    "format_success",
    "pass_at_0.5",
    "pass_at_0.4",
    "pass_at_0.6",
    "strict_pass",
    "task1_score",
    "task2_score",
    "flag_acc",
    "flag_precision",
    "flag_recall",
    "flag_f1",
    "answer_bertscore",
    "answers_compared",
    "mean_llm_calls",
    "mean_tool_calls",
    "mean_tokens",
    "mean_prompt_tokens",
    "mean_completion_tokens",
    "mean_cached_tokens",
    "mean_cost_usd",
    "latency_p50_ms",
    "latency_p95_ms",
    "tool_call_accuracy",
    "degraded_rate",
    "failure_modes",
)


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值百分位（与 numpy 默认口径一致）。"""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * q
    low = math.floor(k)
    high = math.ceil(k)
    if low == high:
        return ordered[int(k)]
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def _mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def _read_json(path: Path) -> Any:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return rows


def read_run_meta(run_dir: Path) -> dict[str, Any]:
    """读 run 的元信息（``summary.json``，缺失时退回 ``run_meta.json``）。"""
    run_dir = Path(run_dir)
    for name in ("summary.json", "run_meta.json"):
        blob = _read_json(run_dir / name)
        if isinstance(blob, dict):
            meta = dict(blob)
            meta.setdefault("run_id", run_dir.name)
            meta.setdefault("run_dir", run_dir.as_posix())
            return meta
    return {"run_id": run_dir.name, "run_dir": run_dir.as_posix()}


def collect_process_metrics(run_dir: Path) -> dict[str, Any]:
    """从 ``items.jsonl`` / ``summary.json`` 汇总 L3 过程指标。"""
    run_dir = Path(run_dir)
    rows = _read_jsonl(run_dir / "items.jsonl")
    summary = _read_json(run_dir / "summary.json") or {}
    if not isinstance(summary, dict):
        summary = {}

    llm_calls = [float(r.get("llm_calls", 0) or 0) for r in rows]
    tool_calls = [float(r.get("tool_calls", 0) or 0) for r in rows]
    prompt_tokens = [float(r.get("prompt_tokens", 0) or 0) for r in rows]
    completion_tokens = [float(r.get("completion_tokens", 0) or 0) for r in rows]
    cached_tokens = [float(r.get("cached_tokens", 0) or 0) for r in rows]
    costs = [float(r.get("cost_usd", 0) or 0) for r in rows]
    latencies = [float(r.get("latency_ms", 0) or 0) for r in rows]
    degraded = [1.0 if r.get("degraded") else 0.0 for r in rows]

    failures = Counter(str(r.get("termination") or "unknown") for r in rows)

    tool_call_accuracy: float | None = None
    for key in ("tool_call_validity_rate", "tool_call_accuracy", "tool_accuracy"):
        value = summary.get(key)
        if isinstance(value, (int, float)):
            tool_call_accuracy = float(value)
            break

    total_tokens = [p + c for p, c in zip(prompt_tokens, completion_tokens)]

    return {
        "n_items": len(rows),
        "mean_llm_calls": round(_mean(llm_calls), 4),
        "mean_tool_calls": round(_mean(tool_calls), 4),
        "mean_tokens": round(_mean(total_tokens), 2),
        "mean_prompt_tokens": round(_mean(prompt_tokens), 2),
        "mean_completion_tokens": round(_mean(completion_tokens), 2),
        "mean_cached_tokens": round(_mean(cached_tokens), 2),
        "mean_cost_usd": round(_mean(costs), 6),
        "latency_p50_ms": round(percentile(latencies, 0.50), 2),
        "latency_p95_ms": round(percentile(latencies, 0.95), 2),
        "tool_call_accuracy": tool_call_accuracy,
        "degraded_rate": round(_mean(degraded), 6),
        "failure_modes": dict(failures.most_common(5)),
        "failure_mode_total": len(failures),
    }


def build_comparison_rows(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """把各 run 的「质量指标 + 过程指标」拼成对照表的一行。

    ``runs`` 的每一项形如 ``{"meta": {...}, "quality": {...}, "process": {...}}``。
    """
    rows: list[dict[str, Any]] = []
    for entry in runs:
        meta = entry.get("meta") or {}
        quality = entry.get("quality") or {}
        process = entry.get("process") or {}
        row: dict[str, Any] = {
            "run_id": meta.get("run_id"),
            "config_id": meta.get("config_id"),
            "track": meta.get("track"),
            "framework": meta.get("framework"),
            "task": meta.get("task"),
            "eval_set": meta.get("eval_set"),
            "split": meta.get("split"),
            "seed": meta.get("seed"),
            "n_items": quality.get("n_items", process.get("n_items")),
        }
        row.update({key: quality.get(key) for key in (
            "task",
            "format_success",
            "pass_at_0.5",
            "pass_at_0.4",
            "pass_at_0.6",
            "strict_pass",
            "task1_score",
            "task2_score",
            "flag_acc",
            "flag_precision",
            "flag_recall",
            "flag_f1",
            "answer_bertscore",
            "answers_compared",
        )})
        row.update({key: process.get(key) for key in (
            "mean_llm_calls",
            "mean_tool_calls",
            "mean_tokens",
            "mean_prompt_tokens",
            "mean_completion_tokens",
            "mean_cached_tokens",
            "mean_cost_usd",
            "latency_p50_ms",
            "latency_p95_ms",
            "tool_call_accuracy",
            "degraded_rate",
        )})
        row["failure_modes"] = json.dumps(
            process.get("failure_modes") or {}, ensure_ascii=False, sort_keys=True
        )
        rows.append(row)
    return rows


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    """写对照表 CSV（UTF-8，无 BOM，与项目其余产物一致）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(COMPARISON_COLUMNS)
    extra = [c for c in (rows[0].keys() if rows else []) if c not in columns]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns + extra, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns + extra})
    return path


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def write_markdown(
    rows: Sequence[dict[str, Any]],
    path: Path,
    title: str = "P2 框架对照表（§9.4）",
    note: str = "",
) -> Path:
    """写对照表 Markdown。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(COMPARISON_COLUMNS)

    lines: list[str] = [f"# {title}", ""]
    if note:
        lines += [note, ""]
    if not rows:
        lines.append("_（无 run）_")
    else:
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join(["---"] * len(columns)) + "|")
        for row in rows:
            lines.append("| " + " | ".join(_fmt(row.get(c)) for c in columns) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path
