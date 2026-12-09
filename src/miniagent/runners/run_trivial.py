"""TRIV：task2 平凡基线（方案 §9 / 矩阵 `TRIV`）——**不调 LLM**。

两个变体：

- ``--variant all1``：所有 item ``flag=1``（answer 留空）
- ``--variant all0``：所有 item ``flag=0``（answer 留空）

S0 已实测过这两个平凡基线的量级（全 1 ≈ 0.2000、全 0 ≈ 0.8000），S4 需要在**官方 125**
上重新产出并作为 `A2 vs TRIV` 的对照锚点。

**产物与 `run_baseline.py` 同构**（字段名不能改——S4 打分器依赖它们）：
``records/<idx>.json`` / ``items/<idx>.json`` / ``predictions.json`` / ``items.jsonl`` /
``summary.json`` / ``config.json``（走共享的 ``resolved_config``，``config_id=TRIV`` 保持在
locked 白名单内，变体写进 ``extra.variant``）。

用法（单行）::

    python -m miniagent.runners.run_trivial --eval-set task2_official_125 --variant all1 --out runs/TRIV_all1
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from miniagent.runners._evalset import (
    agent_items,
    load_eval_set,
    load_eval_set_meta,
    make_guard,
    split_sizes,
)
from miniagent.runners.resolved_config import (
    build_resolved_config,
    sha256_text,
)

VARIANTS = ("all1", "all0")


def build_record(item: dict[str, Any], variant: str) -> dict[str, Any]:
    flag = 1 if variant == "all1" else 0
    return {"idx": item.get("idx"), "flag": flag, "answer": ""}


def trivial_resolved_config(
    *,
    track: str,
    task: str,
    eval_set: str,
    split: str | None,
    variant: str,
) -> dict[str, Any]:
    """构造 TRIV 的 resolved config（**哈希口径的唯一实现**）。"""
    sampling = {"temperature": None, "max_tokens": 0, "seed": None, "thinking": "n/a"}
    return build_resolved_config(
        config_id="TRIV",
        track=track,
        framework="none",
        task=task,
        eval_set=eval_set,
        split=split or "all",
        seeds=[],
        sampling=sampling,
        system_prompt_sha256={"trivial": sha256_text(f"TRIV:{variant}")},
        extra={"variant": variant, "llm_calls": 0},
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TRIV：task2 平凡基线（不调 LLM）")
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--track", default="A")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    # 先读**只读元信息**（拿 task / eval_set 名），再算 config_sha256，
    # 最后才带 guard 去读记录——locked 守卫靠 config_sha256 放行，顺序不能反。
    meta = load_eval_set_meta(args.eval_set)
    task = str(meta.get("task") or "task2")
    if task != "task2":
        raise SystemExit(f"[run_trivial] TRIV 只适用于 task2，当前评测集 task={task!r}")

    out = Path(args.out)
    resolved = trivial_resolved_config(
        track=args.track,
        task=task,
        eval_set=str(meta["eval_set"]),
        split=args.split,
        variant=args.variant,
    )
    guard = make_guard(
        eval_set=str(meta["eval_set"]),
        split=args.split,
        config_sha256=resolved["config_sha256"],
        config_id="TRIV",
        track=args.track,
        framework="none",
        run_id=out.name,
        actor="miniagent.runners.run_trivial",
    )

    raw = load_eval_set(args.eval_set, split=args.split, guard=guard)
    items = agent_items(raw)
    if args.limit:
        items = items[: args.limit]

    if args.fresh and out.exists():
        shutil.rmtree(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "items").mkdir(parents=True, exist_ok=True)

    resolved["n_items"] = len(items)
    resolved["limit"] = args.limit
    (out / "config.json").write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    started = time.monotonic()
    metas: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for it in items:
        rec_p = out / "records" / f"{it['idx']}.json"
        itm_p = out / "items" / f"{it['idx']}.json"
        if args.resume and rec_p.exists() and itm_p.exists():
            continue
        rec = build_record(it, args.variant)
        rec_p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        meta = {
            "idx": it["idx"],
            "termination": "ok",
            "llm_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0,
            "retries": 0,
            "truncated_calls": 0,
            "parse_ok": True,
            "finish_reason": "",
            "degraded": False,
            "failures": [],
            "variant": args.variant,
        }
        itm_p.write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")
        metas.append(meta)
        records.append(rec)

    # 汇总（resume 时从磁盘重读，保证与单配置运行一致）
    all_records: list[dict[str, Any]] = []
    all_metas: list[dict[str, Any]] = []
    for it in items:
        rec_p = out / "records" / f"{it['idx']}.json"
        itm_p = out / "items" / f"{it['idx']}.json"
        if rec_p.exists() and itm_p.exists():
            all_records.append(json.loads(rec_p.read_text(encoding="utf-8")))
            all_metas.append(json.loads(itm_p.read_text(encoding="utf-8")))
    all_records.sort(key=lambda r: r.get("idx", 0))
    all_metas.sort(key=lambda m: m.get("idx", 0))

    preds = {"task1": [], "task2": []}
    preds[task] = all_records
    (out / "predictions.json").write_text(
        json.dumps(preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (out / "items.jsonl").open("w", encoding="utf-8") as fh:
        for m in all_metas:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")

    summary = {
        "run_id": out.name,
        "config_sha256": resolved["config_sha256"],
        "config_id": "TRIV",
        "variant": args.variant,
        "track": args.track,
        "task": task,
        "eval_set": raw["eval_set"],
        "split": args.split or "all",
        "split_sizes": split_sizes(raw),
        "n_items": len(all_metas),
        "wall_seconds": round(time.monotonic() - started, 2),
        "llm_calls_total": 0,
        "llm_calls_mean": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cost_usd": 0.0,
        "termination_counts": {"ok": len(all_metas)},
        "compliance": "平凡基线：不调模型、无检索、无向量库",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[run_trivial] {args.variant}：{len(all_metas)} 条 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
