"""B2 / B3：三段分解对照（矩阵 `B2` / `B3`）——**不调工具**。

- **B2**：词 / 句 / 情各一次 LLM 调用（各用该段自己的 system prompt 与段数据），**无工具、无校验**，
  解析到什么就用什么（缺键用空值占位）——用于隔离「分解」本身的收益。
- **B3**：B2 + **确定性校验 + 失败重试（≤2 次/段）**——用于隔离「校验重试」的收益。

与 A2 的关键区别：A2 是「分角色 solver agent + 工具 + Verifier + 回灌」；B2/B3 是**裸分解**，
因此这两条对照能回答「收益来自编排还是仅仅来自把问题拆开」。

**产物与其它运行器同构**（字段名不能改——S4 打分器依赖它们）。

用法（单行）::

    python -m miniagent.runners.run_decomp --config B2 --track A --eval-set eval_task1_testlike \
        --split dev --seed 20261101 --concurrency 16 --fresh --out runs/B2_A_task1_dev_s20261101
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any

from miniagent.agents.loop import extract_json_object
from miniagent.agents.roles import TaskSpec, load_role_prompt
from miniagent.agents.supervisor import _instruction as section_instruction
from miniagent.agents.supervisor import section_item
from miniagent.runners._evalset import agent_items, load_eval_set, split_sizes
from miniagent.runners.resolved_config import build_resolved_config, sha256_text
from miniagent.runners.run_baseline import build_client
from miniagent.segments import ROLE_SECTIONS, validate_segment

TASK1_ROLES = ("solver_words", "solver_sents", "solver_emotion")
SECTION_KEYS = {
    "solver_words": "ans_qa_words",
    "solver_sents": "ans_qa_sents",
    "solver_emotion": "choose_id",
}


def _prompt_for(role: str, item: dict[str, Any], feedback: str) -> list[dict[str, Any]]:
    section = ROLE_SECTIONS[role]
    task = TaskSpec(
        task_id=f"{item.get('idx')}:{role}",
        task_kind="task1",
        item=section_item(item, section),
        instruction=section_instruction(section, feedback),
        extra={"role": role, "section": section},
    )
    return [
        {"role": "system", "content": load_role_prompt(role)},
        {
            "role": "user",
            "content": task.render()
            + f"\n\n只输出一个 JSON 对象，键为 {section}；不要输出其它文字。",
        },
    ]


async def _run_section(
    client: Any,
    *,
    role: str,
    item: dict[str, Any],
    max_tokens: int,
    validate: bool,
    max_validator_retries: int,
    acc: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """跑一段；返回 ``(该段的值, termination)``。"""
    section = ROLE_SECTIONS[role]
    feedback = ""
    termination = "ok"
    value: dict[str, Any] | str = {} if section.startswith("ans_qa") else ""
    for attempt in range(max_validator_retries + 1):
        messages = _prompt_for(role, item, feedback)
        try:
            res = await client.complete(messages, temperature=0.2, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001
            acc["failures"].append({"level": role, "error": str(exc)[:200]})
            return value, "llm_error"
        acc["llm_calls"] += 1
        u = res.usage
        acc["prompt_tokens"] += u.prompt_tokens
        acc["completion_tokens"] += u.completion_tokens
        acc["cached_tokens"] += u.cached_tokens
        acc["cost_usd"] += u.cost_usd
        acc["latency_ms"] += res.latency_ms
        acc["retries"] += res.retries
        if res.finish_reason == "length":
            acc["truncated_calls"] += 1

        parsed = extract_json_object(res.content or "") or {}
        record = {section: parsed.get(section)}
        if not validate:
            raw = record[section]
            if section.startswith("ans_qa"):
                value = raw if isinstance(raw, dict) else {}
            else:
                value = str(raw or "")
            return value, "ok"

        violations = validate_segment(record, role=role, item=item, task_kind="task1")
        if not violations:
            raw = record[section]
            value = raw if isinstance(raw, dict) else str(raw or "")
            return value, "ok"

        feedback = "\n".join(f"- {v}" for v in violations)
        acc["failures"].append({"level": role, "attempt": attempt + 1, "violations": violations[:5]})
        if attempt >= max_validator_retries:
            termination = "validator_exhausted"
            raw = record[section]
            value = raw if isinstance(raw, dict) else str(raw or "")
    return value, termination


def compliance_note(track: str) -> str:
    """按轨写 ``summary.json`` 的 ``compliance`` 字段（B 轨自曝闭源 / 不作为竞赛提交）。

    文案与已补修的 B2 / B3 副轨 summary **逐字一致**（含模型名）。
    """
    if str(track).upper() == "A":
        return "主轨合规：开源 Qwen2.5-7B-Instruct（≤10B），无查询时检索，无向量库"
    return "副轨：闭源 DeepSeek（deepseek-v4-pro），不作为竞赛提交；不得与 A 轨数字混比"


async def main_async(args: argparse.Namespace) -> int:
    raw = load_eval_set(args.eval_set, split=args.split)
    task = raw["task"]
    if task != "task1":
        raise SystemExit("[run_decomp] B2/B3 只用于 task1（三段分解）")
    items = agent_items(raw)
    if args.limit:
        items = items[: args.limit]

    validate = args.config == "B3"
    out = Path(args.out)
    if args.fresh and out.exists():
        shutil.rmtree(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "items").mkdir(parents=True, exist_ok=True)

    client, sampling = build_client(args.track, args.seed, args.concurrency, args.model)
    resolved = build_resolved_config(
        config_id=args.config,
        track=args.track,
        framework="none",
        task=task,
        eval_set=raw["eval_set"],
        split=args.split or "all",
        seeds=[args.seed] if args.seed is not None else [],
        sampling=sampling,
        system_prompt_sha256={
            role: sha256_text(load_role_prompt(role)) for role in TASK1_ROLES
        },
        extra={
            "decomposition": "three_sections",
            "tools": False,
            "validation": validate,
            "max_validator_retries": int(args.max_validator_retries) if validate else 0,
        },
    )
    resolved["n_items"] = len(items)
    resolved["limit"] = args.limit
    (out / "config.json").write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    todo = [
        it
        for it in items
        if not (
            args.resume
            and (out / "records" / f"{it['idx']}.json").exists()
            and (out / "items" / f"{it['idx']}.json").exists()
        )
    ]
    print(f"[run_decomp] {args.config}：共 {len(items)} 条，待跑 {len(todo)} 条")

    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    done = 0

    async def one(it: dict[str, Any]) -> None:
        nonlocal done
        acc = {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0,
            "retries": 0,
            "truncated_calls": 0,
            "failures": [],
        }
        record: dict[str, Any] = {"idx": it.get("idx"), "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": ""}
        terminations: list[str] = []
        async with sem:
            for role in TASK1_ROLES:
                value, term = await _run_section(
                    client,
                    role=role,
                    item=it,
                    max_tokens=int(sampling["max_tokens"]),
                    validate=validate,
                    max_validator_retries=int(args.max_validator_retries),
                    acc=acc,
                )
                record[SECTION_KEYS[role]] = value
                terminations.append(term)
        has_content = (
            bool(record["choose_id"])
            or any(str(v).strip() for v in record["ans_qa_words"].values())
            or any(str(v).strip() for v in record["ans_qa_sents"].values())
        )
        meta = {
            "idx": it["idx"],
            "termination": "ok" if has_content and all(t == "ok" for t in terminations) else (
                "validator_exhausted" if "validator_exhausted" in terminations else
                ("llm_error" if "llm_error" in terminations else "empty_record")
            ),
            "llm_calls": acc["llm_calls"],
            "tool_calls": 0,
            "prompt_tokens": acc["prompt_tokens"],
            "completion_tokens": acc["completion_tokens"],
            "cached_tokens": acc["cached_tokens"],
            "cost_usd": round(acc["cost_usd"], 8),
            "latency_ms": acc["latency_ms"],
            "retries": acc["retries"],
            "truncated_calls": acc["truncated_calls"],
            "parse_ok": has_content,
            "finish_reason": "",
            "degraded": not has_content,
            "failures": acc["failures"],
        }
        (out / "records" / f"{it['idx']}.json").write_text(
            json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / "items" / f"{it['idx']}.json").write_text(
            json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"[run_decomp] 进度 {done}/{len(todo)}")

    started = time.monotonic()
    await asyncio.gather(*(one(it) for it in todo))
    wall = time.monotonic() - started
    await client.aclose()

    records: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    for it in items:
        rec_p = out / "records" / f"{it['idx']}.json"
        itm_p = out / "items" / f"{it['idx']}.json"
        if rec_p.exists() and itm_p.exists():
            records.append(json.loads(rec_p.read_text(encoding="utf-8")))
            metas.append(json.loads(itm_p.read_text(encoding="utf-8")))
    records.sort(key=lambda r: r.get("idx", 0))
    metas.sort(key=lambda m: m.get("idx", 0))

    preds = {"task1": [], "task2": []}
    preds[task] = records
    (out / "predictions.json").write_text(
        json.dumps(preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (out / "items.jsonl").open("w", encoding="utf-8") as fh:
        for m in metas:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")

    term: dict[str, int] = {}
    for m in metas:
        term[m["termination"]] = term.get(m["termination"], 0) + 1
    summary = {
        "run_id": out.name,
        "config_sha256": resolved["config_sha256"],
        "config_id": args.config,
        "track": args.track,
        "task": task,
        "eval_set": raw["eval_set"],
        "split": args.split or "all",
        "split_sizes": split_sizes(raw),
        "n_items": len(metas),
        "wall_seconds": round(wall, 2),
        "llm_calls_total": sum(int(m["llm_calls"]) for m in metas),
        "llm_calls_mean": round(sum(int(m["llm_calls"]) for m in metas) / max(len(metas), 1), 3),
        "prompt_tokens": sum(int(m["prompt_tokens"]) for m in metas),
        "completion_tokens": sum(int(m["completion_tokens"]) for m in metas),
        "cached_tokens": sum(int(m["cached_tokens"]) for m in metas),
        "cost_usd": round(sum(float(m["cost_usd"]) for m in metas), 6),
        "termination_counts": term,
        "compliance": compliance_note(args.track),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[run_decomp] 完成 {len(metas)} 条，平均调用 {summary['llm_calls_mean']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="B2/B3：三段分解（无工具；B3 加确定性校验与重试）")
    ap.add_argument("--config", required=True, choices=["B2", "B3"])
    ap.add_argument("--track", default="A")
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-validator-retries", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
