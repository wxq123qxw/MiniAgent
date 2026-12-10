"""B0N：计算量对齐对照（矩阵 `B0N`，方案 §9）。

与 A2 **相同的 token 预算**做 N 次**单次直答**（每次用不同 seed），然后聚合：

- 情感字母 / task2 ``flag``：**多数投票**（平票取最早出现者）；
- 词 / 句：**按校验器择优**——优先「题面问句键集合完整且释义非空」的候选，
  其次非空键最多者，再次取最早者。

**N 的取值**（矩阵 ``n_rule``）：默认 3；正式跑时取**最接近 A2 平均 LLM 调用次数**的整数
（>3 时向上取整），并在报告注明。N 一旦确定必须写进 ``config.json`` 的 ``extra.n`` 与 manifest。

**为什么需要它**：A2 比 B0 多花调用次数与 token，若只比 A2 vs B0，测到的可能是「算得多」
而不是「编排得好」。B0N 把计算量拉平，是主比较之一（预注册 §6）。

用法（单行）::

    python -m miniagent.runners.run_b0n --track A --eval-set eval_task1_testlike --split dev \
        --n 3 --seed 20261101 --concurrency 16 --fresh --out runs/B0N_A_task1_dev_s20261101
"""
from __future__ import annotations

import argparse
import asyncio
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
from miniagent.runners.resolved_config import build_resolved_config, sha256_text
from miniagent.runners.run_baseline import (
    build_client,
    fill_task1,
    fill_task2,
    sampling_for_track,
)

LETTERS = ("A", "B", "C", "D")


def _vote(values: list[Any]) -> Any:
    """多数投票；平票取最早出现者（确定性）。空输入返回 ``None``。"""
    counts: dict[Any, int] = {}
    order: list[Any] = []
    for v in values:
        if v not in counts:
            counts[v] = 0
            order.append(v)
        counts[v] += 1
    if not order:
        return None
    return max(order, key=lambda v: (counts[v], -order.index(v)))


def _pick_mapping(
    candidates: list[dict[str, Any]], key: str, expected_keys: list[str]
) -> dict[str, str]:
    """按校验器择优：完整 > 非空键多 > 最早。"""
    scored: list[tuple[bool, int, int, dict[str, str]]] = []
    for index, rec in enumerate(candidates):
        raw = rec.get(key)
        mapping = raw if isinstance(raw, dict) else {}
        cleaned = {str(k): str(mapping.get(k, "") or "") for k in expected_keys}
        complete = bool(expected_keys) and all(v.strip() for v in cleaned.values())
        nonempty = sum(1 for v in cleaned.values() if v.strip())
        scored.append((complete, nonempty, index, cleaned))
    scored.sort(key=lambda t: (not t[0], -t[1], t[2]))
    return scored[0][3] if scored else {}


def aggregate_task1(
    candidates: list[dict[str, Any]], item: dict[str, Any]
) -> dict[str, Any]:
    words = _pick_mapping(candidates, "ans_qa_words", [str(x) for x in (item.get("qa_words") or [])])
    sents = _pick_mapping(candidates, "ans_qa_sents", [str(x) for x in (item.get("qa_sents") or [])])
    letters = [str(c.get("choose_id") or "").strip().upper() for c in candidates]
    letters = [x for x in letters if x in LETTERS]
    choose = _vote(letters) if letters else ""
    return {
        "idx": item.get("idx"),
        "ans_qa_words": words,
        "ans_qa_sents": sents,
        "choose_id": choose,
    }


def aggregate_task2(candidates: list[dict[str, Any]], item: dict[str, Any]) -> dict[str, Any]:
    flags = [c.get("flag") for c in candidates if c.get("flag") in (0, 1)]
    flag = _vote(flags) if flags else 0
    answer = ""
    if flag == 1:
        for c in candidates:
            if c.get("flag") != 1:
                continue
            text = str(c.get("answer", "") or "").strip()
            if text:
                answer = text
                break
    return {"idx": item.get("idx"), "flag": int(flag), "answer": answer}


def _merge_meta(accs: list[dict[str, Any]], record: dict[str, Any], task: str) -> dict[str, Any]:
    def total(key: str) -> float:
        return sum(float(a.get(key, 0) or 0) for a in accs)

    has_content = (
        bool(record.get("choose_id"))
        or any(str(v).strip() for v in (record.get("ans_qa_words") or {}).values())
        or any(str(v).strip() for v in (record.get("ans_qa_sents") or {}).values())
        if task == "task1"
        else bool(str(record.get("answer", "")).strip()) or record.get("flag") == 0
    )
    failures: list[Any] = []
    for a in accs:
        failures.extend(a.get("failures") or [])
    return {
        "termination": "ok" if has_content else "empty_record",
        "llm_calls": int(total("llm_calls")),
        "tool_calls": 0,
        "prompt_tokens": int(total("prompt_tokens")),
        "completion_tokens": int(total("completion_tokens")),
        "cached_tokens": int(total("cached_tokens")),
        "cost_usd": round(total("cost_usd"), 8),
        "latency_ms": int(total("latency_ms")),
        "retries": int(total("retries")),
        "truncated_calls": int(total("truncated_calls")),
        "parse_ok": any(bool(a.get("parse_ok")) for a in accs),
        "finish_reason": str(accs[-1].get("finish_reason", "")) if accs else "",
        "degraded": not has_content,
        "failures": failures,
    }


def b0n_resolved_config(
    *,
    track: str,
    task: str,
    eval_set: str,
    split: str | None,
    seed: int | None,
    n: int,
    sampling: dict[str, Any],
) -> dict[str, Any]:
    """构造 B0N 的 resolved config（**哈希口径的唯一实现**）。

    ``sampling`` 必须与 ``build_client(track, seed, ...)`` 返回的采样一致
    （再加 ``n``）——见 :func:`miniagent.runners.run_baseline.sampling_for_track`。
    """
    payload_sampling = dict(sampling)
    payload_sampling["n"] = n
    return build_resolved_config(
        config_id="B0N",
        track=track,
        framework="none",
        task=task,
        eval_set=eval_set,
        split=split or "all",
        seeds=[int(seed) + k for k in range(n)] if seed is not None else [],
        sampling=payload_sampling,
        system_prompt_sha256={"baseline": sha256_text(f"B0N:{task}")},
        extra={"n": n, "prompt_mode": "zero_shot", "repair": "none", "aggregation": "vote+validator"},
    )


def compliance_note(track: str) -> str:
    """按轨写 ``summary.json`` 的 ``compliance`` 字段。

    B 轨必须自曝「闭源 / 不作为竞赛提交 / 不得与 A 轨混比」——副轨产物一旦被误当主轨，
    合规结论就错了。文案与已补修的 B0N 副轨 summary **逐字一致**（含模型名）。
    """
    if str(track).upper() == "A":
        return "主轨合规：开源 Qwen2.5-7B-Instruct（≤10B），无查询时检索，无向量库"
    return "副轨：闭源 DeepSeek（deepseek-v4-pro），不作为竞赛提交；不得与 A 轨数字混比"


async def main_async(args: argparse.Namespace) -> int:
    # 先读**只读元信息**（拿 task / eval_set 名），再算 config_sha256，
    # 最后才带 guard 去读记录——locked 守卫靠 config_sha256 放行，顺序不能反。
    meta = load_eval_set_meta(args.eval_set)
    task = str(meta["task"])

    n = int(args.n)
    if n < 1:
        raise SystemExit("[run_b0n] --n 必须 ≥1")

    # 每次调用用不同 seed（保证 N 次不是同一条采样轨迹）
    clients = []
    sampling: dict[str, Any] = {}
    for k in range(n):
        seed_k = (args.seed + k) if args.seed is not None else None
        client, samp = build_client(args.track, seed_k, args.concurrency, args.model)
        clients.append(client)
        if k == 0:
            sampling = dict(samp)

    resolved = b0n_resolved_config(
        track=args.track,
        task=task,
        eval_set=str(meta["eval_set"]),
        split=args.split,
        seed=args.seed,
        n=n,
        sampling=sampling,
    )
    out = Path(args.out)
    guard = make_guard(
        eval_set=str(meta["eval_set"]),
        split=args.split,
        config_sha256=resolved["config_sha256"],
        config_id="B0N",
        track=args.track,
        framework="none",
        run_id=out.name,
        actor="miniagent.runners.run_b0n",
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

    todo = [
        it
        for it in items
        if not (
            args.resume
            and (out / "records" / f"{it['idx']}.json").exists()
            and (out / "items" / f"{it['idx']}.json").exists()
        )
    ]
    print(f"[run_b0n] 共 {len(items)} 条，待跑 {len(todo)} 条（N={n}，resume={args.resume}）")

    # N 个客户端各有自己的并发闸门；外层再压一层，避免总并发变成 N×concurrency
    sem = asyncio.Semaphore(max(1, int(args.concurrency) // n))
    done = 0

    async def one(it: dict[str, Any]) -> None:
        nonlocal done
        async with sem:
            candidates: list[dict[str, Any]] = []
            accs: list[dict[str, Any]] = []
            for client in clients:
                if task == "task1":
                    rec, acc = await fill_task1(
                        client, it, fewshot=False, repair="none", max_tokens=int(sampling["max_tokens"])
                    )
                else:
                    rec, acc = await fill_task2(client, it, max_tokens=int(sampling["max_tokens"]))
                candidates.append(rec)
                accs.append(acc)
            record = (
                aggregate_task1(candidates, it) if task == "task1" else aggregate_task2(candidates, it)
            )
            meta = {"idx": it["idx"], **_merge_meta(accs, record, task)}
        (out / "records" / f"{it['idx']}.json").write_text(
            json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / "items" / f"{it['idx']}.json").write_text(
            json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"[run_b0n] 进度 {done}/{len(todo)}")

    started = time.monotonic()
    await asyncio.gather(*(one(it) for it in todo))
    wall = time.monotonic() - started
    for client in clients:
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
        "config_id": "B0N",
        "track": args.track,
        "task": task,
        "n": n,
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
    print(f"[run_b0n] 完成：{len(metas)} 条，N={n}，平均调用 {summary['llm_calls_mean']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="B0N：计算量对齐对照（N 次单次直答 + 投票/择优）")
    ap.add_argument("--track", default="A")
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
