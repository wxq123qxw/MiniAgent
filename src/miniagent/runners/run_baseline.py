"""B0 / B1 基线运行器（无工具、无 agent、无校验重试循环）。

B0 = 官方 prompt **逐字节**（`prompt_lib` 的 `style="baseline"`），无 few-shot；
B1 = B0 + P1 冻结的 5 条 task1 few-shot 范例（`vendor/p1/configs/fewshot_task1.json`）。

**关于「单次直答」的口径（重要）**：P1 的零样本基线并不是「只发一次 HTTP 请求」，
而是「一次主调用 + 字段级补齐」：主调用 temperature=0.2 / max_tokens=520，
若 `choose_id` 缺失则用 temperature=0.0 / max_tokens=16 追问一次，
若某个词/句仍为空则分别用 max_tokens=128 / 256 追问一次（`vendor/p1/src/infer.py`）。
S0 验收要求 B0 复现 P1 的 dev-31 Task1 0.5668，因此默认 `--repair p1` 复刻这条阶梯，
并把**实际 LLM 调用次数**如实记进 `items.jsonl`（B0 也会花调用，不是「1 次」）。
`--repair none` 给出纯单次调用变体，仅作诊断，不进主矩阵。

task2 的 B1 与 B0 等价：P1 的 `configs/fewshot_task2.json` 缺失，`load_fewshot_task2()` 恒返回 []。

产物（评测器依赖，方案 §7.10 / §11.4）：
    runs/<id>/config.json  predictions.json  items.jsonl  summary.json  records/  items/
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# --- vendor P1：只在本模块插入 sys.path，避免全局名字污染（tests/conftest.py 故意不做这件事）
# 同时禁止在 vendor 里写 .pyc：vendor 必须保持逐字节干净（scripts/verify_vendor.py 会校验）
sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[3]  # src/miniagent/runners/x.py → 项目根
_P1_SRC = _ROOT / "vendor" / "p1" / "src"
if str(_P1_SRC) not in sys.path:
    sys.path.insert(0, str(_P1_SRC))

# vendor 副作用护栏（mkdir 重定向 + 禁写 .pyc）：P1 的 common.py 在模块级无条件 mkdir 七个目录，
# 少了这层护栏，import 一次就在 vendor/p1 下留下空目录（S1 审计已查出 logs/reports/runs 三处残留）。
from miniagent.vendor_guard import vendor_import_guard  # noqa: E402

with vendor_import_guard():
    from common import extract_json_object  # noqa: E402
    from prompt_lib import (  # noqa: E402
        OFFICIAL_SYSTEM_PROMPT,
        TASK2_SYSTEM_PROMPT,
        build_task1_messages,
        build_task2_messages,
        load_fewshot_task1,
        load_fewshot_task2,
    )

from miniagent.llm.client import LLMClient, backend_from_tracks  # noqa: E402
from miniagent.runners._evalset import (  # noqa: E402
    agent_items,
    load_eval_set,
    load_eval_set_meta,
    make_guard,
    split_sizes,
)
from miniagent.runners.resolved_config import (  # noqa: E402
    build_resolved_config,
    canonical_json,
    sha256_text,
)
from miniagent.types import Budget  # noqa: E402

LETTERS = ("A", "B", "C", "D")


def _baseline_budget() -> Budget:
    """基线专用的「不降级」预算。

    `LLMClient.complete` 在 `budget.should_warn()` 时会把 max_tokens 压到
    `backend.warn_max_tokens`（256）。B0 主调用用的是 520，若整个 run 共用一个
    默认 Budget，第 10 次调用起就会静默换口径，S4 的 B0 就不可比了。
    基线不做预算降级，因此把五个维度都放到实际不可能触发的量级。
    """
    return Budget(
        max_llm_calls=10**9,
        max_tool_calls=10**9,
        max_prompt_tokens=10**12,
        max_cost_usd=1e9,
        max_wall_seconds=10**9,
    )


def sampling_for_track(track: str, seed: int | None) -> dict[str, Any]:
    """该轨的采样配置（**哈希口径的唯一实现**）。

    ``build_client`` 与 ``scripts/freeze_configs.py`` 共用它，保证白名单里的
    ``config_sha256`` 与运行器实跑逐字节一致。
    """
    if track == "A":
        return {"temperature": 0.2, "max_tokens": 520, "seed": seed, "thinking": "n/a"}
    if track == "B":
        # DeepSeek API 无 seed 参数；按契约不传（§6.4 改为 3 次重复并在报告注明）。
        return {"temperature": 0.0, "max_tokens": 1024, "seed": None, "thinking": "disabled"}
    raise SystemExit(f"[run_baseline] 未知 track={track!r}（只支持 A / B）")


def build_client(
    track: str, seed: int | None, concurrency: int, model: str | None
) -> tuple[LLMClient, dict[str, Any]]:
    """返回 (客户端, 采样配置)。两轨的差异必须显式记录在 config.json 里。

    迁移说明（`minimal.MinimalChat` → `llm.client.LLMClient`）：请求体逐字段一致
    （model / messages / max_tokens / temperature / seed；基线不带 tools；
    DeepSeek 显式 `thinking.disabled`），价格表与原 `deepseek_price` 相同。
    差异只有三处，均在下面显式处理：并发取 CLI 值（覆盖 backend 默认）、
    预算不降级、重试次数改用 `n_retries` 差分记账。
    """
    if track not in ("A", "B"):
        raise SystemExit(f"[run_baseline] 未知 track={track!r}（只支持 A / B）")
    backend = backend_from_tracks(track, model)
    backend.concurrency = concurrency
    sampling = sampling_for_track(track, seed)
    if track == "A":
        client = LLMClient(backend, budget=_baseline_budget(), seed=seed)
        return client, sampling
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("[run_baseline] 缺少环境变量 DEEPSEEK_API_KEY（凭证只能走环境变量）")
    client = LLMClient(backend, budget=_baseline_budget(), seed=None)
    return client, sampling


def baseline_system_prefix(task: str, *, fewshot: bool) -> str:
    """基线的静态前缀（system 消息 + B1 的 few-shot 范例），用于口径追溯。"""
    prefix = TASK2_SYSTEM_PROMPT if task == "task2" else OFFICIAL_SYSTEM_PROMPT
    if fewshot and task == "task1":
        for ex in load_fewshot_task1():
            prefix += "\n" + ex["user"] + "\n" + ex["assistant"]
    return prefix


def baseline_resolved_config(
    *,
    config_id: str,
    track: str,
    task: str,
    eval_set: str,
    split: str | None,
    seed: int | None,
    sampling: dict[str, Any],
    repair: str,
) -> dict[str, Any]:
    """构造 B0/B1 的 resolved config（**哈希口径的唯一实现**）。

    哈希载荷由共享构造器生成（方案 §20.1 / 审计 P1-3）：两套框架必须共用同一个
    构造器，否则 config_sha256 会因实现细节不同而不同，冻结白名单与公平性断言失效。
    n_items / limit 是运行规模，不属于配置身份，**不进哈希**。
    """
    fewshot = config_id == "B1"
    return build_resolved_config(
        config_id=config_id,
        track=track,
        framework="none",
        task=task,
        eval_set=eval_set,
        split=split or "all",
        seeds=[int(seed)] if seed is not None else [],
        sampling=sampling,
        system_prompt_sha256={"baseline": sha256_text(baseline_system_prefix(task, fewshot=fewshot))},
        extra={
            "repair": repair,
            "prompt_mode": "fewshot" if fewshot else "zero_shot",
        },
    )


# ---------------------------------------------------------------- P1 字段级补齐
async def _ask_choice(client: LLMClient, item: dict[str, Any], acc: dict[str, Any]) -> str:
    payload = {"title": item.get("title", ""), "content": item.get("content", ""), "choose": item.get("choose", {})}
    msgs = [
        {"role": "system", "content": OFFICIAL_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "判断下面这首诗表达的情感，最符合的选项是哪一个？只输出 A、B、C 或 D 一个字母。\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]
    try:
        res = await client.complete(msgs, temperature=0.0, max_tokens=16)
    except Exception as exc:  # noqa: BLE001
        acc["failures"].append({"level": "ask_choice", "error": str(exc)[:200]})
        return ""
    _accumulate(acc, res)
    for ch in (res.content or "").strip():
        if ch.upper() in LETTERS:
            return ch.upper()
    return ""


async def _ask_word(client: LLMClient, item: dict[str, Any], word: str, acc: dict[str, Any]) -> str:
    payload = {"title": item.get("title", ""), "content": item.get("content", ""), "word": word}
    msgs = [
        {"role": "system", "content": OFFICIAL_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "解释下面古诗中这个词的含义，只输出释义本身，一句话。\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]
    try:
        res = await client.complete(msgs, temperature=0.2, max_tokens=128)
    except Exception as exc:  # noqa: BLE001
        acc["failures"].append({"level": "ask_word", "word": word, "error": str(exc)[:200]})
        return ""
    _accumulate(acc, res)
    out = (res.content or "").strip().split("\n")[0].strip()
    return out.strip('"').strip()


async def _ask_sent(client: LLMClient, item: dict[str, Any], sent: str, acc: dict[str, Any]) -> str:
    payload = {"title": item.get("title", ""), "content": item.get("content", ""), "sent": sent}
    msgs = [
        {"role": "system", "content": OFFICIAL_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "把下面这句古诗翻译成白话文，只输出译文本身。\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]
    try:
        res = await client.complete(msgs, temperature=0.2, max_tokens=256)
    except Exception as exc:  # noqa: BLE001
        acc["failures"].append({"level": "ask_sent", "sent": sent, "error": str(exc)[:200]})
        return ""
    _accumulate(acc, res)
    return (res.content or "").strip().split("\n")[0].strip()


def _accumulate(acc: dict[str, Any], res: Any) -> None:
    u = res.usage
    acc["llm_calls"] += 1
    acc["prompt_tokens"] += u.prompt_tokens
    acc["completion_tokens"] += u.completion_tokens
    acc["cached_tokens"] += u.cached_tokens
    acc["cost_usd"] += u.cost_usd
    acc["latency_ms"] += res.latency_ms
    acc["retries"] += res.retries
    if res.finish_reason == "length":
        acc["truncated_calls"] += 1


def _new_acc() -> dict[str, Any]:
    return {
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


# ---------------------------------------------------------------- task1 / task2
async def fill_task1(
    client: LLMClient,
    item: dict[str, Any],
    *,
    fewshot: bool,
    repair: str,
    max_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    acc = _new_acc()
    exemplars = load_fewshot_task1() if fewshot else None
    messages = build_task1_messages(item, exemplars=exemplars, style="baseline")

    raw = ""
    finish_reason = ""
    try:
        res = await client.complete(messages, temperature=0.2, max_tokens=max_tokens)
        raw = (res.content or "")
        finish_reason = res.finish_reason
        _accumulate(acc, res)
    except Exception as exc:  # noqa: BLE001
        acc["failures"].append({"level": "main", "error": str(exc)[:300]})

    parsed = extract_json_object(raw) or {}
    record: dict[str, Any] = {
        "idx": item.get("idx"),
        "ans_qa_words": {},
        "ans_qa_sents": {},
        "choose_id": "",
    }
    words = parsed.get("ans_qa_words")
    if isinstance(words, dict):
        record["ans_qa_words"] = {k: str(v) for k, v in words.items()}
    sents = parsed.get("ans_qa_sents")
    if isinstance(sents, dict):
        record["ans_qa_sents"] = {k: str(v) for k, v in sents.items()}
    choose = parsed.get("choose_id")
    if isinstance(choose, str) and choose.strip().upper() in LETTERS:
        record["choose_id"] = choose.strip().upper()

    parse_ok = bool(parsed)
    if repair == "p1":
        if not record["choose_id"]:
            sub = await _ask_choice(client, item, acc)
            if sub:
                record["choose_id"] = sub
            else:
                acc["failures"].append({"level": "field_choose_id", "raw": raw[:400]})
        for w in item.get("qa_words", []):
            if not str(record["ans_qa_words"].get(w, "")).strip():
                sub = await _ask_word(client, item, w, acc)
                if sub:
                    record["ans_qa_words"][w] = sub
                else:
                    acc["failures"].append({"level": "field_word", "word": w, "raw": raw[:400]})
        for s in item.get("qa_sents", []):
            if not str(record["ans_qa_sents"].get(s, "")).strip():
                sub = await _ask_sent(client, item, s, acc)
                if sub:
                    record["ans_qa_sents"][s] = sub
                else:
                    acc["failures"].append({"level": "field_sent", "sent": s, "raw": raw[:400]})

    # 只保留被问到的键（与 P1 一致，避免多余键影响提交结构）
    record["ans_qa_words"] = {w: record["ans_qa_words"].get(w, "") for w in item.get("qa_words", [])}
    record["ans_qa_sents"] = {s: record["ans_qa_sents"].get(s, "") for s in item.get("qa_sents", [])}

    acc["parse_ok"] = parse_ok
    acc["finish_reason"] = finish_reason
    acc["has_content"] = bool(record["choose_id"]) or any(
        str(v).strip() for v in record["ans_qa_words"].values()
    ) or any(str(v).strip() for v in record["ans_qa_sents"].values())
    return record, acc


async def fill_task2(
    client: LLMClient, item: dict[str, Any], *, max_tokens: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    acc = _new_acc()
    messages = build_task2_messages(item, exemplars=load_fewshot_task2(), with_lexicon=False)
    raw = ""
    finish_reason = ""
    try:
        res = await client.complete(messages, temperature=0.2, max_tokens=max_tokens)
        raw = (res.content or "")
        finish_reason = res.finish_reason
        _accumulate(acc, res)
    except Exception as exc:  # noqa: BLE001
        acc["failures"].append({"level": "main", "error": str(exc)[:300]})

    parsed = extract_json_object(raw) or {}
    flag = parsed.get("flag")
    if flag not in (0, 1):
        m = raw.strip()
        if "0" in m and "1" not in m:
            flag = 0
        elif "1" in m:
            flag = 1
        else:
            flag = 0
            acc["failures"].append({"level": "flag_parse", "raw": raw[:400]})
    answer = str(parsed.get("answer", "") or "")
    if not answer.strip():
        answer = raw.strip() if flag == 1 and "{" not in raw else ""

    acc["parse_ok"] = bool(parsed)
    acc["finish_reason"] = finish_reason
    acc["has_content"] = bool(answer.strip()) or flag == 0
    return {"idx": item.get("idx"), "flag": int(flag), "answer": answer}, acc


# ---------------------------------------------------------------- 主流程
def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def main_async(args: argparse.Namespace) -> int:
    # 先读**只读元信息**（拿 task / eval_set 名），再算 config_sha256，
    # 最后才带 guard 去读记录——locked 守卫靠 config_sha256 放行，顺序不能反。
    meta = load_eval_set_meta(args.eval_set)
    task = str(meta["task"])
    # B1 = B0 + P1 冻结的 task1 few-shot 范例；fill_task1 需要这个开关。
    # （重构把前缀拼装搬进 baseline_resolved_config 时漏掉了它，导致 B0/B1 的 task1 全崩。）
    fewshot = args.config == "B1"
    if args.task and args.task != task:
        raise SystemExit(f"[run_baseline] --task={args.task} 与评测集 task={task} 不一致")

    # 采样口径与 build_client 完全同源（纯函数，不建 client、不触网）——
    # 这样 locked 守卫的判定发生在任何凭证/网络交互**之前**。
    sampling = sampling_for_track(args.track, args.seed)

    # 哈希载荷由共享构造器生成（方案 §20.1 / 审计 P1-3）：两套框架必须共用同一个
    # 构造器，否则 config_sha256 会因实现细节不同而不同，冻结白名单与公平性断言失效。
    # n_items / limit 是运行规模，不属于配置身份，**不进哈希**。
    resolved = baseline_resolved_config(
        config_id=args.config,
        track=args.track,
        task=task,
        eval_set=str(meta["eval_set"]),
        split=args.split,
        seed=args.seed,
        sampling=sampling,
        repair=args.repair,
    )
    out = Path(args.out)
    guard = make_guard(
        eval_set=str(meta["eval_set"]),
        split=args.split,
        config_sha256=resolved["config_sha256"],
        config_id=args.config,
        track=args.track,
        framework="none",
        run_id=out.name,
        actor="miniagent.runners.run_baseline",
    )

    # 经 gold accessor 读取：会写 gold_access.log，且受 locked 守卫约束
    raw = load_eval_set(args.eval_set, split=args.split, guard=guard)

    client, sampling = build_client(args.track, args.seed, args.concurrency, args.model)
    ids = await client.assert_model_available()
    print(f"[run_baseline] 后端模型可用：{args.track} / {sampling} / 服务端模型 {ids}")

    items = agent_items(raw)  # 已按 split 物化；这里只做「只暴露 agent 可见字段」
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

    todo = []
    for it in items:
        rec_p = out / "records" / f"{it['idx']}.json"
        itm_p = out / "items" / f"{it['idx']}.json"
        if args.resume and rec_p.exists() and itm_p.exists():
            continue
        todo.append(it)
    print(f"[run_baseline] 共 {len(items)} 条，待跑 {len(todo)} 条（resume={args.resume}）")

    sem = asyncio.Semaphore(args.concurrency)
    done = 0

    async def one(it: dict[str, Any]) -> None:
        nonlocal done
        async with sem:
            if task == "task1":
                rec, acc = await fill_task1(
                    client, it, fewshot=fewshot, repair=args.repair, max_tokens=sampling["max_tokens"]
                )
            else:
                rec, acc = await fill_task2(client, it, max_tokens=sampling["max_tokens"])
        # 只在终态写 shard（P1 踩坑 #3：失败轮写空 shard 会让续跑复用假结果）
        (out / "records" / f"{it['idx']}.json").write_text(
            json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        item_meta = {
            "idx": it["idx"],
            "termination": "ok" if acc["has_content"] else "empty_record",
            "llm_calls": acc["llm_calls"],
            "tool_calls": 0,
            "prompt_tokens": acc["prompt_tokens"],
            "completion_tokens": acc["completion_tokens"],
            "cached_tokens": acc["cached_tokens"],
            "cost_usd": round(acc["cost_usd"], 8),
            "latency_ms": acc["latency_ms"],
            "retries": acc["retries"],
            "truncated_calls": acc["truncated_calls"],
            "parse_ok": acc["parse_ok"],
            "finish_reason": acc["finish_reason"],
            "degraded": not acc["has_content"],
            "failures": acc["failures"],
        }
        (out / "items" / f"{it['idx']}.json").write_text(
            json.dumps(item_meta, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"[run_baseline] 进度 {done}/{len(todo)}")

    started = time.monotonic()
    await asyncio.gather(*(one(it) for it in todo))
    wall = time.monotonic() - started
    await client.aclose()

    # ---------------------------------------------------------------- 汇总
    records: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    for it in items:
        rec_p = out / "records" / f"{it['idx']}.json"
        itm_p = out / "items" / f"{it['idx']}.json"
        if not (rec_p.exists() and itm_p.exists()):
            continue
        records.append(json.loads(rec_p.read_text(encoding="utf-8")))
        metas.append(json.loads(itm_p.read_text(encoding="utf-8")))
    records.sort(key=lambda r: r.get("idx", 0))
    metas.sort(key=lambda m: m.get("idx", 0))

    preds = {"task1": [], "task2": []}
    preds[task] = records
    (out / "predictions.json").write_text(
        json.dumps(preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (out / "items.jsonl").open("w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    lat = [float(m["latency_ms"]) for m in metas]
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
        "llm_calls_total": sum(m["llm_calls"] for m in metas),
        "llm_calls_mean": round(sum(m["llm_calls"] for m in metas) / max(len(metas), 1), 3),
        "prompt_tokens": sum(m["prompt_tokens"] for m in metas),
        "completion_tokens": sum(m["completion_tokens"] for m in metas),
        "cached_tokens": sum(m["cached_tokens"] for m in metas),
        "cost_usd": round(sum(m["cost_usd"] for m in metas), 6),
        "latency_ms_p50": round(percentile(lat, 0.50), 1),
        "latency_ms_p95": round(percentile(lat, 0.95), 1),
        "retries_total": sum(m["retries"] for m in metas),
        "truncated_calls": sum(m["truncated_calls"] for m in metas),
        "parse_ok_rate": round(sum(1 for m in metas if m["parse_ok"]) / max(len(metas), 1), 4),
        "termination_counts": term,
        "compliance": (
            "主轨合规：开源 Qwen2.5-7B-Instruct（≤10B），无查询时检索，无向量库"
            if args.track == "A"
            else "副轨：闭源 DeepSeek，不作为竞赛提交"
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[run_baseline] 完成：{out}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="B0/B1 基线运行器（无工具、无 agent）")
    ap.add_argument("--track", required=True, choices=["A", "B"])
    ap.add_argument("--config", required=True, choices=["B0", "B1"])
    ap.add_argument("--task", choices=["task1", "task2"], help="可省略，由评测集决定")
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--split", default=None, help="dev / locked / all；省略表示全量")
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--model", default=None, help="覆盖模型名（调试用）")
    ap.add_argument("--repair", choices=["p1", "none"], default="p1", help="p1=复刻 P1 字段级补齐")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fresh", action="store_true", help="清空 out 目录重跑")
    ap.add_argument("--resume", action="store_true", help="跳过已有终态分片的 item")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
