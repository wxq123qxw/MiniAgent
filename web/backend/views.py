"""视图构建：执行树 / 甘特 / 成本瀑布 / item 详情 / 双 run 对比。

全部是**纯读取 + 纯计算**，不写盘、不调用模型。

数据现实提醒（详见 limitations.py）：
- S4 的 run 没有 `spans.jsonl` → 执行树与甘特只能到 **item 级**，
  并且必须在返回体里带 `source` / `note`，让 UI 能如实标注；
- 角色级（solver_words / solver_sents / solver_emotion）明细**磁盘上不存在**，
  成本只能按 run / item / 配置分解。
"""
from __future__ import annotations

from typing import Any

from dataload import DataStore, PanelDataError

__all__ = [
    "build_tree",
    "build_gantt",
    "build_cost",
    "build_item_detail",
    "build_compare",
    "build_items",
]

_TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "cached_tokens")


def _n(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _tokens(row: dict[str, Any]) -> dict[str, int]:
    prompt = _n(row.get("prompt_tokens"))
    completion = _n(row.get("completion_tokens"))
    cached = _n(row.get("cached_tokens"))
    return {
        "prompt": prompt,
        "completion": completion,
        "cached": cached,
        "total": prompt + completion,
    }


def _prediction_summary(record: dict[str, Any] | None) -> dict[str, Any]:
    """预测记录的紧凑摘要（全文走 item 详情接口）。"""
    if not record:
        return {"available": False}
    out: dict[str, Any] = {"available": True, "fields": sorted(k for k in record if k != "idx")}
    if isinstance(record.get("ans_qa_words"), dict):
        out["n_words"] = len(record["ans_qa_words"])
    if isinstance(record.get("ans_qa_sents"), dict):
        out["n_sents"] = len(record["ans_qa_sents"])
    if "choose_id" in record:
        out["choose_id"] = record.get("choose_id")
    if "flag" in record:
        out["flag"] = record.get("flag")
    if isinstance(record.get("answer"), str):
        out["answer_len"] = len(record["answer"])
    return out


# ---------------------------------------------------------------------- items
def build_items(store: DataStore, run_id: str) -> dict[str, Any]:
    info = store.run_info(run_id)
    rows = store.items(run_id)
    scores = store.item_scores(run_id)
    items: list[dict[str, Any]] = []
    for row in rows:
        idx = row.get("idx")
        score = scores.get(idx) if isinstance(idx, int) else None
        items.append(
            {
                "idx": idx,
                "termination": row.get("termination"),
                "degraded": bool(row.get("degraded")),
                "parse_ok": row.get("parse_ok"),
                "finish_reason": row.get("finish_reason"),
                "llm_calls": _n(row.get("llm_calls")),
                "tool_calls": _n(row.get("tool_calls")),
                "tokens": _tokens(row),
                "cost_usd": _f(row.get("cost_usd")),
                "latency_ms": _n(row.get("latency_ms")),
                "retries": _n(row.get("retries")),
                "truncated_calls": _n(row.get("truncated_calls")),
                "failures": row.get("failures") or [],
                "variant": row.get("variant"),
                "score": score,
            }
        )
    return {
        "run_id": run_id,
        "token_usable": info["token_usable"],
        "latency_recorded": info["latency_recorded"],
        "has_scores": bool(scores),
        "n_items": len(items),
        "items": items,
    }


# ---------------------------------------------------------------------- tree
def _item_node(
    store: DataStore,
    run_id: str,
    row: dict[str, Any],
    score: dict[str, Any] | None,
    latency_recorded: bool = True,
) -> dict[str, Any]:
    idx = row.get("idx")
    failures = row.get("failures") or []
    termination = row.get("termination")
    status = "ok"
    if failures or (termination not in (None, "ok")):
        status = "error"
    elif row.get("degraded"):
        status = "warn"
    tokens = _tokens(row)
    children: list[dict[str, Any]] = [
        {
            "id": f"item:{idx}:llm",
            "kind": "llm",
            "label": f"LLM 调用 ×{_n(row.get('llm_calls'))}（item 级聚合）",
            "status": "warn" if _n(row.get("truncated_calls")) else "ok",
            "metrics": {
                "llm_calls": _n(row.get("llm_calls")),
                "tokens": tokens,
                "finish_reason": row.get("finish_reason"),
                "retries": _n(row.get("retries")),
                "truncated_calls": _n(row.get("truncated_calls")),
                "parse_ok": row.get("parse_ok"),
                "cost_usd": _f(row.get("cost_usd")),
            },
            "children": [],
        },
        {
            "id": f"item:{idx}:tool",
            "kind": "tool",
            "label": f"工具调用 ×{_n(row.get('tool_calls'))}（item 级聚合）",
            "status": "ok",
            "metrics": {"tool_calls": _n(row.get("tool_calls"))},
            "children": [],
        },
    ]
    for i, fail in enumerate(failures):
        text = fail.get("error") if isinstance(fail, dict) else str(fail)
        children.append(
            {
                "id": f"item:{idx}:failure:{i}",
                "kind": "failure",
                "label": text or "(空错误)",
                "status": "error",
                "metrics": {"level": (fail or {}).get("level") if isinstance(fail, dict) else None},
                "children": [],
            }
        )
    record = store.record(run_id, idx) if isinstance(idx, int) else None
    children.append(
        {
            "id": f"item:{idx}:prediction",
            "kind": "prediction",
            "label": "预测记录（records/<idx>.json）",
            "status": "ok",
            "metrics": _prediction_summary(record),
            "children": [],
        }
    )
    if score:
        children.append(
            {
                "id": f"item:{idx}:score",
                "kind": "score",
                "label": "item 分（results/metrics_*.json）",
                "status": "ok",
                "metrics": {k: v for k, v in score.items() if k != "idx"},
                "children": [],
            }
        )
    metrics: dict[str, Any] = {
        "idx": idx,
        "termination": termination,
        "degraded": bool(row.get("degraded")),
        "latency_ms": _n(row.get("latency_ms")),
        "latency_recorded": latency_recorded,
        "llm_calls": _n(row.get("llm_calls")),
        "tool_calls": _n(row.get("tool_calls")),
        "tokens": tokens,
        "cost_usd": _f(row.get("cost_usd")),
        "n_failures": len(failures),
    }
    if score:
        for key in ("poem_item", "word_item", "sent_item", "emo_item", "flag_item"):
            if key in score:
                metrics[key] = score[key]
    return {
        "id": f"item:{idx}",
        "kind": "item",
        "label": f"item #{idx}",
        "status": status,
        "metrics": metrics,
        "children": children,
    }


def _span_tree(info: dict[str, Any], spans: list[dict[str, Any]], skipped: int) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    for sp in spans:
        sid = sp.get("span_id")
        if not isinstance(sid, str):
            continue
        nodes[sid] = {
            "id": sid,
            "kind": sp.get("type") or "span",
            "label": sp.get("name") or sid,
            "status": "error" if sp.get("error") or sp.get("status") == "error" else "ok",
            "metrics": {
                "latency_ms": sp.get("latency_ms"),
                "tokens": sp.get("tokens") or {},
                "cost_usd": sp.get("cost_usd"),
                "error": sp.get("error"),
                "attributes": sp.get("attributes") or {},
                "input_ref": sp.get("input_ref"),
                "output_ref": sp.get("output_ref"),
                "input_preview": sp.get("input_preview"),
                "output_preview": sp.get("output_preview"),
            },
            "children": [],
        }
    roots: list[dict[str, Any]] = []
    for sp in spans:
        sid = sp.get("span_id")
        node = nodes.get(sid)
        if node is None:
            continue
        parent = sp.get("parent_span_id")
        if isinstance(parent, str) and parent in nodes:
            nodes[parent]["children"].append(node)
        else:
            roots.append(node)
    return {
        "run_id": info["run_id"],
        "source": "spans.jsonl",
        "spans_available": True,
        "n_spans": len(spans),
        "n_skipped_lines": skipped,
        "note": "真实 span 树（OTel GenAI 命名：chat {model} / execute_tool {tool} / invoke_agent {role}）。",
        "root": {
            "id": f"run:{info['run_id']}",
            "kind": "run",
            "label": info["run_id"],
            "status": "ok",
            "metrics": {
                "n_items": info.get("n_items"),
                "llm_calls_total": info.get("llm_calls_total"),
                "tool_calls_total": info.get("tool_calls_total"),
                "prompt_tokens": info.get("prompt_tokens"),
                "completion_tokens": info.get("completion_tokens"),
                "cached_tokens": info.get("cached_tokens"),
                "cost_usd": info.get("cost_usd"),
            },
            "children": roots,
        },
    }


def build_tree(store: DataStore, run_id: str, idx: int | None = None) -> dict[str, Any]:
    info = store.run_info(run_id)
    spans, skipped = store.spans(run_id)
    if spans:
        return _span_tree(info, spans, skipped)
    rows = store.items(run_id)
    scores = store.item_scores(run_id)
    if idx is not None:
        rows = [r for r in rows if r.get("idx") == idx]
        if not rows:
            raise PanelDataError(f"run {run_id} 没有 item idx={idx}")
    children = [
        _item_node(
            store,
            run_id,
            row,
            scores.get(row.get("idx")) if isinstance(row.get("idx"), int) else None,
            bool(info.get("latency_recorded")),
        )
        for row in rows
    ]
    return {
        "run_id": run_id,
        "source": "items.jsonl",
        "spans_available": False,
        "n_spans": 0,
        "n_skipped_lines": 0,
        "note": (
            "本 run 没有 spans.jsonl（S4 使用 NullTraceWriter）→ 树只能到 item 级；"
            "角色级与单次 LLM / 工具调用明细未落盘。LLM / 工具节点是 item 级**聚合计数**，不是逐次调用。"
        ),
        "root": {
            "id": f"run:{run_id}",
            "kind": "run",
            "label": run_id,
            "status": "ok",
            "metrics": {
                "n_items": info.get("n_items"),
                "llm_calls_total": info.get("llm_calls_total"),
                "tool_calls_total": info.get("tool_calls_total"),
                "prompt_tokens": info.get("prompt_tokens"),
                "completion_tokens": info.get("completion_tokens"),
                "cached_tokens": info.get("cached_tokens"),
                "cost_usd": info.get("cost_usd"),
                "token_usable": info.get("token_usable"),
            },
            "children": children,
        },
    }


# ---------------------------------------------------------------------- gantt
def build_gantt(store: DataStore, run_id: str) -> dict[str, Any]:
    info = store.run_info(run_id)
    spans, _skipped = store.spans(run_id)
    if spans:
        bars = []
        for sp in spans:
            started = sp.get("started_at")
            ended = sp.get("ended_at")
            if not isinstance(started, (int, float)):
                continue
            dur = (ended - started) * 1000 if isinstance(ended, (int, float)) else sp.get("latency_ms")
            bars.append(
                {
                    "id": sp.get("span_id"),
                    "label": sp.get("name") or sp.get("span_id"),
                    "kind": sp.get("type"),
                    "start_ms": 0.0,
                    "abs_start": started,
                    "duration_ms": _f(dur),
                    "recorded": True,
                    "status": "error" if sp.get("error") else "ok",
                    "tokens": sp.get("tokens") or {},
                }
            )
        if bars:
            t0 = min(b["abs_start"] for b in bars)
            for b in bars:
                b["start_ms"] = (b["abs_start"] - t0) * 1000
            bars.sort(key=lambda b: b["start_ms"])
            return {
                "run_id": run_id,
                "mode": "spans",
                "axis": "wall_clock",
                "note": "真实 span 时间轴（相对 run 内最早 span 的偏移）。",
                "bars": bars,
                "summary": {
                    "n_bars": len(bars),
                    "n_recorded": len(bars),
                    "n_unrecorded": 0,
                    "span_ms": max((b["start_ms"] + b["duration_ms"]) for b in bars),
                },
            }
    rows = store.items(run_id)
    bars = []
    cursor = 0.0
    n_unrecorded = 0
    for row in rows:
        dur = _f(row.get("latency_ms"))
        recorded = dur > 0
        if not recorded:
            n_unrecorded += 1
        bars.append(
            {
                "id": f"item:{row.get('idx')}",
                "label": f"item #{row.get('idx')}",
                "kind": "item",
                "idx": row.get("idx"),
                "start_ms": cursor,
                "duration_ms": dur,
                "recorded": recorded,
                "status": "error" if (row.get("failures") or row.get("termination") not in (None, "ok")) else "ok",
                "termination": row.get("termination"),
                "degraded": bool(row.get("degraded")),
                "tokens": _tokens(row),
            }
        )
        cursor += dur
    sum_latency = cursor
    wall = _f(info.get("wall_seconds")) * 1000
    return {
        "run_id": run_id,
        "mode": "items",
        "axis": "synthetic_sequential",
        "note": (
            "本 run 没有 spans.jsonl → 没有单次调用的起止时间。横轴是**按 idx 顺序把 item 耗时首尾相接的合成轴**，"
            "不是真实墙钟（run 是并发执行的）；真实墙钟见 summary.wall_seconds。"
        ),
        "bars": bars,
        "summary": {
            "n_bars": len(bars),
            "n_recorded": len(bars) - n_unrecorded,
            "n_unrecorded": n_unrecorded,
            "sum_latency_ms": sum_latency,
            "wall_seconds": info.get("wall_seconds"),
            # 延迟未记录（LG run 的 latency_ms 全为 0）时不做除法：0/墙钟 会得到误导性的 0.0
            "implied_concurrency": (
                round(sum_latency / wall, 2)
                if wall > 0 and sum_latency > 0 and info.get("latency_recorded")
                else None
            ),
            "latency_recorded": info.get("latency_recorded"),
        },
    }


# ---------------------------------------------------------------------- cost
def build_cost(store: DataStore, run_id: str, top_n: int = 20) -> dict[str, Any]:
    info = store.run_info(run_id)
    rows = store.items(run_id)
    per_item = []
    for row in rows:
        tk = _tokens(row)
        per_item.append(
            {
                "idx": row.get("idx"),
                "tokens": tk,
                "llm_calls": _n(row.get("llm_calls")),
                "tool_calls": _n(row.get("tool_calls")),
                "cost_usd": _f(row.get("cost_usd")),
                "termination": row.get("termination"),
            }
        )
    per_item.sort(key=lambda r: (-r["tokens"]["total"], r["idx"] if isinstance(r["idx"], int) else 0))
    head = per_item[:top_n]
    tail = per_item[top_n:]
    tail_agg = None
    if tail:
        tail_agg = {
            "n_items": len(tail),
            "tokens": {
                "prompt": sum(r["tokens"]["prompt"] for r in tail),
                "completion": sum(r["tokens"]["completion"] for r in tail),
                "cached": sum(r["tokens"]["cached"] for r in tail),
                "total": sum(r["tokens"]["total"] for r in tail),
            },
            "llm_calls": sum(r["llm_calls"] for r in tail),
            "tool_calls": sum(r["tool_calls"] for r in tail),
        }
    # 按配置分解：同一 eval_set + split + track 下的所有 run
    by_config: dict[str, dict[str, Any]] = {}
    for r in store.runs():
        if (r["eval_set"], r["split"], r["track"]) != (info["eval_set"], info["split"], info["track"]):
            continue
        cid = r["config_id"] + (f"({r['variant']})" if r["variant"] else "")
        agg = by_config.setdefault(
            cid,
            {
                "config_id": r["config_id"],
                "variant": r["variant"],
                "framework": r["framework"],
                "n_runs": 0,
                "n_items": 0,
                "prompt": 0,
                "completion": 0,
                "cached": 0,
                "llm_calls": 0,
                "tool_calls": 0,
                "cost_usd": 0.0,
                "token_usable": True,
                "run_ids": [],
            },
        )
        agg["n_runs"] += 1
        agg["n_items"] += _n(r.get("n_items"))
        agg["prompt"] += _n(r.get("prompt_tokens"))
        agg["completion"] += _n(r.get("completion_tokens"))
        agg["cached"] += _n(r.get("cached_tokens"))
        agg["llm_calls"] += _n(r.get("llm_calls_total"))
        agg["tool_calls"] += _n(r.get("tool_calls_total"))
        agg["cost_usd"] += _f(r.get("cost_usd"))
        agg["token_usable"] = agg["token_usable"] and r["token_usable"]
        agg["run_ids"].append(r["run_id"])
    config_rows = []
    for agg in by_config.values():
        n_items = max(agg["n_items"], 1)
        config_rows.append(
            {
                **agg,
                "mean_prompt_per_item": round(agg["prompt"] / n_items, 1),
                "mean_completion_per_item": round(agg["completion"] / n_items, 1),
                "mean_cached_per_item": round(agg["cached"] / n_items, 1),
                "mean_llm_calls_per_item": round(agg["llm_calls"] / n_items, 2),
                "mean_tool_calls_per_item": round(agg["tool_calls"] / n_items, 2),
            }
        )
    config_rows.sort(key=lambda r: (-r["prompt"] - r["completion"], r["config_id"]))
    notes: list[str] = []
    if not info["token_usable"]:
        notes.append("LG2 的 token / 成本数字不可用（旧记账口径，三角累加）；本 run 的 token 分解仅供排查，不作结论。")
    if len({r["framework"] for r in config_rows}) > 1:
        notes.append("按配置分解里同时有 MiniAgent 与 LangGraph → tool_calls 列两侧口径不可比（约 2 倍）。")
    notes.append("角色级分解不可用：磁盘上没有角色级 token / 调用记账。")
    return {
        "run_id": run_id,
        "token_usable": info["token_usable"],
        "notes": notes,
        "run": {
            "prompt": _n(info.get("prompt_tokens")),
            "completion": _n(info.get("completion_tokens")),
            "cached": _n(info.get("cached_tokens")),
            "llm_calls_total": info.get("llm_calls_total"),
            "tool_calls_total": info.get("tool_calls_total"),
            "cost_usd": _f(info.get("cost_usd")),
            "n_items": info.get("n_items"),
        },
        "per_item_top": head,
        "per_item_rest": tail_agg,
        "by_config": config_rows,
        "by_role": {
            "available": False,
            "reason": "runs/**/items.jsonl 没有角色字段；角色级 usage 未落盘。",
        },
    }


# ---------------------------------------------------------------------- item 详情 / 对比
def build_item_detail(store: DataStore, run_id: str, idx: int) -> dict[str, Any]:
    info = store.run_info(run_id)
    rows = [r for r in store.items(run_id) if r.get("idx") == idx]
    if not rows:
        raise PanelDataError(f"run {run_id} 没有 item idx={idx}")
    row = rows[0]
    score = store.item_scores(run_id).get(idx)
    return {
        "run_id": run_id,
        "idx": idx,
        "token_usable": info["token_usable"],
        "latency_recorded": info["latency_recorded"],
        "row": row,
        "tokens": _tokens(row),
        "record": store.record(run_id, idx),
        "score": score,
        "failures": row.get("failures") or [],
    }


_COMPARE_NUMERIC = ("llm_calls", "tool_calls", "prompt_tokens", "completion_tokens", "cached_tokens", "latency_ms")
_COMPARE_SCORE = ("poem_item", "word_item", "sent_item", "emo_item", "flag_item")


def build_compare(store: DataStore, a: str, b: str, idx: int) -> dict[str, Any]:
    da = build_item_detail(store, a, idx)
    db = build_item_detail(store, b, idx)
    ia = store.run_info(a)
    ib = store.run_info(b)
    notes: list[str] = []
    if ia["framework"] != ib["framework"]:
        notes.append("两侧框架不同 → tool_calls 列口径不可比（MiniAgent 取每角色最后一次尝试，LG2 取 item 级累计）。")
    if not ia["token_usable"] or not ib["token_usable"]:
        notes.append("其中一侧是 LG2 → token / 成本数字不可用（记账缺陷修复前的旧口径）。")
    if (ia["eval_set"], ia["split"]) != (ib["eval_set"], ib["split"]):
        notes.append("两侧 eval_set / split 不同 → 分数不可直接比较。")
    if ia["split"] not in ("locked", "all") or ib["split"] not in ("locked", "all"):
        notes.append("至少一侧不是 locked / 官方 125 → 该比较不是主结论。")
    notes.append("item 分是 item 级口径，不能与 P1 锚点（0.5668 / 0.6175）直接比。")
    latency_ok = bool(ia["latency_recorded"]) and bool(ib["latency_recorded"])
    if not latency_ok:
        # 审计 P1-2：LG run 的 latency_ms 记 0（未测量），不能当 0 参与做差
        notes.append(
            "其中一侧延迟未记录（LG run 的 latency_ms 记 0）→ latency_ms 不做差，delta 显示为 —。"
        )
    deltas: dict[str, Any] = {}
    for key in _COMPARE_NUMERIC:
        va, vb = _n(da["row"].get(key)), _n(db["row"].get(key))
        if key == "latency_ms" and not latency_ok:
            deltas[key] = {"a": va, "b": vb, "delta": None, "comparable": False}
            continue
        deltas[key] = {"a": va, "b": vb, "delta": vb - va, "comparable": True}
    for key in _COMPARE_SCORE:
        sa = (da.get("score") or {}).get(key)
        sb = (db.get("score") or {}).get(key)
        if sa is None and sb is None:
            continue
        deltas[key] = {"a": sa, "b": sb, "delta": (sb - sa) if (sa is not None and sb is not None) else None}
    return {
        "idx": idx,
        "a": {"run": ia, "item": da},
        "b": {"run": ib, "item": db},
        "deltas": deltas,
        "notes": notes,
    }
