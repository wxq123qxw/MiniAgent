"""运行配置解析与 ``config_sha256``（方案 §20.1 / §8.3）。

**两套框架必须共用本模块**。MiniAgent 与 LangGraph 对同一逻辑配置必须构造出
**完全相同**的哈希载荷，否则 ``config_sha256`` 会因为实现细节（多一个键、把 extra
拍平、把运行规模算进去）而不同——冻结白名单与「两侧只差 framework」这条公平性断言
都会失效（审计 P1-3）。

哈希载荷**严格**是下面这 14 个键（13 个契约键 + ``extra``）：

    config_id, track, framework, task, eval_set, split, seeds,
    toolset_sha256, tools_sha256_by_role, system_prompt_sha256,
    sampling, max_llm_calls, tool_choice, extra

运行规模（``n_items`` / ``limit``）**不属于**配置身份，不得进哈希：
同一个配置跑 5 条和跑全量必须得到同一个 ``config_sha256``。

注意 ``framework`` 在载荷里，所以 MiniAgent 与 LangGraph 的哈希**按设计就不相等**；
S3 能主张的是「两侧载荷**只差 framework**」，这需要共用本构造器才能证明。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

#: 方案 §20.1 的 config_hash_definition 键集（顺序无关，canonical_json 会排序）
REQUIRED_KEYS: tuple[str, ...] = (
    "config_id",
    "track",
    "framework",
    "task",
    "eval_set",
    "split",
    "seeds",
    "toolset_sha256",
    "tools_sha256_by_role",
    "system_prompt_sha256",
    "sampling",
    "max_llm_calls",
    "tool_choice",
    "extra",
)

#: 明确禁止进哈希的键（运行规模 / 产物路径 / 时间戳等）
FORBIDDEN_KEYS: tuple[str, ...] = (
    "n_items",
    "limit",
    "out",
    "run_id",
    "wall_seconds",
    "started_at",
    "concurrency",
)


def canonical_json(obj: Any) -> str:
    """规范化 JSON：sort_keys + 紧凑分隔符 + 不转义中文（与方案 §20.1 一致）。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_payload_keys(payload: dict[str, Any]) -> None:
    """载荷键集必须恰好是 REQUIRED_KEYS，且不得含 FORBIDDEN_KEYS。"""
    keys = set(payload)
    missing = sorted(set(REQUIRED_KEYS) - keys)
    extra = sorted(keys - set(REQUIRED_KEYS))
    forbidden = sorted(keys & set(FORBIDDEN_KEYS))
    if missing or extra or forbidden:
        raise ValueError(
            f"config 哈希载荷键集不合法：missing={missing} unexpected={extra} forbidden={forbidden}。"
            f"必须恰好是 {list(REQUIRED_KEYS)}"
        )


def build_resolved_config(
    *,
    config_id: str,
    track: str,
    framework: str,
    task: str,
    eval_set: str,
    split: str,
    seeds: list[int],
    sampling: dict[str, Any],
    toolset_sha256: str | None = None,
    tools_sha256_by_role: dict[str, str] | None = None,
    system_prompt_sha256: dict[str, str] | None = None,
    max_llm_calls: int | None = None,
    tool_choice: Any = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 resolved config 并计算 ``config_sha256``。

    返回值 = 载荷 + ``config_sha256``；调用方可以再往返回值里加**不进哈希**的运行期字段
    （如 ``n_items`` / ``limit``），但不得加进载荷本身。
    """
    payload: dict[str, Any] = {
        "config_id": config_id,
        "track": track,
        "framework": framework,
        "task": task,
        "eval_set": eval_set,
        "split": split,
        "seeds": list(seeds),
        "toolset_sha256": toolset_sha256,
        "tools_sha256_by_role": dict(tools_sha256_by_role or {}),
        "system_prompt_sha256": dict(system_prompt_sha256 or {}),
        "sampling": dict(sampling),
        "max_llm_calls": max_llm_calls,
        "tool_choice": tool_choice,
        "extra": dict(extra or {}),
    }
    assert_payload_keys(payload)
    out = dict(payload)
    out["config_sha256"] = sha256_text(canonical_json(payload))
    return out
