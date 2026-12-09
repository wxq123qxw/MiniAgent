"""``budget_probe``：让模型自我节制（方案 §7.5）。

直接返回 ``ctx.budget.snapshot()``（``miniagent.types.Budget`` 的只读快照），
模型据此决定是否还要继续调工具。默认关闭（见 ``configs/toolsets/*.json`` 的
``VARIANT_BUDGET_PROBE``）。

**不返回任何凭证**：快照里只有剩余次数 / token / 费用 / 用时。
"""
from __future__ import annotations

from typing import Any

__all__ = ["budget_probe"]


def budget_probe(*, ctx: Any = None) -> dict[str, Any]:
    """返回当前 item 的预算快照。"""
    budget = getattr(ctx, "budget", None)
    if budget is None:
        return {
            "llm_calls_left": 0,
            "tool_calls_left": 0,
            "tokens_left": 0,
            "cost_left": 0.0,
            "elapsed_s": 0.0,
            "usage_ratio": 0.0,
        }
    return dict(budget.snapshot())
