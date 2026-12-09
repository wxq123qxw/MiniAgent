"""S2 verifier 第 1 轮发现的回归测试（1 条 P1 + 4 条 P2）。

每条测试都对应 `docs/门禁记录.md` 里 S2 复核表的一行；修代码时先跑这个文件。
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from miniagent.agents.budget import BudgetGuard
from miniagent.agents.roles import TaskSpec
from miniagent.agents.supervisor import (
    Supervisor,
    effective_max_tokens,
    effective_run_limit,
)
from miniagent.graph import StateGraph
from miniagent.memory import ContextManager, Memory
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.registry import ToolRegistry
from miniagent.types import Budget

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"


# ---------------------------------------------------------------- graph：P1
def test_sync_node_with_timeout_returns_result() -> None:
    """P1 回归：同步节点 + timeout 必须真的跑完并合并，不能把未 await 的协程漏出去。"""
    g = StateGraph()
    g.add_node("a", lambda s: {"x": 1}, timeout=2.0)
    g.set_entry_point("a")
    out = g.compile().run({})
    assert out.status == "completed"
    assert out.state["x"] == 1


def test_sync_node_timeout_ends_with_error_instead_of_raising() -> None:
    """P1 回归：同步节点超时 → 图以 ``error`` 结束，异常不得穿透 ``run``（§7.12）。"""

    def slow(state: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.5)
        return {"x": 1}

    g = StateGraph()
    g.add_node("a", slow, timeout=0.05)
    g.set_entry_point("a")
    out = g.compile().run({})
    assert out.status == "error"
    assert "超时" in (out.error or "")


def test_async_node_timeout_ends_with_error() -> None:
    async def slow(state: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.5)
        return {"x": 1}

    g = StateGraph()
    g.add_node("a", slow, timeout=0.05)
    g.set_entry_point("a")
    out = asyncio.run(g.compile().arun({}))
    assert out.status == "error"


def test_merge_failure_rolls_back_and_ends_with_error() -> None:
    """P1 回归：合并阶段（reducer）抛错必须回滚 + error 结束，不能穿透图。"""

    def boom(old: Any, new: Any) -> Any:
        raise RuntimeError("reducer boom")

    g = StateGraph()
    g.add_node("a", lambda s: {"x": 1})
    g.add_reducer("x", boom)
    g.set_entry_point("a")
    out = g.compile().run({"x": 0})
    assert out.status == "error"
    assert "reducer boom" in (out.error or "")
    assert out.state["x"] == 0  # super-step 回滚


# ---------------------------------------------------------------- memory：P2
def test_precheck_never_drops_the_current_turn() -> None:
    """§7.9 优先级 2：当前轮工具结果不可裁——预算再紧也要保留最后一轮。"""
    mem = Memory(roles=("solver_words",))
    mem.record(
        "solver_words",
        [
            {"role": "assistant", "content": "a1"},
            {"role": "tool", "tool_call_id": "c1", "name": "t", "content": "r1"},
            {"role": "assistant", "content": "a2"},
            {"role": "tool", "tool_call_id": "c2", "name": "t", "content": "r2"},
        ],
    )
    task = TaskSpec(
        task_id="t",
        item={"idx": 0},
        instruction="go",
        extra={"role": "solver_words"},
    )
    ctx = ContextManager(max_turns=4, max_prompt_tokens=1)  # 极小预算 → 必然触发预检
    messages = ctx.build(system="S", memory=mem, task=task, tools=[])

    assert messages[0]["role"] == "system"
    assert any(m.get("content") == "r2" for m in messages), "当前轮的工具结果被裁掉了"


# ---------------------------------------------------------------- supervisor：P2
def test_force_submit_level_caps_run_to_one_remaining_call() -> None:
    """§7.11 阶梯第 3 级「强制 submit_answer」：把本次 run 压到只剩 1 次调用。"""
    b = Budget(max_prompt_tokens=100)
    b.prompt_tokens = 92  # 使用率 0.92 → 已进入 force_submit 级
    b.llm_calls = 3
    guard = BudgetGuard(b)
    assert guard.should_force_submit() is True
    assert effective_run_limit(guard=guard, budget=b, role_cap=12) == 4

    calm = Budget(max_prompt_tokens=100)
    calm.prompt_tokens = 10
    assert effective_run_limit(guard=BudgetGuard(calm), budget=calm, role_cap=12) == 12


def test_tighten_max_tokens_does_not_compound() -> None:
    """P2 回归：收紧 max_tokens 必须以**原始上限**为基数，不能拿已压低值再折半。"""
    b = Budget(max_prompt_tokens=100)
    b.prompt_tokens = 86  # 使用率 0.86 → tighten 级
    guard = BudgetGuard(b)
    first = effective_max_tokens(guard=guard, base=512)
    second = effective_max_tokens(guard=guard, base=512)
    assert first == second
    assert first < 512


class _Span:
    def __init__(self, node: str) -> None:
        self.node = node
        self.attrs: dict[str, Any] = {}
        self.error: tuple[str, str] | None = None
        self.status: str = ""

    def set_attributes(self, **kw: Any) -> None:
        self.attrs.update(kw)

    def set_error(self, type_: str, message: str) -> None:
        self.error = (type_, message)


class _Trace:
    def __init__(self) -> None:
        self.spans: list[_Span] = []

    def node_span(self, *, node: str, parent_span_id: str | None = None) -> _Span:
        span = _Span(node)
        self.spans.append(span)
        return span

    def end_span(self, span: _Span, *, status: str = "ok") -> None:
        span.status = status


def test_node_span_records_degrade_level() -> None:
    """§7.11「每次降级写 span」：node span 必须带 ``miniagent.degrade_level``。"""
    registry = ToolRegistry(toolset_path=CONFIGS / "toolsets" / "task1_trackA.json")
    register_builtin_tools(registry, task="task1")
    trace = _Trace()
    sup = Supervisor(
        llm=None,
        registry=registry,
        toolset_id="task1_trackA",
        task_kind="task1",
        trace=trace,
    )
    b = Budget(max_prompt_tokens=100)
    b.prompt_tokens = 85  # 使用率 0.85 → 至少 warn/tighten 级
    wrapped = sup._span("planner", lambda s: {"ok": True}, BudgetGuard(b))
    asyncio.run(wrapped({}))

    assert trace.spans, "没有产生 node span"
    span = trace.spans[-1]
    assert span.node == "planner"
    assert span.attrs.get("miniagent.degrade_level", 0) >= 1
    assert "miniagent.degrade_step" in span.attrs
