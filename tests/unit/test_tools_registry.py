"""``ToolRegistry`` 的单元测试（方案 §14 单元层第 ①②③ 项）。

覆盖：

- ① 工具不存在 / 参数 JSON 非法 / schema 不符 / 运行抛错 / 超时 / 权限拒绝 / 预算耗尽 /
  重复调用 / 被跳过 → 各自 ``error_kind`` 正确且**不抛异常**；
- ② 指纹去重（连续 2 次 → ``DUPLICATE_CALL``；第 3 次由 ``ctx.fingerprint_hits()`` 报出）；
- ③ 并发工具结果按 ``tool_call_id`` 对齐；
- 权限过滤、沙箱越界、observation 截断、``to_strict_schema`` 的 strict 规则。

异步约定与 ``tests/unit/test_agent_loop.py`` 一致：**同步测试里用 ``asyncio.run``**，
不依赖 pytest-asyncio 的配置。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest

from miniagent.tools import (
    ERROR_TEMPLATES,
    ToolContext,
    ToolRegistry,
    register_builtin_tools,
)
from miniagent.tools.schema import (
    LLM_DESCRIPTION_LIMIT,
    canonical_json,
    to_strict_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLSETS = PROJECT_ROOT / "configs" / "toolsets"


def run_async(coro: Awaitable[Any]) -> Any:
    """在同步测试里跑一段协程（不依赖 pytest-asyncio 配置）。"""
    return asyncio.run(coro)  # type: ignore[arg-type]


# ------------------------------------------------------------------ 夹具


def make_registry(**kwargs: Any) -> ToolRegistry:
    """一个只带测试工具的 registry（不依赖 toolset）。"""
    registry = ToolRegistry(**kwargs)

    @registry.tool(name="echo", desc="回显一个字符串。", timeout=2.0, idempotent=True)
    def echo(text: str) -> dict:
        return {"echo": text}

    @registry.tool(name="boom", desc="必定抛异常。", timeout=2.0, idempotent=True)
    def boom() -> dict:
        raise RuntimeError("故意炸了")

    @registry.tool(name="slow", desc="睡很久。", timeout=0.2, idempotent=True)
    async def slow(seconds: float = 5.0) -> dict:
        await asyncio.sleep(seconds)
        return {"slept": seconds}

    @registry.tool(name="huge", desc="返回巨量文本。", timeout=2.0, idempotent=True)
    def huge() -> dict:
        return {"blob": "字" * 5000}

    @registry.tool(name="counter", desc="非幂等计数器。", timeout=2.0, idempotent=False)
    def counter(n: int = 1) -> dict:
        return {"n": n}

    return registry


@pytest.fixture()
def ctx() -> ToolContext:
    return ToolContext(role="solver_words", trace_span_id="span-001")


# ------------------------------------------------------------------ ① 错误分类


def test_tool_not_found(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("nope", {}, ctx=ctx))
    assert result.ok is False
    assert result.error_kind == "TOOL_NOT_FOUND"
    assert result.content.startswith("[TOOL_ERROR:TOOL_NOT_FOUND]")
    assert "echo" in result.content


def test_arg_json_error(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("echo", "{不是 json", ctx=ctx))
    assert result.error_kind == "ARG_JSON_ERROR"
    assert "请重新给出合法 JSON" in result.content


def test_arg_schema_error(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("echo", {"text": 123}, ctx=ctx))
    assert result.error_kind == "ARG_SCHEMA_ERROR"
    assert "text" in result.content
    assert "schema 摘要" in result.content


def test_runtime_error(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("boom", {}, ctx=ctx))
    assert result.error_kind == "RUNTIME_ERROR"
    assert "故意炸了" in result.content


def test_timeout(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("slow", {"seconds": 5.0}, ctx=ctx))
    assert result.error_kind == "TIMEOUT"
    assert "该工具未完成，请换策略" in result.content


def test_budget_exceeded(ctx: ToolContext) -> None:
    registry = make_registry()
    ctx.budget.max_tool_calls = 1
    ctx.budget.tool_calls = 1
    result = run_async(registry.run("echo", {"text": "x"}, ctx=ctx))
    assert result.error_kind == "BUDGET_EXCEEDED"


def test_skipped(ctx: ToolContext) -> None:
    registry = make_registry()
    registry.disable_tool("echo", reason="循环检测")
    result = run_async(registry.run("echo", {"text": "x"}, ctx=ctx))
    assert result.error_kind == "SKIPPED"
    assert "循环检测" in result.content


def test_permission_denied(ctx: ToolContext) -> None:
    registry = ToolRegistry(toolset_path=TOOLSETS / "task1_trackA.json")
    register_builtin_tools(registry, task="task1")
    result = run_async(registry.run("validate_task1_output", {}, ctx=ctx))
    assert result.error_kind == "PERMISSION_DENIED"
    assert "solver_words" in result.content


def test_run_never_raises(ctx: ToolContext) -> None:
    """各种畸形输入都不能把异常抛给 AgentLoop。"""
    registry = make_registry()
    for name, raw in [
        ("echo", None),
        ("echo", "[]"),
        ("echo", 123),
        ("echo", {"text": "x", "extra": 1}),
        ("", {}),
        ("echo", "{"),
    ]:
        result = run_async(registry.run(name, raw, ctx=ctx))  # type: ignore[arg-type]
        assert isinstance(result.error_kind, str)
        assert result.content


def test_cancelled_error_propagates(ctx: ToolContext) -> None:
    """``asyncio.CancelledError`` 必须向上传播（不能被吞成 RUNTIME_ERROR）。"""

    async def scenario() -> None:
        registry = make_registry()
        task = asyncio.create_task(registry.run("slow", {"seconds": 5.0}, ctx=ctx))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run_async(scenario())


# ------------------------------------------------------------------ ② 指纹去重


def test_duplicate_call_and_fingerprint_hits(ctx: ToolContext) -> None:
    registry = make_registry()
    args = {"text": "同样的内容"}
    first = run_async(registry.run("echo", args, ctx=ctx))
    assert first.ok is True
    second = run_async(registry.run("echo", args, ctx=ctx))
    assert second.error_kind == "DUPLICATE_CALL"
    assert "相同参数已连续调用 2 次" in second.content
    third = run_async(registry.run("echo", args, ctx=ctx))
    assert third.error_kind == "DUPLICATE_CALL"
    assert ctx.fingerprint_hits("echo", canonical_json(args)) == 3


def test_idempotent_cache_avoids_rerun(ctx: ToolContext) -> None:
    """非常 consecutive 的重复调用走缓存（不再执行）。"""
    registry = make_registry()
    first = run_async(registry.run("echo", {"text": "甲"}, ctx=ctx))
    run_async(registry.run("echo", {"text": "乙"}, ctx=ctx))
    cached = run_async(registry.run("echo", {"text": "甲"}, ctx=ctx))
    assert cached.ok is True
    assert cached.meta.get("cache_hit") is True
    assert cached.meta["value"] == first.meta["value"]


# ------------------------------------------------------------------ ③ 并发顺序


def test_run_many_orders_by_tool_call_id(ctx: ToolContext) -> None:
    registry = make_registry()

    @registry.tool(name="tagged", desc="回显标记。", timeout=2.0, idempotent=True)
    async def tagged(tag: str, delay: float = 0.0) -> dict:
        await asyncio.sleep(delay)
        return {"tag": tag}

    calls = [
        {"id": "call_3", "name": "tagged", "arguments": {"tag": "三", "delay": 0.0}},
        {"id": "call_1", "name": "tagged", "arguments": {"tag": "一", "delay": 0.05}},
        {"id": "call_2", "name": "tagged", "arguments": {"tag": "二", "delay": 0.01}},
    ]
    results = run_async(registry.run_many(calls, ctx=ctx))
    assert [r.meta["value"]["tag"] for r in results] == ["一", "二", "三"]
    assert [r.meta["tool_call_id"] for r in results] == ["call_1", "call_2", "call_3"]
    assert all(r.ok for r in results)


def test_run_many_reports_every_call(ctx: ToolContext) -> None:
    """每个 tool_call 都要有结果（含失败/跳过的），否则 DeepSeek 会 400。"""
    registry = make_registry()
    calls = [
        {"id": "a", "name": "echo", "arguments": {"text": "x"}},
        {"id": "b", "name": "missing_tool", "arguments": {}},
    ]
    results = run_async(registry.run_many(calls, ctx=ctx))
    assert len(results) == 2
    assert results[0].ok is True
    assert results[1].error_kind == "TOOL_NOT_FOUND"


# ------------------------------------------------------------------ 权限过滤


def test_openai_specs_filters_by_role() -> None:
    registry = ToolRegistry(toolset_path=TOOLSETS / "task1_trackA.json")
    register_builtin_tools(registry, task="task1")

    solver = [s["function"]["name"] for s in registry.openai_specs(role="solver_words")]
    assert solver == ["poem_structure", "notes_write", "selfcheck", "submit_answer"]

    verifier = [s["function"]["name"] for s in registry.openai_specs(role="verifier")]
    assert verifier == ["validate_task1_output"]

    finalizer = [s["function"]["name"] for s in registry.openai_specs(role="finalizer")]
    assert finalizer == ["write_submission"]

    # planner / assembler 是纯代码角色，不该看到任何工具
    assert registry.openai_specs(role="planner") == []
    assert registry.openai_specs(role="assembler") == []

    # 未知角色 → 默认什么都看不到（deny by default）
    assert registry.openai_specs(role="nobody") == []


def test_openai_specs_are_byte_stable() -> None:
    """同一次 run 内 tools 数组必须字节稳定（保 DeepSeek 前缀缓存）。"""
    registry = ToolRegistry(toolset_path=TOOLSETS / "task1_trackA.json")
    register_builtin_tools(registry, task="task1")
    first = json.dumps(registry.openai_specs(role="solver_words"), ensure_ascii=False, sort_keys=True)
    second = json.dumps(registry.openai_specs(role="solver_words"), ensure_ascii=False, sort_keys=True)
    assert first == second


def test_roles_come_from_toolset() -> None:
    registry = ToolRegistry(toolset_path=TOOLSETS / "task2_trackA.json")
    assert "solver_task2" in registry.roles()
    assert "verifier" in registry.roles()


# ------------------------------------------------------------------ 沙箱


def test_sandbox_escape_rejected(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    registry = ToolRegistry(toolset_path=TOOLSETS / "task1_trackA.json", sandbox=sandbox)
    register_builtin_tools(registry, task="task1")
    ctx = ToolContext(role="finalizer", sandbox=sandbox)

    inside = run_async(
        registry.run("write_submission", {"path": str(sandbox / "ok.json"), "payload": "{}"}, ctx=ctx)
    )
    assert inside.ok is True
    assert (sandbox / "ok.json").read_text(encoding="utf-8") == "{}"

    outside = run_async(
        registry.run("write_submission", {"path": str(tmp_path / "escape.json"), "payload": "{}"}, ctx=ctx)
    )
    assert outside.ok is False
    assert outside.error_kind == "PERMISSION_DENIED"
    assert not (tmp_path / "escape.json").exists()


def test_write_tool_requires_finalizer(tmp_path: Path) -> None:
    registry = ToolRegistry(toolset_path=TOOLSETS / "task1_trackA.json", sandbox=tmp_path)
    register_builtin_tools(registry, task="task1")
    ctx = ToolContext(role="solver_words", sandbox=tmp_path)
    result = run_async(registry.run("write_submission", {"path": "x.json", "payload": "{}"}, ctx=ctx))
    assert result.error_kind == "PERMISSION_DENIED"


def test_write_side_effect_tool_must_be_finalizer() -> None:
    registry = ToolRegistry()
    with pytest.raises(ValueError):

        @registry.tool(name="bad_writer", desc="写文件。", side_effects="write", permission="solver")
        def bad_writer(path: str, payload: str) -> dict:
            return {"ok": True}


# ------------------------------------------------------------------ observation


def test_observation_is_compact_not_raw_json(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("echo", {"text": "你好"}, ctx=ctx))
    assert result.content == "echo: 你好"


def test_observation_truncated(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("huge", {}, ctx=ctx))
    assert len(result.content) < 2100
    assert "[已截断, 全文见 trace span span-001]" in result.content


# ------------------------------------------------------------------ schema


def test_to_strict_schema_strips_unsupported_keywords() -> None:
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "string", "minLength": 1, "maxLength": 10},
            "b": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
            "c": {"type": "object", "properties": {"x": {"type": "string"}}},
        },
        "required": ["a"],
    }
    strict = to_strict_schema(schema)
    text = json.dumps(strict, ensure_ascii=False)
    for keyword in ("minLength", "maxLength", "minItems", "maxItems"):
        assert keyword not in text
    assert strict["required"] == ["a", "b", "c"]
    assert strict["additionalProperties"] is False
    assert strict["properties"]["c"]["required"] == ["x"]
    assert strict["properties"]["c"]["additionalProperties"] is False


def test_to_strict_schema_converts_map_to_array() -> None:
    """strict 不支持 ``additionalProperties:{schema}`` → 映射改成 ``[{key,value}]``。"""
    schema = {
        "type": "object",
        "properties": {"m": {"type": "object", "additionalProperties": {"type": "string"}}},
        "required": ["m"],
    }
    strict = to_strict_schema(schema)
    items = strict["properties"]["m"]["items"]
    assert strict["properties"]["m"]["type"] == "array"
    assert items["required"] == ["key", "value"]
    assert items["additionalProperties"] is False


def test_llm_description_within_limit() -> None:
    registry = ToolRegistry()

    @registry.tool(name="long", desc="很长的描述" * 60, example={"x": 1})
    def long(x: str = "") -> dict:
        return {}

    tool = registry.get("long")
    assert tool is not None
    assert len(tool.llm_schema["description"]) <= LLM_DESCRIPTION_LIMIT
    assert "例：" in tool.llm_schema["description"]
    assert tool.strict_schema["strict"] is True


def test_error_templates_are_fixed_strings() -> None:
    """P3 要按模板挖掘错误 —— 文案必须稳定。"""
    assert ERROR_TEMPLATES["TOOL_NOT_FOUND"].startswith("[TOOL_ERROR:TOOL_NOT_FOUND]")
    assert ERROR_TEMPLATES["ARG_JSON_ERROR"].startswith("[TOOL_ERROR:ARG_JSON_ERROR]")
    assert ERROR_TEMPLATES["ARG_SCHEMA_ERROR"].startswith("[TOOL_ERROR:ARG_SCHEMA_ERROR]")
    for kind in (
        "TOOL_NOT_FOUND",
        "ARG_JSON_ERROR",
        "ARG_SCHEMA_ERROR",
        "RUNTIME_ERROR",
        "TIMEOUT",
        "PERMISSION_DENIED",
        "BUDGET_EXCEEDED",
        "DUPLICATE_CALL",
        "SKIPPED",
    ):
        assert ERROR_TEMPLATES[kind].startswith(f"[TOOL_ERROR:{kind}]")


def test_duplicate_registration_rejected() -> None:
    registry = ToolRegistry()

    @registry.tool(name="dup", desc="一次。")
    def dup() -> dict:
        return {}

    with pytest.raises(ValueError):

        @registry.tool(name="dup", desc="两次。")
        def dup2() -> dict:
            return {}
