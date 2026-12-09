"""``lgbaseline.base`` 共享适配层的测试（方案 §8.2 / §8.3）。

锁住三件事：
1. **模型侧** tools 数组与 MiniAgent 用的是同一份（逐字节稳定，可求 ``tools_sha256``）；
2. **执行侧**工具对象真的把模型给的参数透传给 ``ToolRegistry.run``——包括未知键与缺必填；
3. 错误文案与 MiniAgent 逐字节一致（``[TOOL_ERROR:<kind>]`` 固定模板，而不是 LangChain 的报错）。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from langgraph.prebuilt import ToolNode

from lgbaseline.base import (
    langchain_tools,
    openai_tools,
    system_prompt,
    tool_error_renderer,
    tool_names,
)
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.context import ToolContext
from miniagent.tools.registry import ToolRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"


def make_registry() -> ToolRegistry:
    reg = ToolRegistry(toolset_path=CONFIGS / "toolsets" / "task1_trackA.json")
    register_builtin_tools(reg, task="task1")
    return reg


def ctx_factory():
    return ToolContext(role="solver_words")


def run(coro):
    return asyncio.run(coro)


def test_model_side_tools_are_the_registry_array_and_byte_stable() -> None:
    reg = make_registry()
    first = openai_tools(reg, role="solver_words")
    second = openai_tools(reg, role="solver_words")
    assert first == reg.openai_specs(role="solver_words")
    blob = json.dumps(first, ensure_ascii=False, sort_keys=True)
    assert blob == json.dumps(second, ensure_ascii=False, sort_keys=True)
    # tools_sha256 的口径：对实际发给模型的数组求哈希
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == hashlib.sha256(
        json.dumps(second, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert tool_names(reg, role="solver_words") == [s["function"]["name"] for s in first]


def test_execution_side_tools_have_same_names_and_build_a_toolnode() -> None:
    reg = make_registry()
    tools = langchain_tools(reg, role="solver_words", ctx_factory=ctx_factory)
    assert [t.name for t in tools] == list(tool_names(reg, role="solver_words"))
    node = ToolNode(tools, handle_tool_errors=tool_error_renderer)
    assert node is not None


def test_real_invocation_returns_observation_not_error() -> None:
    reg = make_registry()
    tools = {t.name: t for t in langchain_tools(reg, role="solver_words", ctx_factory=ctx_factory)}
    out = run(tools["poem_structure"].ainvoke({"content": "独在异乡为异客，每逢佳节倍思亲。"}))
    assert not out.startswith("[TOOL_ERROR"), out[:120]
    assert "clauses" in out


def test_unknown_key_reaches_registry_and_uses_fixed_template() -> None:
    """未知键必须**原样到达** ToolRegistry（不能被 LangChain 悄悄丢掉），并得到固定模板。"""
    reg = make_registry()
    tools = {t.name: t for t in langchain_tools(reg, role="solver_words", ctx_factory=ctx_factory)}
    out = run(tools["poem_structure"].ainvoke({"content": "x", "unknown_key": 1}))
    assert out.startswith("[TOOL_ERROR:ARG_SCHEMA_ERROR]")
    assert "Extra inputs are not permitted" in out


def test_missing_required_arg_matches_miniagent_wording() -> None:
    """缺必填参数时不能出现 LangChain 补 ``None`` 导致的「valid string」，必须是 Field required。"""
    reg = make_registry()
    tools = {t.name: t for t in langchain_tools(reg, role="solver_words", ctx_factory=ctx_factory)}
    out = run(tools["poem_structure"].ainvoke({}))
    assert out.startswith("[TOOL_ERROR:ARG_SCHEMA_ERROR]")
    assert "Field required" in out


def test_error_renderer_never_uses_langchain_default_text() -> None:
    text = tool_error_renderer(RuntimeError("boom"), {"name": "poem_structure"})
    assert text.startswith("[TOOL_ERROR:RUNTIME_ERROR]")
    assert "poem_structure" in text
    assert not text.startswith("Error:")


def test_system_prompt_is_the_same_file_as_miniagent() -> None:
    prompt = system_prompt("solver_words")
    assert prompt == (CONFIGS / "prompts" / "solver_words.md").read_text(encoding="utf-8")
    assert len(prompt) > 0
