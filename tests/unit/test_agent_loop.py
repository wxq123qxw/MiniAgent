"""AgentLoop 单元测试（方案 §7.6 / §14 单元层）。

全部用假实现注入（FakeLLM / FakeTools / FakeTrace）：
不连真实后端、不联网、不 import ``miniagent.tools``（并行分片）。

覆盖：

- 7 步主流程：submit_answer 正常终止、被拒回灌、纯文本 JSON 兜底、校验重试与耗尽；
- 8 条边界（方案 §7.6 的边界处理表）：工具幻觉、参数幻觉（JSON / schema）、
  重复调用、思考-行动死循环、上下文爆炸、成本失控、并发乱序、工具超时；
- 消息不变量（方案 §7.2）与 tools 数组字节稳定；
- 强制收敛（§7.6 第 5 步）与 system prompt 字节不变；
- span 树与 ``gen_ai.*`` 属性、预算记账。
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from miniagent.agents.loop import (
    AgentLoop,
    BUDGET_HINT,
    MessageInvariantError,
    SUBMIT_TOOL_CHOICE,
    SUBMIT_TOOL_NAME,
    assert_message_invariants,
    canonical_tools_bytes,
    validate_record,
)
from miniagent.agents.roles import (
    RoleSpec,
    TaskSpec,
    load_role_spec,
    load_toolset,
    role_tools,
)
from miniagent.types import Budget, LLMResponse, ToolCall, ToolResult, Usage

# ------------------------------------------------------------------ 假实现


def tool_call(
    call_id: str, name: str, arguments: dict[str, Any] | None = None
) -> ToolCall:
    """参数可解析的工具调用。"""
    payload = {} if arguments is None else arguments
    return ToolCall(
        id=call_id,
        name=name,
        arguments_raw=json.dumps(payload, ensure_ascii=False),
        arguments=payload,
    )


def raw_tool_call(call_id: str, name: str, raw: str) -> ToolCall:
    """参数 JSON 非法（模型幻觉）的工具调用。"""
    return ToolCall(
        id=call_id,
        name=name,
        arguments_raw=raw,
        arguments=None,
        parse_error="Expecting value",
    )


def make_response(
    *,
    content: str | None = None,
    calls: tuple[ToolCall, ...] | list[ToolCall] = (),
    reasoning: str | None = None,
    usage: Usage | None = None,
    model: str = "fake-model",
    finish_reason: str = "stop",
) -> LLMResponse:
    """构造一条 LLMResponse（message 是**完整**的 assistant 消息）。"""
    calls = tuple(calls)
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments_raw},
            }
            for call in calls
        ]
    return LLMResponse(
        message=message,
        content=content,
        reasoning=reasoning,
        tool_calls=calls,
        finish_reason=finish_reason,
        usage=usage or Usage(prompt_tokens=100, completion_tokens=20, cached_tokens=5),
        latency_ms=3,
        model=model,
        response_id="resp_1",
    )


class FakeLLM:
    """按队列返回预设响应的假 LLM 客户端。"""

    def __init__(self, responses: list[LLMResponse], *, model: str = "fake-model") -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.model = model
        self.closed = False

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        response_format: dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        seed: int | None = None,
        thinking: bool = False,
        reasoning_effort: str = "high",
        tag: str = "",
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools) if tools is not None else None,
                "tool_choice": copy.deepcopy(tool_choice),
                "max_tokens": max_tokens,
            }
        )
        if not self.responses:
            raise AssertionError("FakeLLM 的响应队列已空")
        return self.responses.pop(0)

    async def aclose(self) -> None:
        self.closed = True


class FakeTools:
    """假工具注册表（实现 ToolRegistryProtocol）。"""

    def __init__(
        self,
        *,
        names: tuple[str, ...] = ("poem_structure", "notes_write", "selfcheck", "submit_answer"),
        handler: Any = None,
    ) -> None:
        self.names = tuple(names)
        self.handler = handler
        self.runs: list[tuple[str, Any]] = []

    def openai_specs(self, *, role: str | None = None, strict: bool = False) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": name,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in self.names
        ]

    def get(self, name: str) -> Any | None:
        return object() if name in self.names else None

    async def run(
        self, name: str, raw_args: dict[str, Any] | str, *, ctx: Any
    ) -> ToolResult:
        self.runs.append((name, raw_args))
        if self.handler is not None:
            outcome = self.handler(name, raw_args, ctx)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            return outcome
        if name == SUBMIT_TOOL_NAME:
            return ToolResult(
                ok=True,
                content=json.dumps({"accepted": True, "violations": []}, ensure_ascii=False),
            )
        return ToolResult(ok=True, content="ok")

    def roles(self) -> tuple[str, ...]:
        return ("solver_words", "solver_sents", "solver_emotion")


class FakeSpan:
    def __init__(
        self,
        span_id: str,
        type: str,
        name: str,
        parent_span_id: str | None = None,
        tags: tuple[str, ...] = (),
    ) -> None:
        self.span_id = span_id
        self.type = type
        self.name = name
        self.parent_span_id = parent_span_id
        self.tags = tags
        self.attributes: dict[str, Any] = {}
        self.tokens: tuple[int, int, int] | None = None
        self.cost: float | None = None
        self.error: tuple[str, str] | None = None
        self.status: str | None = None

    def set_attributes(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def set_tokens(self, prompt: int, completion: int, cached: int = 0) -> None:
        self.tokens = (prompt, completion, cached)

    def set_cost(self, cost_usd: float) -> None:
        self.cost = cost_usd

    def set_error(self, error_type: str, message: str) -> None:
        self.error = (error_type, message)

    def set_refs(self, input_ref: str | None = None, output_ref: str | None = None) -> None:
        return None


class FakeTrace:
    """假 trace 写入器（记录 span 树）。"""

    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []
        self._counter = 0

    def start_span(
        self,
        *,
        type: str,
        name: str,
        parent_span_id: str | None = None,
        tags: tuple[str, ...] = (),
    ) -> FakeSpan:
        self._counter += 1
        span = FakeSpan(f"s_{self._counter}", type, name, parent_span_id, tags)
        self.spans.append(span)
        return span

    def end_span(self, span: FakeSpan, *, status: str = "ok") -> None:
        span.status = status

    def write_content(self, text: str) -> str:
        return "content/fake.txt"


# ------------------------------------------------------------------ 夹具工厂


def make_role(**overrides: Any) -> RoleSpec:
    base: dict[str, Any] = {
        "name": "solver_words",
        "system_prompt": "你是一个擅长古诗词的专家。",
        "toolset_id": "task1_trackA",
        "allowed_tools": (
            "poem_structure",
            "notes_write",
            "selfcheck",
            "submit_answer",
        ),
        "max_llm_calls": 12,
        "max_validator_retries": 2,
    }
    base.update(overrides)
    return RoleSpec(**base)


def make_task(**overrides: Any) -> TaskSpec:
    base: dict[str, Any] = {
        "task_id": "item-0",
        "task_kind": "task1",
        "item": {
            "idx": 0,
            "qa_words": {"词语1": "问题1"},
            "qa_sents": {"句子1": "问题2"},
            "choose": ["A", "B", "C", "D"],
        },
        "instruction": "请回答问题。",
    }
    base.update(overrides)
    return TaskSpec(**base)


def run_loop(
    loop: AgentLoop, task: TaskSpec | None = None, *, max_llm_calls: int = 12
) -> Any:
    """跑一次 AgentLoop（同步测试里用 asyncio.run，避免依赖 pytest-asyncio 配置）。"""
    return asyncio.run(loop.run(task or make_task(), max_llm_calls=max_llm_calls))


def tool_messages(loop: AgentLoop) -> list[dict[str, Any]]:
    return [m for m in loop.last_messages if m.get("role") == "tool"]


def accepted_payload() -> dict[str, Any]:
    return {"idx": 0, "ans_qa_words": {"词语1": "词义"}}


# ------------------------------------------------------------------ 7 步主流程


def test_happy_path_submit_answer_terminates_ok() -> None:
    payload = accepted_payload()
    llm = FakeLLM([make_response(calls=[tool_call("c1", SUBMIT_TOOL_NAME, payload)])])
    tools = FakeTools()
    loop = AgentLoop(llm=llm, tools=tools, role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    assert result.termination == "ok"
    assert result.degraded is False
    assert result.record == payload
    assert result.steps == 1
    assert result.tool_calls == 1
    # system → user → assistant(tool_calls) → tool
    assert [m["role"] for m in loop.last_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert loop.last_messages[-1]["tool_call_id"] == "c1"


def test_submit_answer_rejected_feeds_violations_back_into_tool_message() -> None:
    bad = {"idx": 0, "ans_qa_words": {}}
    good = accepted_payload()

    def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        if name != SUBMIT_TOOL_NAME:
            return ToolResult(ok=True, content="ok")
        accepted = bool(raw.get("ans_qa_words"))
        violations = [] if accepted else ["ans_qa_words 缺少键：['词语1']。"]
        return ToolResult(
            ok=True,
            content=json.dumps(
                {"accepted": accepted, "violations": violations}, ensure_ascii=False
            ),
        )

    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", SUBMIT_TOOL_NAME, bad)]),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, good)]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(handler=handler), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    assert result.termination == "ok"
    messages = tool_messages(loop)
    assert len(messages) == 2
    # accepted=false → violations 作为该条 tool 消息的内容回灌
    assert messages[0]["content"].startswith("[VALIDATION_ERROR]")
    assert "ans_qa_words 缺少键" in messages[0]["content"]
    # 下一轮模型确实看到了这条回灌
    assert any(
        m.get("role") == "tool" and "缺少键" in m.get("content", "")
        for m in llm.calls[1]["messages"]
    )


def test_plain_text_json_fallback_returns_ok() -> None:
    payload = accepted_payload()
    llm = FakeLLM(
        [make_response(content=json.dumps(payload, ensure_ascii=False))]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    assert result.termination == "ok"
    assert result.record == payload
    assert result.tool_calls == 0


def test_plain_text_fallback_uses_p1_json_repair_chain() -> None:
    """带 ``` 围栏的 JSON 也要能救回来（P1 的 6 级修复链）。"""
    payload = accepted_payload()
    fenced = "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"
    llm = FakeLLM([make_response(content=fenced)])
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    assert result.record == payload


def test_unparsable_text_retry_then_validator_exhausted() -> None:
    llm = FakeLLM([make_response(content="完全不是 JSON") for _ in range(4)])
    loop = AgentLoop(
        llm=llm,
        tools=FakeTools(),
        role=make_role(max_validator_retries=2),
        budget=Budget(),
    )

    result = run_loop(loop)

    assert result.ok is False
    assert result.termination == "validator_exhausted"
    assert result.degraded is True
    # 2 次重试 + 第 3 次失败即耗尽
    assert len(llm.calls) == 3


def test_validation_error_message_lists_all_violations() -> None:
    wrong = {"idx": 99, "ans_qa_words": {"词语1": ""}}
    llm = FakeLLM(
        [
            make_response(content=json.dumps(wrong, ensure_ascii=False)),
            make_response(content=json.dumps(accepted_payload(), ensure_ascii=False)),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    feedback = [
        m
        for m in llm.calls[1]["messages"]
        if m.get("role") == "user"
        and str(m.get("content", "")).startswith("[VALIDATION_ERROR]")
    ]
    assert feedback, "第二次调用前必须追加 [VALIDATION_ERROR] 的 user 消息"
    text = feedback[0]["content"]
    assert "idx" in text
    assert "词语1" in text
    # 修复提示也要在
    assert "修复提示" in text


def test_max_llm_calls_termination() -> None:
    llm = FakeLLM(
        [
            make_response(calls=[tool_call(f"c{i}", "notes_write", {"section": "plan"})])
            for i in range(1, 6)
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    result = run_loop(loop, max_llm_calls=2)

    assert result.ok is False
    assert result.termination == "max_llm_calls"
    assert result.steps == 2
    assert len(llm.calls) == 2


def test_llm_error_termination() -> None:
    class BoomLLM(FakeLLM):
        async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
            raise RuntimeError("boom")

    loop = AgentLoop(
        llm=BoomLLM([]), tools=FakeTools(), role=make_role(), budget=Budget()
    )

    result = run_loop(loop)

    assert result.ok is False
    assert result.termination == "llm_error"
    assert any("llm_error" in note for note in result.notes)


# ------------------------------------------------------------------ 强制收敛


def test_forced_convergence_switches_tool_choice_and_appends_user_message() -> None:
    llm = FakeLLM(
        [
            make_response(calls=[tool_call(f"c{i}", "notes_write", {"section": "plan"})])
            for i in range(1, 4)
        ]
    )
    budget = Budget(max_llm_calls=2)
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=budget)

    result = run_loop(loop, max_llm_calls=2)

    assert len(llm.calls) == 2
    assert llm.calls[0]["tool_choice"] == "auto"
    assert llm.calls[1]["tool_choice"] == SUBMIT_TOOL_CHOICE
    # 预算提示只能作为 user 消息追加
    hints = [
        m
        for m in llm.calls[1]["messages"]
        if m.get("role") == "user" and m.get("content") == BUDGET_HINT
    ]
    assert hints, "强制收敛必须追加一条 user 预算提示"
    assert result.termination == "max_llm_calls"


def test_forced_convergence_keeps_system_prompt_bytes_unchanged() -> None:
    role = make_role(system_prompt="你是一个擅长古诗词的专家。\n第二行保持逐字节一致。")
    llm = FakeLLM(
        [
            make_response(calls=[tool_call(f"c{i}", "notes_write", {"section": "plan"})])
            for i in range(1, 4)
        ]
    )
    loop = AgentLoop(
        llm=llm, tools=FakeTools(), role=role, budget=Budget(max_llm_calls=2)
    )

    run_loop(loop, max_llm_calls=2)

    first = llm.calls[0]["messages"][0]
    second = llm.calls[1]["messages"][0]
    assert first["role"] == "system" and second["role"] == "system"
    assert first["content"].encode("utf-8") == second["content"].encode("utf-8")
    assert first["content"].encode("utf-8") == role.system_prompt.encode("utf-8")
    # system 消息在两次请求里都只出现一次
    for call in llm.calls:
        systems = [m for m in call["messages"] if m.get("role") == "system"]
        assert len(systems) == 1


# ------------------------------------------------------------------ 8 条边界


def test_boundary_tool_hallucination_observation_lists_available_tools() -> None:
    def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        if name == "unknown_tool":
            return ToolResult(
                ok=False,
                content=(
                    "[TOOL_ERROR:TOOL_NOT_FOUND] 工具 unknown_tool 不存在。"
                    "可用工具: poem_structure, notes_write, selfcheck, submit_answer。"
                    "请从可用工具中选择。"
                ),
                error_kind="TOOL_NOT_FOUND",
            )
        return ToolResult(
            ok=True,
            content=json.dumps({"accepted": True, "violations": []}, ensure_ascii=False),
        )

    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "unknown_tool", {"x": 1})]),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(handler=handler), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    first_tool = tool_messages(loop)[0]
    assert "TOOL_NOT_FOUND" in first_tool["content"]
    assert "submit_answer" in first_tool["content"]


def test_boundary_arg_json_error_is_fed_back_as_observation() -> None:
    def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        if name == "notes_write":
            return ToolResult(
                ok=False,
                content=(
                    "[TOOL_ERROR:ARG_JSON_ERROR] 参数字符串不是合法 JSON：Expecting value。"
                    "原始串（前 200 字）：{not json。请重新给出合法 JSON。"
                ),
                error_kind="ARG_JSON_ERROR",
            )
        return ToolResult(
            ok=True,
            content=json.dumps({"accepted": True, "violations": []}, ensure_ascii=False),
        )

    llm = FakeLLM(
        [
            make_response(calls=[raw_tool_call("c1", "notes_write", "{not json")]),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    tools = FakeTools(handler=handler)
    loop = AgentLoop(llm=llm, tools=tools, role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    # 参数 JSON 非法时把**原始串**交给注册表，由注册表判 ARG_JSON_ERROR
    assert tools.runs[0] == ("notes_write", "{not json")
    assert "ARG_JSON_ERROR" in tool_messages(loop)[0]["content"]


def test_boundary_arg_schema_error_is_fed_back_as_observation() -> None:
    def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        if name == "notes_write":
            return ToolResult(
                ok=False,
                content=(
                    "[TOOL_ERROR:ARG_SCHEMA_ERROR] 参数不符合 schema："
                    "section 字段缺失。schema 摘要：required=[section, content]。"
                ),
                error_kind="ARG_SCHEMA_ERROR",
            )
        return ToolResult(
            ok=True,
            content=json.dumps({"accepted": True, "violations": []}, ensure_ascii=False),
        )

    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "notes_write", {"content": "x"})]),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(handler=handler), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    assert "ARG_SCHEMA_ERROR" in tool_messages(loop)[0]["content"]


def test_boundary_duplicate_call_disables_tool_and_skips_next_call() -> None:
    llm = FakeLLM(
        [
            make_response(calls=[tool_call(f"c{i}", "notes_write", {"section": "plan"})])
            for i in range(1, 5)
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    result = run_loop(loop)

    # 连续 2 次相同 → 禁用；第 3 次被跳过 → 连续 3 次 → loop_detected
    assert result.termination == "loop_detected"
    messages = tool_messages(loop)
    assert len(messages) == 3
    assert messages[2]["content"].startswith("[SKIPPED:")
    assert "禁用" in messages[2]["content"]
    assert any("禁用" in note for note in result.notes)


def test_boundary_think_act_dead_loop_stops_at_hard_limit() -> None:
    """思考-行动死循环：既没有相同指纹，也没有终止工具 → 撞 max_llm_calls。"""
    llm = FakeLLM(
        [
            make_response(calls=[tool_call(f"c{i}", "notes_write", {"section": f"s{i}"})])
            for i in range(1, 6)
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    result = run_loop(loop, max_llm_calls=3)

    assert result.termination == "max_llm_calls"
    assert result.steps == 3


def test_boundary_context_explosion_keeps_one_tool_message_per_call() -> None:
    long_text = "很长" * 5000

    def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        return ToolResult(ok=True, content=long_text)

    llm = FakeLLM(
        [
            make_response(
                calls=[
                    tool_call("c1", "poem_structure", {"content": "a"}),
                    tool_call("c2", "selfcheck", {"kind": "word"}),
                ]
            ),
            make_response(calls=[tool_call("c3", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(handler=handler), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    messages = tool_messages(loop)
    assert len(messages) == 3
    # 每条 tool 消息对应一个 tool_call_id，不多不少
    assert [m["tool_call_id"] for m in messages] == ["c1", "c2", "c3"]
    # 超长 observation 原样回灌，不被本层重复或截断
    assert messages[0]["content"] == long_text
    # 消息不变量仍然成立
    assert_message_invariants(loop.last_messages, tools_in_request=True)


def test_boundary_cost_overrun_terminates_with_budget_cost() -> None:
    usage = Usage(prompt_tokens=100, completion_tokens=20, cost_usd=2.0)
    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "notes_write", {"section": "plan"})], usage=usage),
            make_response(calls=[tool_call("c2", "notes_write", {"section": "plan"})], usage=usage),
        ]
    )
    budget = Budget(max_llm_calls=12, max_cost_usd=1.0)
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=budget)

    result = run_loop(loop)

    assert result.termination == "budget_cost"
    assert result.ok is False
    assert len(llm.calls) == 1


def test_boundary_token_overrun_terminates_with_budget_tokens() -> None:
    usage = Usage(prompt_tokens=300_000, completion_tokens=20)
    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "notes_write", {"section": "plan"})], usage=usage),
        ]
    )
    budget = Budget(max_llm_calls=12, max_prompt_tokens=200_000)
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=budget)

    result = run_loop(loop)

    assert result.termination == "budget_tokens"
    assert result.ok is False


def test_boundary_concurrent_tool_results_are_aligned_by_tool_call_order() -> None:
    delays = {"poem_structure": 0.03, "notes_write": 0.01, "selfcheck": 0.02}

    async def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        await asyncio.sleep(delays.get(name, 0))
        return ToolResult(ok=True, content=f"{name}-done")

    calls = (
        tool_call("c1", "selfcheck", {"kind": "word"}),
        tool_call("c2", "poem_structure", {"content": "a"}),
        tool_call("c3", "notes_write", {"section": "plan"}),
    )
    llm = FakeLLM(
        [
            make_response(calls=calls),
            make_response(calls=[tool_call("c4", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(handler=handler), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    messages = tool_messages(loop)
    # 并发执行但按 tool_call 顺序回填
    assert [m["tool_call_id"] for m in messages[:3]] == ["c1", "c2", "c3"]
    assert [m["content"] for m in messages[:3]] == [
        "selfcheck-done",
        "poem_structure-done",
        "notes_write-done",
    ]


def test_boundary_tool_timeout_still_gets_paired_tool_message() -> None:
    def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        if name == SUBMIT_TOOL_NAME:
            return ToolResult(
                ok=True,
                content=json.dumps({"accepted": True, "violations": []}, ensure_ascii=False),
            )
        return ToolResult(
            ok=False,
            content="[TOOL_ERROR:TIMEOUT] 工具 poem_structure 超时。该工具未完成，请换策略。",
            error_kind="TIMEOUT",
        )

    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "poem_structure", {"content": "a"})]),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(handler=handler), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True, "单个工具超时不影响整体"
    messages = tool_messages(loop)
    assert len(messages) == 2
    assert "TIMEOUT" in messages[0]["content"]
    assert messages[0]["tool_call_id"] == "c1"


def test_boundary_tool_raising_timeout_is_converted_to_observation() -> None:
    def handler(name: str, raw: Any, ctx: Any) -> ToolResult:
        if name == SUBMIT_TOOL_NAME:
            return ToolResult(
                ok=True,
                content=json.dumps({"accepted": True, "violations": []}, ensure_ascii=False),
            )
        raise asyncio.TimeoutError("too slow")

    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "poem_structure", {"content": "a"})]),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(handler=handler), role=make_role(), budget=Budget())

    result = run_loop(loop)

    assert result.ok is True
    assert "TIMEOUT" in tool_messages(loop)[0]["content"]


# ------------------------------------------------------------------ 消息不变量


def test_message_invariants_helper_accepts_valid_list() -> None:
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "想一想",
            "tool_calls": [{"id": "c1"}, {"id": "c2"}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "a"},
        {"role": "tool", "tool_call_id": "c2", "content": "b"},
    ]
    assert_message_invariants(messages, tools_in_request=True)


def test_message_invariants_helper_catches_missing_tool_message() -> None:
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}, {"id": "c2"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a"},
    ]
    with pytest.raises(MessageInvariantError):
        assert_message_invariants(messages)


def test_message_invariants_helper_catches_duplicate_tool_call_id() -> None:
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "b"},
    ]
    with pytest.raises(MessageInvariantError):
        assert_message_invariants(messages)


def test_message_invariants_helper_catches_stripped_reasoning_content() -> None:
    messages = [{"role": "assistant", "content": "x", "reasoning_content": None}]
    with pytest.raises(MessageInvariantError):
        assert_message_invariants(messages, tools_in_request=True)


def test_message_invariants_helper_catches_unstable_tools_array() -> None:
    with pytest.raises(MessageInvariantError):
        assert_message_invariants(
            [], observed_tools=[[{"a": 1}], [{"a": 2}]]
        )


def test_tools_array_is_byte_stable_across_calls() -> None:
    llm = FakeLLM(
        [
            make_response(calls=[tool_call(f"c{i}", "notes_write", {"section": "plan"})])
            for i in range(1, 5)
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    run_loop(loop, max_llm_calls=3)

    arrays = [call["tools"] for call in llm.calls]
    assert len(arrays) >= 2
    assert len({canonical_tools_bytes(specs) for specs in arrays}) == 1


def test_reasoning_content_is_preserved_in_followup_request() -> None:
    reasoning = "先看结构，再核对字数。"
    llm = FakeLLM(
        [
            make_response(
                calls=[tool_call("c1", "notes_write", {"section": "plan"})], reasoning=reasoning
            ),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=Budget())

    run_loop(loop)

    assistants = [m for m in llm.calls[1]["messages"] if m.get("role") == "assistant"]
    assert assistants
    assert assistants[0]["reasoning_content"] == reasoning


# ------------------------------------------------------------------ span / 预算


def test_span_tree_uses_otel_genai_names_and_attributes() -> None:
    trace = FakeTrace()
    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "notes_write", {"section": "plan"})]),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())]),
        ]
    )
    loop = AgentLoop(
        llm=llm, tools=FakeTools(), role=make_role(), trace=trace, budget=Budget()
    )

    run_loop(loop)

    agents = [s for s in trace.spans if s.type == "agent"]
    assert len(agents) == 1
    assert agents[0].name == "invoke_agent solver_words"

    llm_spans = [s for s in trace.spans if s.type == "llm"]
    assert llm_spans[0].name == "chat fake-model"
    assert llm_spans[0].parent_span_id == agents[0].span_id
    assert llm_spans[0].attributes["gen_ai.operation.name"] == "chat"
    assert llm_spans[0].attributes["gen_ai.request.model"] == "fake-model"
    assert llm_spans[0].attributes["gen_ai.response.finish_reasons"] == ["stop"]
    assert llm_spans[0].tokens == (100, 20, 5)

    tool_spans = [s for s in trace.spans if s.type == "tool"]
    assert tool_spans[0].name == "execute_tool notes_write"
    assert tool_spans[0].parent_span_id == agents[0].span_id
    assert tool_spans[0].attributes["gen_ai.tool.name"] == "notes_write"
    assert tool_spans[0].attributes["gen_ai.tool.call.id"] == "c1"


def test_budget_counters_and_usage_are_updated() -> None:
    usage = Usage(prompt_tokens=100, completion_tokens=20, cached_tokens=5, cost_usd=0.01)
    llm = FakeLLM(
        [
            make_response(calls=[tool_call("c1", "notes_write", {"section": "plan"})], usage=usage),
            make_response(calls=[tool_call("c2", SUBMIT_TOOL_NAME, accepted_payload())], usage=usage),
        ]
    )
    budget = Budget()
    loop = AgentLoop(llm=llm, tools=FakeTools(), role=make_role(), budget=budget)

    result = run_loop(loop)

    assert budget.llm_calls == 2
    assert budget.tool_calls == 2
    assert budget.prompt_tokens == 200
    assert budget.completion_tokens == 40
    assert budget.cached_tokens == 10
    assert budget.cost_usd == pytest.approx(0.02)
    assert result.usage.prompt_tokens == 200
    assert result.usage.cached_tokens == 10


# ------------------------------------------------------------------ 角色规格加载


def test_role_tools_are_loaded_from_toolset_config() -> None:
    assert role_tools("task1_trackA", "solver_words") == (
        "poem_structure",
        "notes_write",
        "selfcheck",
        "submit_answer",
    )
    data = load_toolset("task1_trackA")
    assert data["toolset_id"] == "task1_trackA"
    assert "verifier" in data["roles"]


def test_load_role_spec_raises_clear_error_when_prompt_file_missing(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        load_role_spec(
            "solver_words", toolset_id="task1_trackA", prompts_dir=tmp_path
        )
    assert "solver_words" in str(excinfo.value)


def test_load_role_spec_uses_toolset_tools_and_explicit_prompt() -> None:
    spec = load_role_spec(
        "solver_words",
        toolset_id="task1_trackA",
        system_prompt="P",
        task_kind="task2",
    )
    assert spec.name == "solver_words"
    assert spec.system_prompt == "P"
    assert spec.toolset_id == "task1_trackA"
    assert spec.allowed_tools == (
        "poem_structure",
        "notes_write",
        "selfcheck",
        "submit_answer",
    )
    assert spec.max_llm_calls == 8  # task2 的契约默认值
    assert spec.max_validator_retries == 2


# ------------------------------------------------------------------ 段内校验规则


def test_validate_record_reports_task2_prefix_rule() -> None:
    task = make_task(task_kind="task2", item={"idx": 0, "que": "句"})
    violations = validate_record({"idx": 0, "flag": 1, "answer": "没有前缀"}, role="solver_task2", task=task)
    assert violations
    ok = validate_record(
        {"idx": 0, "flag": 1, "answer": "典故名：释义"}, role="solver_task2", task=task
    )
    assert ok == []
    flag0 = validate_record({"idx": 0, "flag": 0, "answer": "不该有内容"}, role="solver_task2", task=task)
    assert flag0


def test_validate_task1_requires_role_section() -> None:
    task = make_task()
    assert validate_record({"idx": 0}, role="solver_words", task=task)
    assert validate_record(
        {"idx": 0, "ans_qa_words": {"词语1": "词义"}}, role="solver_words", task=task
    ) == []
