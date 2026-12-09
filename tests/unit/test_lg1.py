"""LG1（LangChain 预置 agent 工厂）与观测对齐层的离线测试。

**全部离线**：用脚本化的假 chat model（不连 vLLM / DeepSeek），trace 写进 ``tmp_path``。

锁住的四件事：

1. **契约对齐**：采样（temperature / max_tokens）与预算（``max_llm_calls``）来自
   ``configs/harness_contract.json``，不是硬编码；
2. **已知不对称**：``create_agent`` 自行 ``bind_tools`` → 模型侧 tools 数组由 LangChain 派生，
   与 MiniAgent 的 ``tools_sha256`` **不同**（必须如实记录，不能装作一样）；
3. **预算语义**：「最大步数」= LLM 调用次数，恰好在第 N 次之后停；
4. **错误模板**：工具异常绝不出现 LangGraph 默认的 ``"Error: ..."`` 文本。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from lgbaseline.lg1 import (
    LG1Config,
    build_lg1_agent,
    config_from_contract,
    derived_tools_fingerprint,
    load_contract,
    run_lg1,
)
from miniagent.agents.roles import TaskSpec
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.context import ToolContext
from miniagent.tools.registry import ToolRegistry
from miniagent.trace import TraceWriter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"


# ------------------------------------------------------------------ 假模型
#: 记录 ``bind_tools`` 时收到的 tool_choice（pydantic v2 会把字段从类命名空间移除，
#: 因此不能用 ``type(self).xxx`` 访问，必须用模块级容器）。
SEEN_TOOL_CHOICE: list[Any] = []


class ScriptedChatModel(BaseChatModel):
    """脚本化的假 chat model：按顺序吐出预设的 ``AIMessage``（可带 tool_calls）。

    ``bind_tools`` 被重写成「记录一下就返回自己」——``create_agent`` 会调用它，
    而 ``BaseChatModel.bind_tools`` 默认抛 ``NotImplementedError``。
    """

    script: list[Any] = []
    idx: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = self.script[self.idx % len(self.script)]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        SEEN_TOOL_CHOICE.append(kwargs.get("tool_choice"))
        return self


def _usage(inp: int, out: int, cache_read: int = 0) -> dict[str, Any]:
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": inp + out,
        "input_token_details": {"cache_read": cache_read},
    }


# ------------------------------------------------------------------ 夹具
def make_registry() -> ToolRegistry:
    reg = ToolRegistry(toolset_path=CONFIGS / "toolsets" / "task1_trackA.json")
    register_builtin_tools(reg, task="task1")
    return reg


def make_task() -> TaskSpec:
    return TaskSpec(
        task_id="t1",
        task_kind="task1",
        item={
            "idx": 0,
            "qa_words": ["问句A"],
            "qa_sents": ["问句B"],
            "que": "独在异乡为异客",
        },
        instruction="回答下面的问题",
    )


def make_config(**kwargs: Any) -> LG1Config:
    base = config_from_contract(role="solver_words", task_kind="task1", seed=20261101)
    data = {**base.__dict__, **kwargs}
    return LG1Config(**data)


def ctx_factory():
    return ToolContext(role="solver_words")


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ 契约
def test_sampling_and_budget_come_from_the_contract() -> None:
    contract = load_contract()
    cfg = config_from_contract(role="solver_words", task_kind="task1", seed=20261101)
    track_a = contract["sampling"]["trackA"]
    assert cfg.temperature == track_a["temperature"] == 0.2
    assert cfg.max_tokens == track_a["max_tokens"] == 512
    assert cfg.seed == 20261101
    assert cfg.max_llm_calls == contract["max_llm_calls"]["task1"] == 12
    assert config_from_contract(role="solver_task2", task_kind="task2").max_llm_calls == 8
    # recursion_limit 只是兜底，不是预算
    assert cfg.recursion_limit == 4 * cfg.max_llm_calls


# ------------------------------------------------------------------ 已知不对称
def test_model_side_tools_are_derived_by_langchain_and_differ_from_miniagent() -> None:
    """LG1 的固有代价：``create_agent`` 自行 bind tools → 模型侧数组不再是 MiniAgent 那份。"""
    reg = make_registry()
    fp = derived_tools_fingerprint(reg, role="solver_words", ctx_factory=ctx_factory)
    assert fp["identical"] is False
    assert fp["miniagent_sha256"] != fp["langchain_derived_sha256"]
    # 工具名集合相同（执行侧是同一批工具），但**派生源**不同
    mini_names = [s["function"]["name"] for s in fp["miniagent_tools"]]
    derived_names = [s["function"]["name"] for s in fp["langchain_derived_tools"]]
    assert mini_names == derived_names


def test_lg1_source_does_not_use_create_deep_agent() -> None:
    """§8.4：禁止 ``create_deep_agent``（预装摘要/记忆/子 agent，会污染对照）。"""
    source = (PROJECT_ROOT / "src" / "lgbaseline" / "lg1.py").read_text(encoding="utf-8")
    assert "create_deep_agent(" not in source
    assert "create_agent(" in source


# ------------------------------------------------------------------ 运行
def test_run_lg1_submits_and_counts_calls_and_tokens() -> None:
    reg = make_registry()
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "poem_structure",
                        "args": {"content": "独在异乡为异客，每逢佳节倍思亲。"},
                        "id": "c1",
                    }
                ],
                usage_metadata=_usage(100, 20),
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_answer",
                        "args": {
                            "idx": 0,
                            "ans_qa_words": {"问句A": "思乡"},
                            "ans_qa_sents": {},
                            "choose_id": "A",
                        },
                        "id": "c2",
                    }
                ],
                usage_metadata=_usage(150, 30, cache_read=7),
            ),
        ]
    )
    cfg = make_config()
    result = run(run_lg1(reg, task=make_task(), config=cfg, model=model))

    assert result.termination == "ok"
    assert result.llm_calls == 2
    assert result.tool_calls == 2
    assert result.prompt_tokens == 250
    assert result.completion_tokens == 50
    assert result.cached_tokens == 7  # cached 单列，不与 prompt_tokens 相加
    assert result.record["ans_qa_words"] == {"问句A": "思乡"}
    assert result.record["framework"] == "LG1"
    # 已知不对称被如实记录在结果里
    assert result.record["tools_identical_to_miniagent"] is False
    assert (
        result.record["tools_sha256_miniagent"]
        != result.record["tools_sha256_langchain_derived"]
    )
    assert any("已知不对称" in note for note in result.notes)


def test_budget_stops_exactly_after_max_llm_calls() -> None:
    """「最大步数」= LLM 调用次数：恰好在第 N 次调用之后停止（不是 super-step 数）。"""
    reg = make_registry()
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "poem_structure", "args": {"content": "x"}, "id": "c"}
                ],
            )
        ]
    )
    cfg = make_config(max_llm_calls=3)
    result = run(run_lg1(reg, task=make_task(), config=cfg, model=model))
    assert result.llm_calls == 3
    assert result.termination == "max_llm_calls"
    assert result.degraded is True


def test_terminal_tool_stops_the_agent_without_extra_llm_call() -> None:
    """``submit_answer`` 被接受后立即收敛——否则 LG1 会比 MiniAgent 多问一次。"""
    reg = make_registry()
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_answer",
                        "args": {
                            "idx": 0,
                            "ans_qa_words": {"问句A": "思乡"},
                            "ans_qa_sents": {},
                            "choose_id": "A",
                        },
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content="不该被调用"),
        ]
    )
    cfg = make_config()
    result = run(run_lg1(reg, task=make_task(), config=cfg, model=model))
    assert result.llm_calls == 1
    assert result.termination == "ok"


def test_tool_error_uses_miniagent_template_not_langgraph_default() -> None:
    """工具参数不合法时，observation 必须是 MiniAgent 的固定模板（``[TOOL_ERROR:...]``）。

    LangGraph 默认会写 ``"Error: ..."`` / ``"Error invoking tool ..."``——一旦出现，
    两套框架喂给模型的 observation 字节就不同，自纠行为与 token 成本都不可比。
    """
    reg = make_registry()
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "poem_structure",
                        "args": {"unknown_key": 1},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    cfg = make_config()
    seen: list[str] = []

    class CapturingModel(ScriptedChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
            for message in messages:
                if getattr(message, "type", "") == "tool":
                    seen.append(str(message.content))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    result = run(run_lg1(reg, task=make_task(), config=cfg, model=CapturingModel(script=model.script)))
    assert result.tool_calls == 1
    assert seen, "模型应该看到工具 observation"
    assert seen[0].startswith("[TOOL_ERROR:ARG_SCHEMA_ERROR]"), seen[0][:120]
    assert "Error:" not in seen[0]
    assert "Error invoking tool" not in seen[0]


def test_final_step_forces_named_submit_answer_tool_choice() -> None:
    """契约 ``tool_choice.final_step``：只剩最后一次调用时强制具名 ``submit_answer``。"""
    reg = make_registry()
    SEEN_TOOL_CHOICE.clear()
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "poem_structure", "args": {"content": "x"}, "id": "c1"}
                ],
            )
        ]
    )
    cfg = make_config(max_llm_calls=2)
    run(run_lg1(reg, task=make_task(), config=cfg, model=model))
    assert SEEN_TOOL_CHOICE, "create_agent 应当 bind_tools"
    assert SEEN_TOOL_CHOICE[-1] == {
        "type": "function",
        "function": {"name": "submit_answer"},
    }


def test_tool_error_middleware_renders_miniagent_template() -> None:
    """兜底路径：注册表之外的意外异常也必须渲染成 MiniAgent 的固定模板。"""
    from lgbaseline.lg1 import _ToolErrorMiddleware

    middleware = _ToolErrorMiddleware()

    class FakeRequest:
        tool_call = {"name": "poem_structure", "id": "c1", "args": {"content": "x"}}

    def boom(_request):
        raise RuntimeError("boom")

    out = middleware.wrap_tool_call(FakeRequest(), boom)
    assert out.content.startswith("[TOOL_ERROR:RUNTIME_ERROR]")
    assert "poem_structure" in out.content
    assert not out.content.startswith("Error:")


def test_budget_counter_works_in_async_mode() -> None:
    """回归：异步路径走 ``abefore_model``，只实现 ``after_model`` 会让计数器永不增长。

    症状是撞 ``recursion_limit``（``GraphRecursionError``）而不是按预算停止。
    """
    reg = make_registry()
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "poem_structure", "args": {"content": "x"}, "id": "c"}
                ],
            )
        ]
    )
    cfg = make_config(max_llm_calls=4)
    result = run(run_lg1(reg, task=make_task(), config=cfg, model=model))
    assert result.llm_calls == 4
    assert result.termination == "max_llm_calls"
    assert not any("GraphRecursionError" in note for note in result.notes)


def test_final_step_appends_budget_hint_as_user_message() -> None:
    """契约要求：预算提示只能作为 **user 消息** 追加，禁止改写 system prompt。"""
    reg = make_registry()
    seen: list[Any] = []

    class CapturingModel(ScriptedChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
            seen.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = CapturingModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "poem_structure", "args": {"content": "x"}, "id": "c1"}
                ],
            )
        ]
    )
    cfg = make_config(max_llm_calls=2, budget_hint="[BUDGET] 预算已尽")
    run(run_lg1(reg, task=make_task(), config=cfg, model=model))
    assert seen, "模型应当被调用"
    last = seen[-1]
    # LangChain 的 HumanMessage.type == "human"（OpenAI 角色名才是 "user"）
    users = [m for m in last if getattr(m, "type", "") == "human"]
    assert any("预算已尽" in str(m.content) for m in users)


def test_agent_uses_the_same_system_prompt_bytes_as_miniagent() -> None:
    """运行时断言：实际发给模型的 system 消息与 MiniAgent 的 prompt 文件逐字节相同。"""
    reg = make_registry()
    seen: list[str] = []

    class CapturingModel(ScriptedChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
            for message in messages:
                if getattr(message, "type", "") == "system":
                    seen.append(str(message.content))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = CapturingModel(script=[AIMessage(content="done")])
    cfg = make_config()
    run(run_lg1(reg, task=make_task(), config=cfg, model=model))
    expected = (CONFIGS / "prompts" / "solver_words.md").read_text(encoding="utf-8")
    assert seen and seen[0] == expected


def test_trace_spans_use_miniagent_schema(tmp_path: Path) -> None:
    """LG1 写出的 span 与 MiniAgent 的 span schema 同构（同一套名字与 gen_ai.* 属性）。"""
    reg = make_registry()
    writer = TraceWriter(tmp_path / "run", "r_lg1", tags=("p2", "trackA", "task1"))
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "poem_structure", "args": {"content": "x"}, "id": "c1"}
                ],
                usage_metadata=_usage(11, 3, cache_read=2),
            ),
            AIMessage(content="done", usage_metadata=_usage(12, 4)),
        ]
    )
    cfg = make_config()
    run(run_lg1(reg, task=make_task(), config=cfg, model=model, trace=writer))
    writer.close()

    spans = [
        json.loads(line)
        for line in (tmp_path / "run" / "spans.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    types = {s["type"] for s in spans}
    assert {"agent", "node", "llm", "tool"} <= types
    names = {s["name"] for s in spans}
    assert "invoke_agent solver_words" in names
    assert "chat qwen2.5-7b" in names
    assert any(n.startswith("execute_tool ") for n in names)
    assert any(n.startswith("invoke_workflow ") for n in names)

    llm_spans = [s for s in spans if s["type"] == "llm"]
    assert llm_spans
    for span in llm_spans:
        attrs = span["attributes"]
        assert attrs["gen_ai.operation.name"] == "chat"
        assert attrs["gen_ai.provider.name"]
        assert attrs["gen_ai.request.model"]
        assert attrs["miniagent.role"] == "solver_words"
        assert "miniagent.step" in attrs
    # cached 单列
    assert llm_spans[0]["attributes"]["gen_ai.usage.cache_read.input_tokens"] == 2
    assert llm_spans[0]["tokens"]["cached"] == 2
    assert llm_spans[0]["tokens"]["total"] == (
        llm_spans[0]["tokens"]["prompt"] + llm_spans[0]["tokens"]["completion"]
    )


def test_agent_graph_is_built_by_create_agent() -> None:
    reg = make_registry()
    cfg = make_config()
    agent = build_lg1_agent(
        reg, role="solver_words", ctx_factory=ctx_factory, config=cfg, model=ScriptedChatModel()
    )
    nodes = set(agent.get_graph().nodes)
    assert {"model", "tools"} <= nodes
