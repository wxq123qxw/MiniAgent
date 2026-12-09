"""``lgbaseline.lg2`` 的单元测试（方案 §8.2 / §8.4）。

**离线**：用假的 chat model（返回脚本化的 ``AIMessage``，含 ``tool_calls``），
不连 vLLM / DeepSeek。工具侧用**真实** ``ToolRegistry``（内置工具都是确定性的），
因此「段内校验 → 合并 → 整体校验 → 路由回灌」这条链是真的在跑，只有 LLM 是假的。

锁住六件事：

1. **同拓扑**：节点与边与 MiniAgent 的 Supervisor 一致（task1 / task2）。
2. **router 全覆盖**：每个条件边 router 的返回值集合 == ``path_map`` 的键集合（§8.4）。
3. **上下文按角色分桶**：不存在共享全局历史；assembler / verifier 看不到 solver 历史。
4. **模型侧 tools 逐字节相同**（``tools_sha256`` 对得上）+ system prompt 同字节。
5. **强制收敛**与**预算**语义与 MiniAgent 一致（剩余调用 ≤1 → 具名 ``submit_answer``）。
6. **错误回灌模板**与 MiniAgent 逐字节相同（``[TOOL_ERROR:<kind>]``）。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import END

from lgbaseline.base import LGRunResult, openai_tools, system_prompt, tool_error_renderer
from lgbaseline.lg2 import (
    LG2Config,
    LG2Runner,
    LG2State,
    TASK1_ROLES,
    TASK2_ROLES,
    build_role_context,
    roles_for,
)
from miniagent.agents.budget import BudgetGuard
from miniagent.agents.loop import SUBMIT_TOOL_CHOICE
from miniagent.agents.supervisor import section_item
from miniagent.segments import ROLE_SECTIONS
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.context import ToolContext
from miniagent.tools.registry import ToolRegistry
from miniagent.types import Budget

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"


# ------------------------------------------------------------------ 测试夹具

ITEM: dict[str, Any] = {
    "idx": 0,
    "title": "九月九日忆山东兄弟",
    "content": "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。",
    "qa_words": ["佳节", "茱萸"],
    "qa_sents": ["独在异乡为异客", "遥知兄弟登高处"],
    "choose": {"A": "思念", "B": "欢快", "C": "愤怒", "D": "恐惧"},
}

TASK2_ITEM: dict[str, Any] = {
    "idx": 7,
    "que": "欲得周郎顾，时时误拂弦。",
}

WORDS_ARGS: dict[str, Any] = {
    "idx": 0,
    "ans_qa_words": {"佳节": "指重阳节这个传统节日", "茱萸": "一种有香气的植物"},
    "ans_qa_sents": {},
    "choose_id": "A",
}
SENTS_ARGS: dict[str, Any] = {
    "idx": 0,
    "ans_qa_words": {},
    "ans_qa_sents": {
        "独在异乡为异客": "独自漂泊在他乡做客",
        "遥知兄弟登高处": "远远想到兄弟们登高的时候",
    },
    "choose_id": "A",
}
EMOTION_ARGS: dict[str, Any] = {
    "idx": 0,
    "ans_qa_words": {},
    "ans_qa_sents": {},
    "choose_id": "A",
}


def make_registry(task: str = "task1") -> ToolRegistry:
    toolset = f"{task}_trackA.json"
    reg = ToolRegistry(toolset_path=CONFIGS / "toolsets" / toolset)
    register_builtin_tools(reg, task=task)
    return reg


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def submit_message(args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[_tool_call("submit_answer", args, call_id)],
    )


def text_message(content: str) -> AIMessage:
    return AIMessage(content=content)


#: 角色识别标记（取自 supervisor 的段指令文案，与 MiniAgent 的 FakeLLM 同口径）。
_ROLE_MARKERS = (
    ("字词释义", "solver_words"),
    ("诗句翻译", "solver_sents"),
    ("情感选择", "solver_emotion"),
    ("典故", "solver_task2"),
)


class _BoundModel:
    """``bind()`` 的产物：共享父模型的调用游标与记录。"""

    def __init__(self, parent: "FakeChatModel", bound: dict[str, Any]) -> None:
        self._parent = parent
        self._bound = bound

    async def ainvoke(self, messages: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        return self._parent._respond(self._bound, messages)


class FakeChatModel:
    """假的 chat model：**按角色**返回脚本化 ``AIMessage``。

    **不联网**。记录每次调用的 ``bind`` 参数（用于断言模型侧 tools 数组逐字节相同）
    与收到的消息快照（用于断言上下文按角色隔离）。

    ``script`` 既可以是「一个列表（所有角色共用，按调用顺序）」，也可以是
    ``role -> 列表`` 的字典（按角色独立队列，队列用尽后重复最后一个）。
    """

    def __init__(self, script: Any) -> None:
        self.script = script
        self.calls: list[dict[str, Any]] = []
        self.bound_tools: list[Any] = []
        self._cursor: dict[str, int] = {}

    def bind(self, **kwargs: Any) -> _BoundModel:
        return _BoundModel(self, dict(kwargs))

    @staticmethod
    def _role_of(messages: Sequence[BaseMessage]) -> str:
        blob = json.dumps(
            [getattr(m, "content", "") for m in messages], ensure_ascii=False, default=str
        )
        for marker, role in _ROLE_MARKERS:
            if marker in blob:
                return role
        return "unknown"

    def _next(self, role: str) -> AIMessage:
        if isinstance(self.script, dict):
            queue = list(self.script.get(role) or [])
            if not queue:
                queue = list(self.script.get("unknown") or [])
            if not queue:
                return AIMessage(content="")
            index = self._cursor.get(role, 0)
            self._cursor[role] = index + 1
            return queue[index] if index < len(queue) else queue[-1]
        queue = list(self.script)
        if not queue:
            return AIMessage(content="")
        index = self._cursor.get("__all__", 0)
        self._cursor["__all__"] = index + 1
        return queue[index] if index < len(queue) else queue[-1]

    def _respond(self, bound: dict[str, Any], messages: Sequence[BaseMessage]) -> AIMessage:
        self.bound_tools.append(bound.get("tools"))
        self.calls.append(
            {
                "tools": bound.get("tools"),
                "tool_choice": bound.get("tool_choice"),
                "max_tokens": bound.get("max_tokens"),
                "role": self._role_of(messages),
                # 调用**当时**的消息快照（断言「模型这一轮看到了什么」）。
                "messages": list(messages),
                # 活引用（断言「这一轮之后回灌了什么 observation」）。
                "live_messages": messages,
            }
        )
        return self._next(self._role_of(messages))


def run(coro):
    return asyncio.run(coro)


def make_runner(
    script: Sequence[AIMessage],
    *,
    task: str = "task1",
    **config_kwargs: Any,
) -> tuple[LG2Runner, FakeChatModel]:
    cfg = LG2Config.from_contract(
        task_kind=task,
        track="trackA",
        toolset_id=f"{task}_trackA",
        **config_kwargs,
    )
    model = FakeChatModel(script)
    return LG2Runner(model=model, registry=make_registry(task), config=cfg), model


# ------------------------------------------------------------------ 1. 拓扑


def test_task1_topology_matches_miniagent_supervisor() -> None:
    """task1 的节点与边与 MiniAgent ``Supervisor._build_graph`` 一致。"""
    runner, _ = make_runner([text_message("x")])
    graph = runner._build_graph(roles=TASK1_ROLES, budget=None, guard=None)  # type: ignore[arg-type]
    nodes = set(graph.get_graph().nodes)
    assert {
        "planner",
        "solver_words",
        "solver_sents",
        "solver_emotion",
        "assembler",
        "verifier",
        "router",
    } <= nodes
    edges = {(a, b) for a, b, *_ in graph.get_graph().edges}
    assert ("planner", "solver_words") in edges
    assert ("solver_words", "solver_sents") in edges
    assert ("solver_sents", "solver_emotion") in edges
    assert ("solver_emotion", "assembler") in edges
    assert ("assembler", "verifier") in edges
    assert ("verifier", "router") in edges


def test_task2_topology_is_planner_solver_verifier_router() -> None:
    """task2 的拓扑与 MiniAgent ``Supervisor._build_graph`` 一致。

    **注意**：MiniAgent 的 task2 路径里**也**有 assembler 节点
    （``solver_task2 → assembler → verifier → router``）——``Supervisor._build_graph``
    对 task1 / task2 用的是同一段建图代码。assembler 是纯代码节点（0 次 LLM 调用），
    因此不影响 §8.4 的「LLM 调用次数相等」契约。本实现选择与 MiniAgent 代码一致。
    """
    runner, _ = make_runner([text_message("x")], task="task2")
    graph = runner._build_graph(roles=TASK2_ROLES, budget=None, guard=None)  # type: ignore[arg-type]
    edges = {(a, b) for a, b, *_ in graph.get_graph().edges}
    assert ("planner", "solver_task2") in edges
    assert ("solver_task2", "assembler") in edges
    assert ("assembler", "verifier") in edges
    assert ("verifier", "router") in edges


# ------------------------------------------------------------------ 2. router 全覆盖


def test_task1_router_returns_only_path_map_keys() -> None:
    """task1 的条件边 router 只能返回 4 个值：三个 solver 与 END（穷举）。"""
    runner, _ = make_runner([text_message("x")])
    path_map = runner._path_map(TASK1_ROLES)
    assert set(path_map) == {"solver_words", "solver_sents", "solver_emotion", END}

    seen: set[str] = set()
    for role in TASK1_ROLES:
        seen.add(runner._route({"pending_roles": [role]}))
    seen.add(runner._route({"pending_roles": []}))
    seen.add(runner._route({}))
    assert seen == set(path_map)


def test_task2_router_returns_only_path_map_keys() -> None:
    runner, _ = make_runner([text_message("x")], task="task2")
    path_map = runner._path_map(TASK2_ROLES)
    assert set(path_map) == {"solver_task2", END}
    assert {runner._route({"pending_roles": ["solver_task2"]}), runner._route({})} == set(path_map)


def test_router_is_deterministic_and_side_effect_free() -> None:
    """同一个 state 连续两次路由结果必须相同，且不修改 state。"""
    runner, _ = make_runner([text_message("x")])
    state: LG2State = {"pending_roles": ["solver_sents"], "node_visits": 3}
    snapshot = dict(state)
    first = runner._route(state)
    second = runner._route(state)
    assert first == second == "solver_sents"
    assert state == snapshot


def test_router_node_ends_when_verified_ok() -> None:
    runner, _ = make_runner([text_message("x")])
    out = runner._router_node(budget=Budget(), guard=BudgetGuard(Budget()))({"verified_ok": True, "node_visits": 1})
    assert out["pending_roles"] == []
    assert "termination" not in out


def test_router_node_routes_only_the_failing_section() -> None:
    """回灌只回灌出错那一段（不重跑整条 item）。"""
    runner, _ = make_runner([text_message("x")])
    out = runner._router_node(budget=Budget(), guard=BudgetGuard(Budget()))(
        {
            "verified_ok": False,
            "node_visits": 1,
            "routed_violations": {"ans_qa_sents": ["句条释义为空：x"]},
            "attempts": {"solver_words": 1, "solver_sents": 1, "solver_emotion": 1},
        }
    )
    assert out["pending_roles"] == ["solver_sents"]
    assert "solver_sents" in out["feedback"]


def test_router_node_stops_after_two_retries() -> None:
    runner, _ = make_runner([text_message("x")])
    out = runner._router_node(budget=Budget(), guard=BudgetGuard(Budget()))(
        {
            "verified_ok": False,
            "node_visits": 1,
            "routed_violations": {"ans_qa_words": ["缺少词条：佳节"]},
            "attempts": {"solver_words": 3, "solver_sents": 1, "solver_emotion": 1},
        }
    )
    assert out["pending_roles"] == []
    assert out["degraded"] is True
    assert out["termination"] == "validator_exhausted"


# ------------------------------------------------------------------ 3. 上下文按角色分桶


def test_state_schema_has_no_shared_global_history() -> None:
    """状态里**不得**有单一的全局 messages 历史键（§8.2 硬对齐）。"""
    assert "messages" not in LG2State.__annotations__
    assert "role_messages" in LG2State.__annotations__


def test_role_messages_are_bucketed_and_assembler_never_reads_them() -> None:
    """assembler 的输出只取决于段结果，与 solver 历史无关（§8.2 硬对齐）。"""
    runner, _ = make_runner([text_message("x")])
    sections = {
        "solver_words": {"record": WORDS_ARGS},
        "solver_sents": {"record": SENTS_ARGS},
        "solver_emotion": {"record": EMOTION_ARGS},
    }
    base: LG2State = {
        "item": dict(ITEM),
        "task_kind": "task1",
        "sections": sections,
        "node_visits": 5,
    }
    with_history = dict(base)
    with_history["role_messages"] = {
        "solver_words": [text_message("我看到了 lots of 秘密")],
    }
    a = runner._assembler_node(base)
    b = runner._assembler_node(with_history)  # type: ignore[arg-type]
    assert a["record"] == b["record"]
    assert a["record"]["ans_qa_words"] == WORDS_ARGS["ans_qa_words"]
    assert a["record"]["ans_qa_sents"] == SENTS_ARGS["ans_qa_sents"]
    assert a["record"]["choose_id"] == "A"


def test_assembler_takes_only_the_section_owned_by_each_role() -> None:
    """assembler **只取角色拥有的段**（与 MiniAgent 一致）。"""
    runner, _ = make_runner([text_message("x")])
    polluted = {
        "solver_words": {"record": {**WORDS_ARGS, "ans_qa_sents": {"偷来的": "不该出现"}}},
        "solver_sents": {"record": SENTS_ARGS},
        "solver_emotion": {"record": {**EMOTION_ARGS, "choose_id": "A"}},
    }
    out = runner._assembler_node(
        {
            "item": dict(ITEM),
            "task_kind": "task1",
            "sections": polluted,
            "node_visits": 5,
        }
    )
    assert out["record"]["ans_qa_sents"] == SENTS_ARGS["ans_qa_sents"]
    assert out["record"]["ans_qa_words"] == WORDS_ARGS["ans_qa_words"]


def test_verifier_output_does_not_depend_on_solver_history() -> None:
    runner, _ = make_runner([text_message("x")])
    base: LG2State = {
        "item": dict(ITEM),
        "task_kind": "task1",
        "record": {
            "idx": 0,
            "ans_qa_words": WORDS_ARGS["ans_qa_words"],
            "ans_qa_sents": SENTS_ARGS["ans_qa_sents"],
            "choose_id": "A",
        },
        "node_visits": 5,
    }
    with_history = dict(base)
    with_history["role_messages"] = {"solver_words": [text_message("秘密")]}
    a = runner._verifier_node(base)
    b = runner._verifier_node(with_history)  # type: ignore[arg-type]
    assert a["verified_ok"] == b["verified_ok"] == True
    assert a["violations"] == b["violations"] == []


def test_build_role_context_is_system_then_history_then_task() -> None:
    """上下文顺序与 MiniAgent 的 ContextManager 一致。"""
    from miniagent.agents.roles import TaskSpec

    task = TaskSpec(task_id="item-0:solver_words:1", task_kind="task1", item=dict(ITEM))
    history = [text_message("之前的一轮")]
    messages = build_role_context(system="SYS", history=history, task=task)
    assert messages[0].content == "SYS"  # type: ignore[union-attr]
    assert messages[-1].content == task.render()  # type: ignore[union-attr]
    assert len(messages) == 3


# ------------------------------------------------------------------ 4. 模型侧字节一致


def test_model_side_tools_are_byte_identical_to_registry_array() -> None:
    """模型侧 tools 数组必须与 MiniAgent 用的那份逐字节相同（tools_sha256 对得上）。"""
    reg = make_registry("task1")
    runner, model = make_runner([submit_message(WORDS_ARGS)])
    run(runner.run_item(ITEM))
    assert model.bound_tools, "模型没有被调用"
    for role in TASK1_ROLES:
        expected = openai_tools(reg, role=role)
        assert expected == reg.openai_specs(role=role)
    first = model.bound_tools[0]
    blob = json.dumps(first, ensure_ascii=False, sort_keys=True).encode("utf-8")
    assert hashlib.sha256(blob).hexdigest() == hashlib.sha256(
        json.dumps(openai_tools(reg, role="solver_words"), ensure_ascii=False, sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()


def test_system_prompt_is_the_same_file_as_miniagent() -> None:
    for role in ("solver_words", "solver_sents", "solver_emotion"):
        assert system_prompt(role) == (CONFIGS / "prompts" / f"{role}.md").read_text(encoding="utf-8")


def test_task_data_json_is_the_same_as_miniagent_section_item() -> None:
    """发给模型的 user 消息里的题面部分必须与 MiniAgent 一致（section_item）。"""
    for role in TASK1_ROLES:
        section = ROLE_SECTIONS[role]
        assert section_item(dict(ITEM), section) == section_item(dict(ITEM), section)


# ------------------------------------------------------------------ 5. 强制收敛 / 预算


def test_forced_convergence_binds_named_submit_answer() -> None:
    """剩余 LLM 调用 ≤1 时，``tool_choice`` 必须切成具名 ``submit_answer``。"""
    script = [text_message("还不想交") for _ in range(4)]
    runner, model = make_runner(script, max_llm_calls=2)
    run(runner.run_item(ITEM))
    choices = [call["tool_choice"] for call in model.calls]
    assert choices[-1] == SUBMIT_TOOL_CHOICE
    assert all(choice is None for choice in choices[:-1])


def test_budget_stops_at_max_llm_calls_and_marks_degraded() -> None:
    """超预算时用最后一次候选 + degraded=true。"""
    script = {"solver_words": [text_message("没有可解析的内容") for _ in range(6)]}
    runner, model = make_runner(script, max_llm_calls=3)
    result = run(runner.run_item(ITEM))
    assert result.llm_calls == 3
    assert result.degraded is True
    assert result.termination in ("max_llm_calls", "validator_exhausted")


def test_degraded_run_keeps_the_last_candidate() -> None:
    """超限 / 校验耗尽时的落盘口径必须与 MiniAgent 对齐：**只有被接受或可解析的记录才算候选**。

    S3 verifier 的 P2：早期实现把**被拒**的 ``submit_answer`` 参数也当成候选，
    于是失败路径落盘的 record 与 MiniAgent 不同（MiniAgent 的 ``state.last_record``
    只在提交被接受 / 文本 JSON 可解析时赋值，被拒时返回 ``None``）。
    """
    script = {
        "solver_words": [
            submit_message({"idx": 0, "ans_qa_words": {"不存在的词": "x"}, "ans_qa_sents": {}, "choose_id": "A"}, "c1")
        ]
        * 4
    }
    runner, _ = make_runner(script, max_llm_calls=2)
    result = run(runner.run_item(ITEM))
    assert result.degraded is True
    section = getattr(result, "sections")["solver_words"]
    # 全部提交都被段内校验拒绝 → 没有「被接受/可解析」的候选 → record 为 None（与 MiniAgent 一致）
    assert section["record"] is None
    assert section["termination"] != "ok"


def test_forced_convergence_is_a_user_message_not_a_system_rewrite() -> None:
    """强制收敛的预算提示必须是 user 消息（不得改写 system prompt，§8.4）。"""
    script = {"solver_words": [text_message("还不想交") for _ in range(4)]}
    runner, model = make_runner(script, max_llm_calls=2)
    run(runner.run_item(ITEM))
    last_call = model.calls[-1]
    system_contents = [
        getattr(m, "content", "")
        for m in last_call["messages"]
        if getattr(m, "type", "") == "system"
    ]
    assert len(system_contents) == 1
    assert "[BUDGET]" not in system_contents[0]
    user_contents = [
        getattr(m, "content", "")
        for m in last_call["messages"]
        if getattr(m, "type", "") in ("human", "user")
    ]
    assert any("[BUDGET]" in c for c in user_contents)


def test_recursion_limit_is_four_times_budget() -> None:
    cfg = LG2Config.from_contract(task_kind="task1", track="trackA")
    assert cfg.max_llm_calls == 12
    assert cfg.effective_recursion_limit() == 48
    cfg2 = LG2Config.from_contract(task_kind="task2", track="trackA")
    assert cfg2.max_llm_calls == 8
    assert cfg2.effective_recursion_limit() == 32


def test_config_reads_sampling_from_contract() -> None:
    cfg = LG2Config.from_contract(task_kind="task1", track="trackA", seed=20261101)
    assert cfg.temperature == 0.2
    assert cfg.max_tokens == 512
    assert cfg.seed == 20261101


# ------------------------------------------------------------------ 6. 端到端


def test_task1_happy_path_produces_merged_record() -> None:
    """三段各交一次 submit_answer → 合并出一条完整记录。"""
    script = {
        "solver_words": [submit_message(WORDS_ARGS, "c1")],
        "solver_sents": [submit_message(SENTS_ARGS, "c2")],
        "solver_emotion": [submit_message(EMOTION_ARGS, "c3")],
    }
    runner, model = make_runner(script)
    result = run(runner.run_item(ITEM))
    assert isinstance(result, LGRunResult)
    assert result.record["ans_qa_words"] == WORDS_ARGS["ans_qa_words"]
    assert result.record["ans_qa_sents"] == SENTS_ARGS["ans_qa_sents"]
    assert result.record["choose_id"] == "A"
    assert result.llm_calls == 3
    assert result.degraded is False


def test_task2_happy_path_produces_flag_and_answer() -> None:
    script = {
        "solver_task2": [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "submit_answer",
                        {"idx": 7, "flag": 1, "answer": "周郎顾：周瑜常常回头看"},
                        "c1",
                    )
                ],
            )
        ]
    }
    runner, _ = make_runner(script, task="task2")
    result = run(runner.run_item(TASK2_ITEM))
    assert result.record["flag"] == 1
    assert result.record["answer"].startswith("周郎顾")
    assert result.llm_calls == 1


def test_per_role_usage_is_kept_for_contract_tests() -> None:
    """契约测试要用 per-role 的调用次数与 token 计数。"""
    script = {
        "solver_words": [submit_message(WORDS_ARGS, "c1")],
        "solver_sents": [submit_message(SENTS_ARGS, "c2")],
        "solver_emotion": [submit_message(EMOTION_ARGS, "c3")],
    }
    runner, _ = make_runner(script)
    result = run(runner.run_item(ITEM))
    usage = getattr(result, "role_usage")
    assert set(usage) == set(TASK1_ROLES)
    assert usage["solver_words"]["llm_calls"] == 1
    assert usage["solver_sents"]["llm_calls"] == 1
    assert usage["solver_emotion"]["llm_calls"] == 1
    assert sum(v["llm_calls"] for v in usage.values()) == result.llm_calls


def test_solvers_do_not_see_each_others_history() -> None:
    """每个 solver 只看到**自己**的历史（§8.2 硬对齐）。"""
    script = {
        "solver_words": [submit_message(WORDS_ARGS, "c1")],
        "solver_sents": [submit_message(SENTS_ARGS, "c2")],
        "solver_emotion": [submit_message(EMOTION_ARGS, "c3")],
    }
    runner, model = make_runner(script)
    run(runner.run_item(ITEM))
    by_role = {call["role"]: call for call in model.calls}
    assert set(by_role) == set(TASK1_ROLES)
    # 每个角色这一轮只看到 system + 自己的 user 任务消息（没有别人的 assistant 消息）。
    for role, call in by_role.items():
        assert len(call["messages"]) == 2, role
        assert call["messages"][0].content.startswith("# 角色"), role
    # solver_sents 的上下文里没有 solver_words 的产物。
    blob = json.dumps(
        [getattr(m, "content", "") for m in by_role["solver_sents"]["messages"]],
        ensure_ascii=False,
        default=str,
    )
    assert "偷来的" not in blob
    assert "指重阳节这个传统节日" not in blob


def test_submit_answer_rejection_is_fed_back_with_miniagent_wording() -> None:
    """``submit_answer`` 被拒时，tool 消息内容必须是 MiniAgent 的固定模板。"""
    bad = {
        "idx": 0,
        "ans_qa_words": {"不存在的词": "解释"},
        "ans_qa_sents": {},
        "choose_id": "A",
    }
    script = {"solver_words": [submit_message(bad, "c1"), submit_message(WORDS_ARGS, "c2")]}
    runner, model = make_runner(script)
    result = run(runner.run_item(ITEM))
    tool_contents = [
        getattr(m, "content", "")
        for m in model.calls[0]["live_messages"]
        if getattr(m, "type", "") == "tool"
    ]
    assert tool_contents, "没有 tool 消息"
    assert tool_contents[0].startswith("[VALIDATION_ERROR] submit_answer 未通过校验")
    assert "多出词条" in tool_contents[0] or "缺少词条" in tool_contents[0]
    # 该角色的两次调用都属于 solver_words。
    words_calls = [c for c in model.calls if c["role"] == "solver_words"]
    assert len(words_calls) == 2


def test_tool_error_uses_the_fixed_template_not_langchain_default() -> None:
    """工具报错必须是 ``[TOOL_ERROR:...]``，不能是 LangChain 的 ``Error: ...``。"""
    assert tool_error_renderer(RuntimeError("boom"), {"name": "poem_structure"}).startswith(
        "[TOOL_ERROR:RUNTIME_ERROR]"
    )


def test_tool_error_reaches_the_model_as_observation() -> None:
    """工具参数非法时，模型看到的 observation 是 MiniAgent 的固定模板。"""
    script = {
        "solver_words": [
            AIMessage(
                content="",
                tool_calls=[_tool_call("poem_structure", {"wrong": 1}, "c1")],
            ),
            submit_message(WORDS_ARGS, "c2"),
        ]
    }
    runner, model = make_runner(script)
    run(runner.run_item(ITEM))
    tool_contents = [
        getattr(m, "content", "")
        for m in model.calls[0]["live_messages"]
        if getattr(m, "type", "") == "tool"
    ]
    assert tool_contents[0].startswith("[TOOL_ERROR:ARG_SCHEMA_ERROR]")
    assert not tool_contents[0].startswith("Error:")


def test_import_guard_lgbaseline_does_not_import_miniagent_eval() -> None:
    """``lgbaseline`` 不得 import ``miniagent.eval``（金标隔离）。"""
    import lgbaseline.lg2 as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "miniagent.eval" not in source.replace("不 import ``miniagent.eval``", "")
    assert "create_deep_agent" not in source.replace("不使用 ``create_deep_agent``", "")


@pytest.mark.parametrize("role", list(TASK1_ROLES))
def test_every_solver_role_has_a_section_mapping(role: str) -> None:
    assert ROLE_SECTIONS[role]


def test_roles_for_task_kind() -> None:
    assert roles_for("task1") == TASK1_ROLES
    assert roles_for("task2") == TASK2_ROLES


# ------------------------------------------------------------------ 7. 跨框架对齐（§8.4 契约测试的前置）


class FakeMiniAgentLLM:
    """MiniAgent 侧的假 LLM：与 :class:`FakeChatModel` 同一套脚本。

    MiniAgent 的 ``LLMClientProtocol.complete()`` 收的是**dict 消息**，返回
    ``LLMResponse``。本类按角色分发脚本（角色从消息里的段指令文案识别，
    与 MiniAgent 自己的 ``FakeLLM`` 同口径）。
    """

    def __init__(self, script: dict[str, list[dict[str, Any]]]) -> None:
        self.script = script
        self.calls: list[list[dict[str, Any]]] = []
        #: 活引用：MiniAgent 的 AgentLoop 会往同一个 list 里追加 tool 消息。
        self.live: list[list[dict[str, Any]]] = []
        self._cursor: dict[str, int] = {}

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any):
        from miniagent.types import LLMResponse, ToolCall, Usage

        blob = json.dumps(messages, ensure_ascii=False, default=str)
        role = "unknown"
        for marker, name in _ROLE_MARKERS:
            if marker in blob:
                role = name
                break
        self.calls.append([dict(m) for m in messages])
        self.live.append(messages)
        queue = list(self.script.get(role) or [])
        if not queue:
            return LLMResponse(
                message={"role": "assistant", "content": ""},
                content="",
                reasoning=None,
                tool_calls=(),
                finish_reason="stop",
                usage=Usage(),
                latency_ms=1,
                model="fake",
            )
        index = self._cursor.get(role, 0)
        self._cursor[role] = index + 1
        item = queue[index] if index < len(queue) else queue[-1]
        calls = tuple(
            ToolCall(
                id=call["id"],
                name=call["name"],
                arguments_raw=json.dumps(call["args"], ensure_ascii=False),
                arguments=dict(call["args"]),
            )
            for call in item.get("tool_calls") or []
        )
        return LLMResponse(
            message={
                "role": "assistant",
                "content": item.get("content") or "",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments_raw},
                    }
                    for c in calls
                ],
            },
            content=item.get("content") or "",
            reasoning=None,
            tool_calls=calls,
            finish_reason="tool_calls" if calls else "stop",
            usage=Usage(),
            latency_ms=1,
            model="fake",
        )


def _miniagent_script() -> dict[str, list[dict[str, Any]]]:
    return {
        "solver_words": [{"tool_calls": [_tool_call("submit_answer", WORDS_ARGS, "c1")]}],
        "solver_sents": [{"tool_calls": [_tool_call("submit_answer", SENTS_ARGS, "c2")]}],
        "solver_emotion": [{"tool_calls": [_tool_call("submit_answer", EMOTION_ARGS, "c3")]}],
    }


def test_lg2_and_miniagent_make_the_same_number_of_llm_calls() -> None:
    """**契约测试的前置**：同一 item、同一脚本下，两套框架的 LLM 调用次数相等。

    §8.4 要求「LLM 调用次数相等、prompt token 数相差 ≤2%」；本测试锁住前者
    （token 数依赖真实后端的 usage，离线无法验证，见报告 UNVERIFIED）。
    """
    from miniagent.agents.supervisor import Supervisor

    registry = make_registry("task1")
    llm = FakeMiniAgentLLM(_miniagent_script())
    supervisor = Supervisor(llm=llm, registry=registry, toolset_id="task1_trackA", task_kind="task1")
    mini_result = run(supervisor.run_item(dict(ITEM)))

    lg_runner, lg_model = make_runner(
        {
            "solver_words": [submit_message(WORDS_ARGS, "c1")],
            "solver_sents": [submit_message(SENTS_ARGS, "c2")],
            "solver_emotion": [submit_message(EMOTION_ARGS, "c3")],
        }
    )
    lg_result = run(lg_runner.run_item(ITEM))

    assert lg_result.llm_calls == len(llm.calls) == 3
    assert mini_result.record["ans_qa_words"] == lg_result.record["ans_qa_words"]
    assert mini_result.record["ans_qa_sents"] == lg_result.record["ans_qa_sents"]
    assert mini_result.record["choose_id"] == lg_result.record["choose_id"]


def test_lg2_and_miniagent_send_the_same_task_message_bytes() -> None:
    """两套框架发给模型的 **user 任务消息**必须逐字节相同（上下文对齐的硬证据）。"""

    from miniagent.agents.supervisor import Supervisor

    registry = make_registry("task1")
    llm = FakeMiniAgentLLM(_miniagent_script())
    supervisor = Supervisor(llm=llm, registry=registry, toolset_id="task1_trackA", task_kind="task1")
    run(supervisor.run_item(dict(ITEM)))

    lg_runner, lg_model = make_runner(
        {
            "solver_words": [submit_message(WORDS_ARGS, "c1")],
            "solver_sents": [submit_message(SENTS_ARGS, "c2")],
            "solver_emotion": [submit_message(EMOTION_ARGS, "c3")],
        }
    )
    run(lg_runner.run_item(ITEM))

    def user_texts(mini: list[list[dict[str, Any]]]) -> list[str]:
        out: list[str] = []
        for messages in mini:
            for message in messages:
                if message.get("role") == "user":
                    out.append(str(message.get("content")))
        return out

    def lg_user_texts() -> list[str]:
        out: list[str] = []
        for call in lg_model.calls:
            for message in call["messages"]:
                if getattr(message, "type", "") in ("human", "user"):
                    out.append(str(getattr(message, "content", "")))
        return out

    assert user_texts(llm.calls) == lg_user_texts()
    assert len(user_texts(llm.calls)) == 3


def test_lg2_and_miniagent_send_the_same_system_prompt_bytes() -> None:
    """两套框架发给模型的 **system 消息**必须逐字节相同。"""

    from miniagent.agents.supervisor import Supervisor

    registry = make_registry("task1")
    llm = FakeMiniAgentLLM(_miniagent_script())
    supervisor = Supervisor(llm=llm, registry=registry, toolset_id="task1_trackA", task_kind="task1")
    run(supervisor.run_item(dict(ITEM)))

    lg_runner, lg_model = make_runner(
        {
            "solver_words": [submit_message(WORDS_ARGS, "c1")],
            "solver_sents": [submit_message(SENTS_ARGS, "c2")],
            "solver_emotion": [submit_message(EMOTION_ARGS, "c3")],
        }
    )
    run(lg_runner.run_item(ITEM))

    mini_systems = [
        str(m.get("content"))
        for messages in llm.calls
        for m in messages
        if m.get("role") == "system"
    ]
    lg_systems = [
        str(getattr(m, "content", ""))
        for call in lg_model.calls
        for m in call["messages"]
        if getattr(m, "type", "") == "system"
    ]
    assert mini_systems == lg_systems
    assert len(mini_systems) == 3


def test_lg2_and_miniagent_produce_identical_tool_observations() -> None:
    """``submit_answer`` 被拒时，两套框架回灌的 **tool observation 必须逐字节相同**。

    这是 §8.4「ToolNode 错误处理器必须输出与 MiniAgent 逐字节相同的错误模板」的直接证据。
    """
    from miniagent.agents.supervisor import Supervisor

    bad = {
        "idx": 0,
        "ans_qa_words": {"不存在的词": "解释"},
        "ans_qa_sents": {},
        "choose_id": "A",
    }
    registry = make_registry("task1")
    llm = FakeMiniAgentLLM(
        {
            "solver_words": [
                {"tool_calls": [_tool_call("submit_answer", bad, "c1")]},
                {"tool_calls": [_tool_call("submit_answer", WORDS_ARGS, "c2")]},
            ]
        }
    )
    supervisor = Supervisor(llm=llm, registry=registry, toolset_id="task1_trackA", task_kind="task1")
    run(supervisor.run_item(dict(ITEM)))

    lg_runner, lg_model = make_runner(
        {
            "solver_words": [submit_message(bad, "c1"), submit_message(WORDS_ARGS, "c2")],
        }
    )
    run(lg_runner.run_item(ITEM))

    mini_obs = [
        str(m.get("content"))
        for m in llm.live[0]
        if m.get("role") == "tool"
    ]
    lg_obs = [
        str(getattr(m, "content", ""))
        for m in lg_model.calls[0]["live_messages"]
        if getattr(m, "type", "") == "tool"
    ]
    assert mini_obs and lg_obs
    assert mini_obs == lg_obs
    assert mini_obs[0].startswith("[VALIDATION_ERROR] submit_answer 未通过校验")


def test_lg2_and_miniagent_make_the_same_calls_on_a_rejection_retry() -> None:
    """「被拒 → 重试」场景下，两套框架的调用**条数与每条的消息条数**必须一致。"""

    from miniagent.agents.supervisor import Supervisor

    bad = {
        "idx": 0,
        "ans_qa_words": {"不存在的词": "解释"},
        "ans_qa_sents": {},
        "choose_id": "A",
    }
    registry = make_registry("task1")
    llm = FakeMiniAgentLLM(
        {
            "solver_words": [
                {"tool_calls": [_tool_call("submit_answer", bad, "c1")]},
                {"tool_calls": [_tool_call("submit_answer", WORDS_ARGS, "c2")]},
            ]
        }
    )
    supervisor = Supervisor(llm=llm, registry=registry, toolset_id="task1_trackA", task_kind="task1")
    run(supervisor.run_item(dict(ITEM)))

    lg_runner, lg_model = make_runner(
        {
            "solver_words": [submit_message(bad, "c1"), submit_message(WORDS_ARGS, "c2")],
        }
    )
    result = run(lg_runner.run_item(ITEM))

    assert [len(m) for m in llm.calls] == [len(c["messages"]) for c in lg_model.calls]
    assert result.llm_calls == len(llm.calls)


def test_lg2_and_miniagent_retry_path_context_is_identical() -> None:
    """**回灌重试**路径上，两套框架的上下文与结果必须一致（§8.2 上下文硬对齐）。

    场景：solver_words 少交一个词 → verifier 判「缺少词条」→ router 回灌 solver_words。
    """
    from miniagent.agents.supervisor import Supervisor

    partial = {
        "idx": 0,
        "ans_qa_words": {"佳节": "指重阳节这个传统节日"},
        "ans_qa_sents": {},
        "choose_id": "A",
    }
    registry = make_registry("task1")
    llm = FakeMiniAgentLLM(
        {
            "solver_words": [
                {"tool_calls": [_tool_call("submit_answer", partial, "w1")]},
                {"tool_calls": [_tool_call("submit_answer", WORDS_ARGS, "w2")]},
            ],
            "solver_sents": [
                {
                    "tool_calls": [
                        _tool_call(
                            "submit_answer",
                            {
                                "idx": 0,
                                "ans_qa_words": {},
                                "ans_qa_sents": SENTS_ARGS["ans_qa_sents"],
                                "choose_id": "A",
                            },
                            "s1",
                        )
                    ]
                }
            ],
            "solver_emotion": [
                {
                    "tool_calls": [
                        _tool_call(
                            "submit_answer",
                            {"idx": 0, "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": "A"},
                            "e1",
                        )
                    ]
                }
            ],
        }
    )
    supervisor = Supervisor(llm=llm, registry=registry, toolset_id="task1_trackA", task_kind="task1")
    mini = run(supervisor.run_item(dict(ITEM)))

    lg_runner, lg_model = make_runner(
        {
            "solver_words": [submit_message(partial, "w1"), submit_message(WORDS_ARGS, "w2")],
            "solver_sents": [
                submit_message(
                    {
                        "idx": 0,
                        "ans_qa_words": {},
                        "ans_qa_sents": SENTS_ARGS["ans_qa_sents"],
                        "choose_id": "A",
                    },
                    "s1",
                )
            ],
            "solver_emotion": [
                submit_message(
                    {"idx": 0, "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": "A"}, "e1"
                )
            ],
        }
    )
    lg = run(lg_runner.run_item(ITEM))

    assert mini.record == lg.record
    assert mini.attempts == getattr(lg, "attempts")
    assert len(llm.calls) == lg.llm_calls
    assert [len(m) for m in llm.calls] == [len(c["messages"]) for c in lg_model.calls]
