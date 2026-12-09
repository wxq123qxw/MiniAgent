"""重试路径的**历史记账 parity**测试（S3 verifier 指出的「重试历史重复膨胀」修复）。

**缺陷（S3 verifier 独立核实）**::

    supervisor 每段跑完调 memory.record(role, loop.last_messages)
    loop.last_messages = 本次运行的**完整**消息序列（含 memory 注入的历史）
    ⇒ 重试那一轮会把上一轮的历史**再写一遍** ⇒ 角色桶每重试一次翻一倍

真实损害：角色桶**无界增长**；``ContextManager`` 只发最近 K=4 轮，重复内容把窗口占满、
挤掉本该保留的不同轮次（**发出**的 token 会饱和——更早轮次进 ≤300 字摘要，
所以不是「prompt token 二次增长」）。

**修复**：MiniAgent 只回写**本轮新增**的消息（``AgentLoop.last_new_messages``），
``lgbaseline/lg2.py`` 的 ``final_history`` 记账**同步**改成同一口径，
两侧在重试路径上仍然逐字节一致。

本文件锁住三件事：

1. **不再翻倍**：同一角色被回灌一次后，角色桶是 2 轮 / 4 条消息，
   **不是** 3 轮 / 6 条消息（修复前：首轮被写了两遍）。
2. **两侧桶一致**：MiniAgent 的 ``Memory`` 桶与 LG2 的 ``role_messages`` 桶等长、逐条对应。
3. **prompt 逐字节一致**：两侧发给模型的**每一轮**消息序列逐字节相同。

**离线**：两侧都用假模型（脚本化的 tool_calls），工具侧用**真实** ``ToolRegistry``。
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage

from lgbaseline.lg2 import LG2Config, LG2Runner
from miniagent.agents.supervisor import Supervisor
from miniagent.memory.store import Memory
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.registry import ToolRegistry
from miniagent.types import LLMResponse, ToolCall, Usage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"

#: 本题：情感选项**故意**不含 D —— 让 solver_emotion 交 "D" 时
#: 段内校验通过（字母在 A/B/C/D 内）但整体校验失败
#: （``choose_id 'D' 不在本题选项``）→ 触发 **verifier → router → 回灌 solver_emotion**。
ITEM: dict[str, Any] = {
    "idx": 0,
    "title": "九月九日忆山东兄弟",
    "content": "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。",
    "qa_words": ["佳节", "茱萸"],
    "qa_sents": ["独在异乡为异客", "遥知兄弟登高处"],
    "choose": {"A": "思念", "B": "欢快", "C": "愤怒"},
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
EMOTION_BAD_ARGS: dict[str, Any] = {
    "idx": 0,
    "ans_qa_words": {},
    "ans_qa_sents": {},
    "choose_id": "D",
}
EMOTION_OK_ARGS: dict[str, Any] = {
    "idx": 0,
    "ans_qa_words": {},
    "ans_qa_sents": {},
    "choose_id": "A",
}

_ROLE_RE = re.compile(r"item-\d+:([a-z_]+):\d+")


def make_registry(task: str = "task1") -> ToolRegistry:
    reg = ToolRegistry(toolset_path=CONFIGS / "toolsets" / f"{task}_trackA.json")
    register_builtin_tools(reg, task=task)
    return reg


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _role_of(text: str) -> str:
    """从消息正文里解析角色名（两侧的 task_id 都是 ``item-N:<role>:<attempt>``）。"""
    match = _ROLE_RE.search(text)
    return match.group(1) if match else "unknown"


# ------------------------------------------------------------------ 假模型


class _MiniLLM:
    """MiniAgent 侧的假 LLM（收 dict 消息、返回 ``LLMResponse``）。"""

    def __init__(self, script: dict[str, list[dict[str, Any]]]) -> None:
        self.script = script
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []
        self._cursor: dict[str, int] = {}

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        blob = json.dumps(messages, ensure_ascii=False, default=str)
        role = _role_of(blob)
        self.calls.append((role, [dict(m) for m in messages]))
        queue = list(self.script.get(role) or [])
        if not queue:
            raise AssertionError(f"角色 {role} 没有脚本")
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


class _LGBound:
    def __init__(self, parent: "_LGModel", bound: dict[str, Any]) -> None:
        self._parent = parent
        self._bound = bound

    async def ainvoke(self, messages: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        return self._parent._respond(self._bound, messages)


class _LGModel:
    """LG2 侧的假 chat model（返回脚本化的 ``AIMessage``）。"""

    def __init__(self, script: dict[str, list[AIMessage]]) -> None:
        self.script = script
        self.calls: list[tuple[str, list[BaseMessage]]] = []
        self._cursor: dict[str, int] = {}

    def bind(self, **kwargs: Any) -> _LGBound:
        return _LGBound(self, dict(kwargs))

    def _respond(self, bound: dict[str, Any], messages: Sequence[BaseMessage]) -> AIMessage:
        blob = json.dumps(
            [str(getattr(m, "content", "")) for m in messages], ensure_ascii=False, default=str
        )
        role = _role_of(blob)
        self.calls.append((role, list(messages)))
        queue = list(self.script.get(role) or [])
        if not queue:
            raise AssertionError(f"角色 {role} 没有脚本")
        index = self._cursor.get(role, 0)
        self._cursor[role] = index + 1
        return queue[index] if index < len(queue) else queue[-1]


# ------------------------------------------------------------------ 归一化


def _canon(value: Any) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:  # noqa: BLE001 - 不是 JSON 就按原样
            return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _norm_mini(messages: Sequence[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """MiniAgent 的 dict 消息 → 可比对的元组序列。"""
    out: list[tuple[Any, ...]] = []
    for message in messages:
        role = {"assistant": "ai", "user": "human"}.get(
            str(message.get("role")), str(message.get("role"))
        )
        content = message.get("content")
        calls = tuple(
            (
                str(call.get("id")),
                str((call.get("function") or {}).get("name")),
                _canon((call.get("function") or {}).get("arguments")),
            )
            for call in (message.get("tool_calls") or [])
        )
        out.append(
            (role, "" if content is None else str(content), calls, message.get("tool_call_id"))
        )
    return out


def _norm_lg(messages: Sequence[BaseMessage]) -> list[tuple[Any, ...]]:
    """LG2 的 ``BaseMessage`` → 可比对的元组序列（与 :func:`_norm_mini` 同构）。"""
    out: list[tuple[Any, ...]] = []
    for message in messages:
        role = str(getattr(message, "type", ""))
        content = getattr(message, "content", "")
        calls = tuple(
            (str(call.get("id")), str(call.get("name")), _canon(call.get("args")))
            for call in (getattr(message, "tool_calls", None) or [])
        )
        out.append(
            (
                role,
                "" if content is None else str(content),
                calls,
                getattr(message, "tool_call_id", None),
            )
        )
    return out


# ------------------------------------------------------------------ 场景


@dataclass
class _Both:
    """一次「同一 item、同一脚本」的双框架运行结果。"""

    mini: Any
    memory: Memory
    mini_calls: list[tuple[str, list[dict[str, Any]]]] = field(default_factory=list)
    lg: Any = None
    lg_calls: list[tuple[str, list[BaseMessage]]] = field(default_factory=list)

    def mini_role_calls(self, role: str) -> list[list[dict[str, Any]]]:
        return [messages for name, messages in self.mini_calls if name == role]

    def lg_role_calls(self, role: str) -> list[list[BaseMessage]]:
        return [messages for name, messages in self.lg_calls if name == role]


def _mini_script() -> dict[str, list[dict[str, Any]]]:
    return {
        "solver_words": [{"tool_calls": [_call("submit_answer", WORDS_ARGS, "w1")]}],
        "solver_sents": [{"tool_calls": [_call("submit_answer", SENTS_ARGS, "s1")]}],
        # 第一次交 D（段内通过、整体失败 → 回灌），第二次交 A（整体通过）。
        "solver_emotion": [
            {"tool_calls": [_call("submit_answer", EMOTION_BAD_ARGS, "e1")]},
            {"tool_calls": [_call("submit_answer", EMOTION_OK_ARGS, "e2")]},
        ],
    }


def _lg_script() -> dict[str, list[AIMessage]]:
    return {
        "solver_words": [
            AIMessage(content="", tool_calls=[_call("submit_answer", WORDS_ARGS, "w1")])
        ],
        "solver_sents": [
            AIMessage(content="", tool_calls=[_call("submit_answer", SENTS_ARGS, "s1")])
        ],
        "solver_emotion": [
            AIMessage(content="", tool_calls=[_call("submit_answer", EMOTION_BAD_ARGS, "e1")]),
            AIMessage(content="", tool_calls=[_call("submit_answer", EMOTION_OK_ARGS, "e2")]),
        ],
    }


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _run_both() -> _Both:
    """跑同一个 item 的两套框架（同一脚本、同一题面）。"""
    memory = Memory(roles=("solver_words", "solver_sents", "solver_emotion"))
    llm = _MiniLLM(_mini_script())
    supervisor = Supervisor(
        llm=llm,
        registry=make_registry("task1"),
        toolset_id="task1_trackA",
        task_kind="task1",
        memory_factory=lambda roles: memory,
    )
    mini = _run(supervisor.run_item(dict(ITEM)))

    cfg = LG2Config.from_contract(
        task_kind="task1", track="trackA", toolset_id="task1_trackA"
    )
    lg_model = _LGModel(_lg_script())
    lg_runner = LG2Runner(model=lg_model, registry=make_registry("task1"), config=cfg)
    lg = _run(lg_runner.run_item(dict(ITEM)))
    return _Both(
        mini=mini,
        memory=memory,
        mini_calls=list(llm.calls),
        lg=lg,
        lg_calls=list(lg_model.calls),
    )


# ------------------------------------------------------------------ 测试


def test_the_scenario_actually_triggers_one_section_refeed() -> None:
    """前置断言：solver_emotion 确实被**回灌了一次**（否则下面的测试是空跑）。"""
    both = _run_both()
    assert both.mini.attempts["solver_emotion"] == 2
    assert both.mini.attempts["solver_words"] == 1
    assert len(both.mini_role_calls("solver_emotion")) == 2
    assert len(both.lg_role_calls("solver_emotion")) == 2


def test_retry_does_not_duplicate_history_in_the_role_bucket() -> None:
    """**核心断言**：回灌一次后，角色桶**不再翻倍**。

    solver_emotion 被回灌一次 → 桶里应是「首轮 1 轮 + 回灌轮 1 轮 = 2 轮 / 4 条消息」；
    修复前是 3 轮 / 6 条消息（首轮被写了两遍）。
    """
    both = _run_both()
    bucket = both.memory.messages("solver_emotion")
    assert [m.get("role") for m in bucket] == ["assistant", "tool", "assistant", "tool"]
    assert len(bucket) == 4
    # 没有重复：两次 assistant 的 tool_call_id 必须不同（首轮 e1、回灌 e2）。
    assistant_ids = [
        str((call or {}).get("id"))
        for m in bucket
        if m.get("role") == "assistant"
        for call in (m.get("tool_calls") or [])
    ]
    assert assistant_ids == ["e1", "e2"]
    # 其它段各跑一次，桶里只有 1 轮。
    assert len(both.memory.messages("solver_words")) == 2
    assert len(both.memory.messages("solver_sents")) == 2


def test_retry_history_parity_between_miniagent_and_lg2() -> None:
    """两侧的角色桶**等长**且逐条对应（MiniAgent 与 LG2 同一个 commit 改）。"""
    both = _run_both()
    mini_bucket = both.memory.messages("solver_emotion")
    lg_bucket = list(getattr(both.lg, "role_messages", {}).get("solver_emotion") or [])

    assert len(mini_bucket) == len(lg_bucket) == 4
    assert [str(m.get("role")) for m in mini_bucket] == ["assistant", "tool", "assistant", "tool"]
    assert [str(getattr(m, "type", "")) for m in lg_bucket] == ["ai", "tool", "ai", "tool"]
    # 逐条内容对应（observation / assistant 正文一致）。
    for mini_message, lg_message in zip(mini_bucket, lg_bucket):
        assert str(mini_message.get("content") or "") == str(
            getattr(lg_message, "content", "") or ""
        )


def test_retry_prompt_bytes_are_identical_between_the_two_frameworks() -> None:
    """两侧发给模型的 **prompt 逐字节一致**（首轮 + 回灌轮）。"""
    both = _run_both()
    mini_calls = both.mini_role_calls("solver_emotion")
    lg_calls = both.lg_role_calls("solver_emotion")
    assert len(mini_calls) == 2 == len(lg_calls)
    for mini_messages, lg_messages in zip(mini_calls, lg_calls):
        assert _norm_mini(mini_messages) == _norm_lg(lg_messages)
