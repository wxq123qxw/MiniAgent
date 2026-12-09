"""消融开关的回归测试（预注册 §2 的 6 个消融里需要专门开关的两个）。

- ``ABL_NO_VERIFIER`` → ``Supervisor(enable_verifier=False)``：整体校验短路，router 不再回灌，
  但**段内校验仍在**（``submit_answer`` 照常拒绝错键），因此该消融不是空操作。
- ``ABL_TOOL_CHOICE_AUTO_FINAL`` → ``Supervisor(force_convergence=False)``：
  预算只剩 1 次调用时**不再**把 ``tool_choice`` 强制成具名 ``submit_answer``、也不再追加预算提示。

两个开关都必须**真的改变行为**——否则消融就是空操作，报告会误导。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from miniagent.agents.supervisor import Supervisor
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.registry import ToolRegistry
from miniagent.types import Budget, LLMResponse, ToolCall, Usage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"

ITEM: dict[str, Any] = {
    "idx": 0,
    "title": "九月九日忆山东兄弟",
    "content": "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。",
    "qa_words": ["佳节", "茱萸"],
    "qa_sents": ["独在异乡为异客", "遥知兄弟登高处"],
    "choose": {"A": "思念", "B": "欢快", "C": "愤怒", "D": "恐惧"},
}
GOOD_WORDS = {"佳节": "指重阳节这个传统节日", "茱萸": "一种有香气的植物"}
GOOD_SENTS = {"独在异乡为异客": "独自漂泊在他乡做客", "遥知兄弟登高处": "远远想到兄弟们登高的时候"}

_ROLE_MARKERS = (
    ("字词释义", "solver_words"),
    ("诗句翻译", "solver_sents"),
    ("情感选择", "solver_emotion"),
)


class FakeLLM:
    """按角色返回脚本化响应，并**记录每次调用的 kwargs**（消融要看 tool_choice）。"""

    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: dict[str, int] = {}
        self.kwargs_log: list[dict[str, Any]] = []
        self.messages_log: list[list[dict[str, Any]]] = []

    def _role_of(self, messages: list[dict[str, Any]]) -> str:
        blob = json.dumps(messages, ensure_ascii=False)
        for marker, role in _ROLE_MARKERS:
            if marker in blob:
                return role
        return "unknown"

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        role = self._role_of(messages)
        n = self.calls.get(role, 0)
        self.calls[role] = n + 1
        self.kwargs_log.append(dict(kwargs))
        self.messages_log.append([dict(m) for m in messages])
        queue = self.script.get(role) or ["没有可解析的内容"]
        item = queue[n] if n < len(queue) else queue[-1]
        usage = Usage(prompt_tokens=10, completion_tokens=5)
        if isinstance(item, str):
            return LLMResponse(
                message={"role": "assistant", "content": item},
                content=item,
                reasoning=None,
                tool_calls=(),
                finish_reason="stop",
                usage=usage,
                latency_ms=1,
                model="fake",
            )
        raw = json.dumps(item, ensure_ascii=False)
        call_id = f"call_{role}_{n}"
        return LLMResponse(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "submit_answer", "arguments": raw}}
                ],
            },
            content=None,
            reasoning=None,
            tool_calls=(ToolCall(id=call_id, name="submit_answer", arguments_raw=raw, arguments=item),),
            finish_reason="tool_calls",
            usage=usage,
            latency_ms=1,
            model="fake",
        )


def make_registry() -> ToolRegistry:
    reg = ToolRegistry(toolset_path=CONFIGS / "toolsets" / "task1_trackA.json")
    register_builtin_tools(reg, task="task1")
    return reg


def make_supervisor(llm: FakeLLM, **kwargs: Any) -> Supervisor:
    return Supervisor(
        llm=llm,
        registry=make_registry(),
        toolset_id="task1_trackA",
        task_kind="task1",
        **kwargs,
    )


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def words_call() -> dict[str, Any]:
    return {"idx": 0, "ans_qa_words": GOOD_WORDS, "ans_qa_sents": {}, "choose_id": "A"}


def sents_call() -> dict[str, Any]:
    return {"idx": 0, "ans_qa_words": {}, "ans_qa_sents": GOOD_SENTS, "choose_id": "A"}


def emotion_call() -> dict[str, Any]:
    return {"idx": 0, "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": "A"}


def test_no_verifier_ablation_disables_retry_but_keeps_segment_validation() -> None:
    """关掉 Verifier：坏段**不再被回灌**，但段内校验仍会拒绝错键（不是空操作）。"""
    llm = FakeLLM(
        {
            "solver_words": [words_call()],
            # 句段一直交不可解析的文本 → 有 Verifier 时会被回灌；关掉后不重试
            "solver_sents": ["这不是 JSON"],
            "solver_emotion": [emotion_call()],
        }
    )
    result = run(make_supervisor(llm, enable_verifier=False).run_item(ITEM))

    assert result.attempts["solver_sents"] == 1  # 没有回灌
    assert "ans_qa_sents" in result.missing_parts
    assert result.termination == "ok"
    assert llm.calls["solver_words"] == 1
    assert llm.calls["solver_emotion"] == 1


def test_verifier_on_by_default_reprocesses_the_same_script() -> None:
    """对照组：同样的脚本在默认（开 Verifier）下会被回灌，证明上面的消融确实改变了行为。"""
    llm = FakeLLM(
        {
            "solver_words": [words_call()],
            "solver_sents": ["这不是 JSON", "还不是 JSON", "依然不是 JSON", sents_call()],
            "solver_emotion": [emotion_call()],
        }
    )
    result = run(make_supervisor(llm).run_item(ITEM))
    assert result.attempts["solver_sents"] == 2
    assert result.record["ans_qa_sents"] == GOOD_SENTS


def test_force_convergence_ablation_stops_named_tool_choice_and_hint() -> None:
    """关掉强制收敛：最后一步不再强制具名 submit_answer，也不再追加预算提示 user 消息。"""
    script = {
        "solver_words": [words_call()],
        "solver_sents": [sents_call()],
        "solver_emotion": [emotion_call()],
    }

    on = FakeLLM(script)
    run(make_supervisor(on, budget_factory=lambda: Budget(max_llm_calls=2)).run_item(ITEM))
    forced_on = [
        kw.get("tool_choice")
        for kw in on.kwargs_log
        if isinstance(kw.get("tool_choice"), dict)
    ]
    assert forced_on, "默认配置下应当出现具名 tool_choice"
    hints_on = [
        m
        for msgs in on.messages_log
        for m in msgs
        if m.get("role") == "user" and "[BUDGET]" in str(m.get("content", ""))
    ]
    assert hints_on, "默认配置下应当追加预算提示 user 消息"

    off = FakeLLM(script)
    run(
        make_supervisor(
            off, budget_factory=lambda: Budget(max_llm_calls=2), force_convergence=False
        ).run_item(ITEM)
    )
    forced_off = [
        kw.get("tool_choice")
        for kw in off.kwargs_log
        if isinstance(kw.get("tool_choice"), dict)
    ]
    assert not forced_off, "关掉强制收敛后不应再出现具名 tool_choice"
    hints_off = [
        m
        for msgs in off.messages_log
        for m in msgs
        if m.get("role") == "user" and "[BUDGET]" in str(m.get("content", ""))
    ]
    assert not hints_off, "关掉强制收敛后不应再追加预算提示"
