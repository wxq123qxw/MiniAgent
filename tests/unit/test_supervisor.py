"""Supervisor 编排的单元测试（方案 §7.8）。

不联网、不连真实后端：用 ``FakeLLM`` 按角色返回脚本化的 ``submit_answer`` 调用或纯文本，
工具侧用**真实** ``ToolRegistry``（内置工具都是确定性的），因此「段内校验 → 合并 → 整体校验
→ 路由回灌」这条链是真的在跑，只有 LLM 是假的。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from miniagent.agents.supervisor import (
    Supervisor,
    section_item,
    violation_section,
)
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
GOOD_SENTS = {
    "独在异乡为异客": "独自漂泊在他乡做客",
    "遥知兄弟登高处": "远远想到兄弟们登高的时候",
}

#: 角色识别标记（取自 supervisor 的段指令文案）。
_ROLE_MARKERS = (
    ("字词释义", "solver_words"),
    ("诗句翻译", "solver_sents"),
    ("情感选择", "solver_emotion"),
    ("典故", "solver_task2"),
)


class FakeLLM:
    """按角色返回脚本化响应；``script[role]`` 是逐次调用的返回值队列。

    队列元素：``dict`` → 一次 ``submit_answer`` 工具调用；``str`` → 纯文本回复（走兜底路径）。
    队列用尽后重复最后一个元素。
    """

    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: dict[str, int] = {}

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
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "submit_answer", "arguments": raw},
                    }
                ],
            },
            content=None,
            reasoning=None,
            tool_calls=(
                ToolCall(id=call_id, name="submit_answer", arguments_raw=raw, arguments=item),
            ),
            finish_reason="tool_calls",
            usage=usage,
            latency_ms=1,
            model="fake",
        )


def make_registry(task: str = "task1") -> ToolRegistry:
    toolset = CONFIGS / "toolsets" / f"{task}_trackA.json"
    registry = ToolRegistry(toolset_path=toolset)
    register_builtin_tools(registry, task=task)
    return registry


def make_supervisor(
    llm: FakeLLM,
    *,
    task_kind: str = "task1",
    budget_factory=None,
    max_section_retries: int = 2,
) -> Supervisor:
    return Supervisor(
        llm=llm,
        registry=make_registry("task2" if task_kind == "task2" else "task1"),
        toolset_id="task2_trackA" if task_kind == "task2" else "task1_trackA",
        task_kind=task_kind,
        max_section_retries=max_section_retries,
        budget_factory=budget_factory,
    )


def words_call(**overrides: Any) -> dict[str, Any]:
    payload = {"idx": 0, "ans_qa_words": GOOD_WORDS, "ans_qa_sents": {}, "choose_id": "A"}
    payload.update(overrides)
    return payload


def sents_call(**overrides: Any) -> dict[str, Any]:
    payload = {"idx": 0, "ans_qa_words": {}, "ans_qa_sents": GOOD_SENTS, "choose_id": "A"}
    payload.update(overrides)
    return payload


def emotion_call(letter: str = "A") -> dict[str, Any]:
    return {"idx": 0, "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": letter}


def run_async(coro: Any) -> Any:
    import asyncio

    return asyncio.run(coro)


# ---------------------------------------------------------------- 纯函数
def test_violation_section_maps_explicit_fields_first() -> None:
    assert violation_section("ans_qa_words 缺少键：['佳节']") == "ans_qa_words"
    assert violation_section("缺少句条：独在异乡为异客") == "ans_qa_sents"
    assert violation_section("choose_id 非法：'Z'") == "choose_id"
    assert violation_section("情感选择与整体解读冲突") == "choose_id"
    assert violation_section("完全无法归类的全局问题") is None


def test_section_item_hides_other_sections() -> None:
    words = section_item(ITEM, "ans_qa_words")
    assert words["qa_words"] == ITEM["qa_words"]
    assert "qa_sents" not in words and "choose" not in words
    sents = section_item(ITEM, "ans_qa_sents")
    assert sents["qa_sents"] == ITEM["qa_sents"]
    assert "qa_words" not in sents and "choose" not in sents
    emo = section_item(ITEM, "choose_id")
    assert emo["choose"] == ITEM["choose"]
    assert "qa_words" not in emo and "qa_sents" not in emo
    # 公共字段保留
    assert words["title"] == ITEM["title"] and words["content"] == ITEM["content"]


# ---------------------------------------------------------------- 编排行为
def test_happy_path_merges_only_owned_sections() -> None:
    """三段各交自己那段；其它字段（schema 逼出来的幻觉字母）必须被丢弃。"""
    llm = FakeLLM(
        {
            # 故意在非本段字段里塞垃圾，验证 assembler 只取本段
            "solver_words": [words_call(choose_id="D", ans_qa_sents={"垃圾": "垃圾"})],
            "solver_sents": [sents_call(choose_id="C", ans_qa_words={"垃圾": "垃圾"})],
            "solver_emotion": [emotion_call("A")],
        }
    )
    result = run_async(make_supervisor(llm).run_item(ITEM))

    assert result.record["ans_qa_words"] == GOOD_WORDS
    assert result.record["ans_qa_sents"] == GOOD_SENTS
    assert result.record["choose_id"] == "A"  # 来自 solver_emotion，不是别的角色塞的 D/C
    assert result.missing_parts == []
    assert result.degraded is False
    assert result.termination == "ok"
    assert result.attempts == {"solver_words": 1, "solver_sents": 1, "solver_emotion": 1}
    assert llm.calls == {"solver_words": 1, "solver_sents": 1, "solver_emotion": 1}


def test_violation_routes_only_to_the_offending_section() -> None:
    """某段在 loop 内部把段内重试耗尽 → 整体校验把它路由回**该段**，其它段不重跑。

    注意：纯文本不可解析时 ``AgentLoop`` 会先自己重试（首次 + ``max_validator_retries=2``），
    所以要让 supervisor 级的回灌真的发生，必须先让该段在这 3 次里都交不出记录。
    """
    llm = FakeLLM(
        {
            "solver_words": [words_call()],
            "solver_sents": ["这不是 JSON", "还不是 JSON", "依然不是 JSON", sents_call()],
            "solver_emotion": [emotion_call("A")],
        }
    )
    result = run_async(make_supervisor(llm).run_item(ITEM))

    assert result.record["ans_qa_sents"] == GOOD_SENTS
    assert result.termination == "ok"
    assert result.degraded is False
    assert result.attempts["solver_sents"] == 2
    assert result.attempts["solver_words"] == 1
    assert result.attempts["solver_emotion"] == 1
    # 关键：其它两段没有被回灌重跑
    assert llm.calls["solver_words"] == 1
    assert llm.calls["solver_emotion"] == 1
    assert llm.calls["solver_sents"] == 4  # 首轮 3 次（段内重试耗尽）+ 回灌 1 次成功


def test_retry_exhausted_marks_degraded() -> None:
    """某段始终交不出记录 → 每段修订次数用尽 → degraded + validator_exhausted。"""
    llm = FakeLLM(
        {
            "solver_words": [words_call()],
            "solver_sents": ["这不是 JSON"],
            "solver_emotion": [emotion_call("A")],
        }
    )
    result = run_async(make_supervisor(llm, max_section_retries=1).run_item(ITEM))

    assert result.degraded is True
    assert result.termination == "validator_exhausted"
    assert "ans_qa_sents" in result.missing_parts
    assert result.record["ans_qa_sents"] == {}
    assert result.attempts["solver_sents"] == 2  # 首次 + 1 次修订
    assert llm.calls["solver_words"] == 1
    assert llm.calls["solver_emotion"] == 1


def test_budget_exhaustion_stops_routing() -> None:
    """预算用尽后不再发起新的段运行，直接落 degraded + 对应 termination。"""
    llm = FakeLLM(
        {
            "solver_words": [words_call()],
            "solver_sents": [sents_call()],
            "solver_emotion": [emotion_call("A")],
        }
    )
    sup = make_supervisor(llm, budget_factory=lambda: Budget(max_llm_calls=1))
    result = run_async(sup.run_item(ITEM))

    assert result.degraded is True
    assert result.termination == "max_llm_calls"
    # 只有第一个角色真正调过 LLM
    assert llm.calls.get("solver_words", 0) == 1
    assert llm.calls.get("solver_sents", 0) == 0
    assert llm.calls.get("solver_emotion", 0) == 0


def test_task2_topology_single_solver() -> None:
    item2 = {"idx": 0, "que": "欲得周郎顾，时时误拂弦。"}
    llm = FakeLLM(
        {"solver_task2": [{"idx": 0, "flag": 1, "answer": "周郎：指三国时吴将周瑜。"}]}
    )
    result = run_async(make_supervisor(llm, task_kind="task2").run_item(item2))

    assert result.record["flag"] == 1
    assert result.record["answer"].startswith("周郎：")
    assert result.termination == "ok"
    assert result.attempts == {"solver_task2": 1}


@pytest.mark.parametrize("letter", ["B", "C", "D"])
def test_emotion_letter_is_taken_from_emotion_solver(letter: str) -> None:
    llm = FakeLLM(
        {
            "solver_words": [words_call(choose_id="A")],
            "solver_sents": [sents_call(choose_id="A")],
            "solver_emotion": [emotion_call(letter)],
        }
    )
    result = run_async(make_supervisor(llm).run_item(ITEM))
    assert result.record["choose_id"] == letter
