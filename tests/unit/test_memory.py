"""``memory/`` 分片的单测（方案 §7.9）。

覆盖的要求：

1. **角色隔离**：每个角色一份独立 messages 列表，历史不得混在一起；
2. **草稿本不进上下文**：``notes_write`` 写进 state，不污染对话历史；
3. **system 字节稳定**：同一次 item 运行内 system 消息字节恒定（§8.4 的对齐前提）；
4. **裁剪优先级**：system 不可裁、当前轮工具结果不可裁、最近 K 轮保留、更早的摘要化；
5. **token 预检**：超预算先压缩再发。

另外验证两个实现能**直接塞进** ``AgentLoop``（满足 S1 的 Protocol，不改 loop.py）。
"""

from __future__ import annotations

import json

from miniagent.agents.loop import (
    ContextManagerProtocol,
    MemoryProtocol,
    assert_message_invariants,
)
from miniagent.agents.roles import TaskSpec
from miniagent.memory import (
    SUMMARY_TAG,
    TRUNCATION_MARK,
    ContextManager,
    Memory,
)

# ------------------------------------------------------------------ 辅助
def _task(role: str = "solver_words", *, task_id: str = "item-1") -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        task_kind="task1",
        item={"idx": 1, "qa_words": ["春风"], "qa_sents": ["何处是归程"]},
        instruction="请给出释义。",
        extra={"role": role},
    )


def _assistant(text: str, *, calls: bool = False, call_id: str = "call_1") -> dict:
    message: dict = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "lexicon_lookup", "arguments": "{}"},
            }
        ]
    return message


def _tool(content: str, *, call_id: str = "call_1") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "name": "lexicon_lookup", "content": content}


def _turn(index: int) -> list[dict]:
    """一轮对话：assistant（带工具调用）+ 对应的 tool 消息。"""
    return [
        _assistant(f"第 {index} 轮思考", calls=True, call_id=f"call_{index}"),
        _tool(f"第 {index} 轮工具结果", call_id=f"call_{index}"),
    ]


# ------------------------------------------------------------------ 协议对齐
def test_implements_s1_protocols() -> None:
    memory = Memory(roles=["solver_words", "solver_sents"])
    ctx = ContextManager()
    assert isinstance(memory, MemoryProtocol)
    assert isinstance(ctx, ContextManagerProtocol)
    # MemoryProtocol 要求 build_messages(task) -> list[dict]
    assert memory.build_messages(_task()) == []


# ------------------------------------------------------------------ 1. 角色隔离
def test_roles_are_isolated() -> None:
    memory = Memory(roles=["solver_words", "solver_sents"])
    memory.append("solver_words", _assistant("words 的历史"))
    memory.append("solver_sents", _assistant("sents 的历史"))

    words = memory.build_messages(_task("solver_words"))
    sents = memory.build_messages(_task("solver_sents"))

    assert [m["content"] for m in words] == ["words 的历史"]
    assert [m["content"] for m in sents] == ["sents 的历史"]
    # 一个角色的上下文里绝不出现别的角色的历史
    assert all("sents" not in str(m.get("content")) for m in words)


def test_role_resolution_falls_back_to_single_role() -> None:
    memory = Memory(roles=["solver_task2"])
    memory.append("solver_task2", _assistant("x"))
    # 任务里没有 role 字段 → 只有一个角色时用它
    task = TaskSpec(task_id="t", extra={})
    assert len(memory.build_messages(task)) == 1


# ------------------------------------------------------------------ 2. 草稿本不进上下文
def test_notes_go_to_state_not_context() -> None:
    memory = Memory(roles=["solver_words"])
    ctx = ContextManager()
    result = memory.write_note("solver_words", "draft", "秘密草稿内容XYZ")
    assert result["ok"] is True

    built = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)
    blob = json.dumps(built, ensure_ascii=False)
    assert "秘密草稿内容XYZ" not in blob
    # 草稿本仍可读回（写在 state 里）
    assert memory.read_note("solver_words", "draft") == "秘密草稿内容XYZ"
    assert memory.notes("solver_words") == {"draft": "秘密草稿内容XYZ"}


def test_notes_reject_unknown_section() -> None:
    memory = Memory()
    assert memory.write_note("default", "unknown", "x")["ok"] is False


# ------------------------------------------------------------------ 3. system 字节稳定
def test_system_bytes_stable_across_builds() -> None:
    memory = Memory(roles=["solver_words"])
    ctx = ContextManager(long_term="[经验规则]\nER01 ...")

    first = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)
    memory.append_many("solver_words", _turn(1))
    memory.append_many("solver_words", _turn(2))
    second = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)

    assert first[0]["role"] == "system"
    assert first[0]["content"] == second[0]["content"]
    assert first[0]["content"].encode("utf-8") == second[0]["content"].encode("utf-8")
    # 历史增长不影响 system（长期记忆块是确定性拼接）
    assert "[经验规则]" in first[0]["content"]


# ------------------------------------------------------------------ 4. 消息序列结构与裁剪优先级
def test_context_structure_system_memory_user() -> None:
    memory = Memory(roles=["solver_words"])
    memory.append("solver_words", _assistant("历史"))
    ctx = ContextManager()
    task = _task()

    built = ctx.build(system="SYS", memory=memory, task=task, tools=None)

    assert built[0] == {"role": "system", "content": "SYS"}
    assert built[-1] == {"role": "user", "content": task.render()}
    # 只有一条 user 任务消息
    assert sum(1 for m in built if m["role"] == "user" and m["content"] == task.render()) == 1


def test_recent_k_turns_kept_older_summarized() -> None:
    memory = Memory(roles=["solver_words"])
    for index in range(6):
        memory.append_many("solver_words", _turn(index))
    ctx = ContextManager(max_turns=4)

    built = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)

    summaries = [m for m in built if m["content"].startswith(SUMMARY_TAG)]
    assert len(summaries) == 1, "更早的对话必须被摘要成一条"
    # 最近 4 轮完整保留
    assistants = [m for m in built if m["role"] == "assistant"]
    assert len(assistants) == 4
    assert "第 5 轮思考" in json.dumps(built, ensure_ascii=False)


def test_fallback_summary_keeps_head_and_tail() -> None:
    memory = Memory(roles=["solver_words"])
    long_text = "头" * 400 + "尾" * 400
    memory.append("solver_words", {"role": "assistant", "content": long_text})
    ctx = ContextManager(max_turns=0, summary_max_chars=300)

    built = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)

    summary = built[1]
    assert summary["content"].startswith(SUMMARY_TAG)
    assert "头" in summary["content"] and "尾" in summary["content"]
    assert TRUNCATION_MARK in summary["content"]
    assert len(summary["content"]) <= len(SUMMARY_TAG) + 300 + 20


def test_custom_summarizer_used() -> None:
    memory = Memory(roles=["solver_words"])
    memory.append("solver_words", _assistant("老内容"))
    ctx = ContextManager(max_turns=0, summarizer=lambda msgs: "自定义摘要")

    built = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)
    assert "自定义摘要" in built[1]["content"]


def test_failing_summarizer_degrades_to_fallback() -> None:
    memory = Memory(roles=["solver_words"])
    memory.append("solver_words", _assistant("老内容"))

    def boom(_msgs):
        raise RuntimeError("摘要失败")

    ctx = ContextManager(max_turns=0, summarizer=boom)
    built = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)
    assert built[1]["content"].startswith(SUMMARY_TAG)
    assert "老内容" in built[1]["content"]


def test_tool_pairing_is_preserved_after_trimming() -> None:
    """裁剪必须以「轮」为单位：assistant 的 tool_calls 与其 tool 消息不能被拆开。"""
    memory = Memory(roles=["solver_words"])
    for index in range(6):
        memory.append_many("solver_words", _turn(index))
    ctx = ContextManager(max_turns=2)

    built = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)
    assert_message_invariants(built, tools_in_request=True)

    tools = [m for m in built if m["role"] == "tool"]
    assistants_with_calls = [m for m in built if m["role"] == "assistant" and m.get("tool_calls")]
    assert len(tools) == len(assistants_with_calls)


def test_long_tool_result_is_truncated_but_kept() -> None:
    memory = Memory(roles=["solver_words"])
    memory.append_many("solver_words", [_assistant("x", calls=True), _tool("长" * 5000)])
    ctx = ContextManager(max_turns=4, max_tool_chars=100)

    built = ctx.build(system="SYS", memory=memory, task=_task(), tools=None)
    tool_messages = [m for m in built if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert TRUNCATION_MARK in tool_messages[0]["content"]
    assert len(tool_messages[0]["content"]) < 5000


# ------------------------------------------------------------------ 5. token 预检
def test_budget_precheck_drops_oldest_turns_first() -> None:
    """超预算时把**更早**的轮次压进摘要；最后一轮（当前轮）必须保留。

    §7.9 裁剪优先级第 2 条要求「当前轮工具结果不可裁」。早期实现会把 keep 一直 pop 到空，
    连当前轮一起裁掉（已由 S2 verifier 判为违规并修复）。
    """
    memory = Memory(roles=["solver_words"])
    for index in range(4):
        memory.append_many("solver_words", _turn(index))
    ctx = ContextManager(max_turns=4, max_prompt_tokens=60)

    built = ctx.build(system="S" * 100, memory=memory, task=_task(), tools=None)

    assert built[0]["role"] == "system"
    assert built[-1]["role"] == "user"
    assistants = [m for m in built if m["role"] == "assistant"]
    # 只剩最后一轮；第 0/1/2 轮被压进摘要
    assert len(assistants) == 1, f"应只保留当前轮，实际 {assistants}"
    assert assistants[0]["content"] == "第 3 轮思考"
    dropped = {"第 0 轮思考", "第 1 轮思考", "第 2 轮思考"}
    assert not [m for m in built if m.get("content") in dropped]


def test_estimate_is_monotonic() -> None:
    ctx = ContextManager()
    short = ctx.estimate([{"role": "user", "content": "短"}])
    long = ctx.estimate([{"role": "user", "content": "长" * 500}])
    assert long > short > 0
