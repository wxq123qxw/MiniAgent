"""参数/开关型消融臂的单元测试（9 个新臂）。

覆盖三件事：

1. **每个新臂确实改变了对应行为**（开关生效），且 base 仍是 **A2 拓扑**
   （三个 solver 角色 / verifier 开 / 每段重试 2 次 / 强制收敛开）；
2. **既有 6 个臂与 A2 / A3 / A1 / LG1 / LG2** 的行为与 ``config_sha256`` **未变**
   （与「改动前」的构造器逐键对照）；
3. ``ABL_TEMP_0`` / ``ABL_SEED_FIXED_OFF`` 的开关在 **主轨 A** 下也成立
   （只做单测，不跑真 run）。

**全程离线**：假 LLM / 假注册表，不联网。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from miniagent.agents.loop import TOOL_ERROR_SUPPRESSED, AgentLoop
from miniagent.agents.roles import TaskSpec, load_role_spec
from miniagent.agents.supervisor import Supervisor
from miniagent.memory import ContextManager, Memory
from miniagent.runners.ablations import (
    EXTRA_ABLATION_IDS,
    TRACK_ONLY_OVERRIDES,
    ablation_overrides,
)
from miniagent.runners.resolved_config import REQUIRED_KEYS, build_resolved_config
from miniagent.runners.run_agent import (
    CONFIGS_DIR,
    CONFIG_IDS,
    CLI_CONFIG_IDS,
    MiniAgentBackend,
    agent_resolved_config,
    build_backend,
    build_registry,
    build_sampling,
    load_contract,
    matrix_framework,
    matrix_tracks,
    prompt_hash_by_role,
    toolset_hash,
    tools_hash_by_role,
)
from miniagent.types import Budget, LLMResponse, ToolCall, Usage

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: 既有配置（改动前就有的）——哈希与行为都不得变化。
LEGACY_CONFIG_IDS = (
    "A2",
    "A3",
    "A1",
    "LG1",
    "LG2",
    "ABL_NO_VERIFIER",
    "ABL_NO_RETRY",
    "ABL_TOOL_CHOICE_AUTO_FINAL",
    "ABL_MAX_CALLS_6",
    "ABL_THINKING_HIGH",
    "ABL_FLASH",
)

ITEM: dict[str, Any] = {
    "idx": 0,
    "title": "九月九日忆山东兄弟",
    "content": "独在异乡为异客，每逢佳节倍思亲。",
    "qa_words": ["佳节"],
    "qa_sents": ["独在异乡为异客"],
    "choose": {"A": "思念", "B": "欢快", "C": "愤怒", "D": "恐惧"},
}

_ROLE_MARKERS = (
    ("「字词释义」这一段", "solver_words"),
    ("「诗句翻译」这一段", "solver_sents"),
    ("「情感选择」这一段", "solver_emotion"),
)


def _extract_role(messages: Sequence[Any]) -> str:
    for message in reversed(list(messages)):
        content = message.get("content") if isinstance(message, dict) else ""
        if not isinstance(content, str) or not content.strip():
            continue
        try:
            blob = json.loads(content)
        except (TypeError, ValueError):
            continue
        if not isinstance(blob, dict):
            continue
        instruction = str(blob.get("instruction") or "")
        for marker, name in _ROLE_MARKERS:
            if marker in instruction:
                return name
    return ""


class FakeLLM:
    """离线假 LLM：按角色返回 ``submit_answer`` 工具调用，并记录每次调用的 kwargs。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        #: 每次调用的 system 消息正文（用来断言「规则块是否被注入」）。
        self.systems: list[str] = []

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        role = _extract_role(messages)
        payload: dict[str, Any] = {"idx": 0}
        if role == "solver_words":
            payload["ans_qa_words"] = {"佳节": "释义。"}
        elif role == "solver_sents":
            payload["ans_qa_sents"] = {"独在异乡为异客": "译文。"}
        elif role == "solver_emotion":
            payload["choose_id"] = "A"
        raw = json.dumps(payload, ensure_ascii=False)
        call_id = f"call_{role}_{len(self.calls)}"
        self.calls.append({"role": role, "kwargs": dict(kwargs)})
        if messages and isinstance(messages[0], dict):
            self.systems.append(str(messages[0].get("content") or ""))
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
                ToolCall(id=call_id, name="submit_answer", arguments_raw=raw, arguments=payload),
            ),
            finish_reason="tool_calls",
            usage=Usage(prompt_tokens=12, completion_tokens=6),
            latency_ms=1,
            model="fake",
        )


def _backend(config_id: str, *, track: str = "B", llm: Any | None = None) -> MiniAgentBackend:
    contract = load_contract()
    registry = build_registry("task1", track)
    return MiniAgentBackend(
        task="task1",
        track=track,
        registry=registry,
        contract=contract,
        llm=llm,
        config_id=config_id,
    )


# ------------------------------------------------------------------ 登记与拓扑
def test_new_arms_are_registered_and_follow_base_a2() -> None:
    """新臂都在 CLI 里；framework 跟随 base（A2 → miniagent）；轨按各臂自己的限制。

    阶段 3a 的 9 个参数/开关型臂两轨都能跑；阶段 3b 的 7 个「需要新能力」的臂
    （strict tools / LLM router / LLM verifier / 检索 / 词表 / 典故 / 向量记忆）
    **只在副轨 B** 跑（主轨不支持 strict、禁止检索与向量库、无 deepseek-flash）。
    """
    for cid in EXTRA_ABLATION_IDS:
        assert cid in CLI_CONFIG_IDS, cid
        assert cid not in CONFIG_IDS, "CONFIG_IDS 仍是矩阵真源，不许改动"
        assert matrix_framework(cid) == "miniagent", cid
        assert matrix_tracks(cid) == TRACK_ONLY_OVERRIDES.get(cid, ["A", "B"]), cid


def test_new_arms_keep_a2_topology() -> None:
    """新臂只改**自己那一层**：拓扑仍是 A2（角色 / verifier / 重试 / 强制收敛）。"""
    base = _backend("A2")
    for cid in EXTRA_ABLATION_IDS:
        backend = _backend(cid)
        assert backend.roles == base.roles, cid
        assert backend._enable_verifier is True, cid
        assert backend._max_section_retries == 2, cid
        assert backend._force_convergence is True, cid
        assert backend._budget_kwargs["max_tool_calls"] == base._budget_kwargs["max_tool_calls"]


# ------------------------------------------------------------------ 1. 工具错误回灌
class _BoomRegistry:
    """假注册表：``boom`` 工具执行时抛异常（触发 ``[TOOL_ERROR:*]`` 回灌）。"""

    def openai_specs(self, *, role: str | None = None, strict: bool = False) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {"name": "boom", "description": "炸", "parameters": {}},
            }
        ]

    async def run(self, name: str, args: Any, ctx: Any = None) -> Any:
        raise RuntimeError("工具内部炸了：机密细节")


class _BoomLLM:
    """第一次调用 ``boom``（失败），第二次调用 ``submit_answer``（成功）。"""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.calls += 1
        name = "boom" if self.calls == 1 else "submit_answer"
        raw = json.dumps({"idx": 0, "ans_qa_words": {"佳节": "释义。"}}, ensure_ascii=False)
        call_id = f"c{self.calls}"
        return LLMResponse(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": raw},
                    }
                ],
            },
            content=None,
            reasoning=None,
            tool_calls=(ToolCall(id=call_id, name=name, arguments_raw=raw, arguments={}),),
            finish_reason="tool_calls",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
            latency_ms=1,
            model="fake",
        )


def _run_loop_with_boom(*, feed_tool_errors: bool) -> list[dict[str, Any]]:
    role = load_role_spec("solver_words", toolset_id="task1_trackB", task_kind="task1")
    loop = AgentLoop(
        llm=_BoomLLM(),
        tools=_BoomRegistry(),
        role=role,
        memory=Memory(roles=("solver_words",)),
        ctx=ContextManager(),
        budget=Budget(max_llm_calls=4),
    )
    loop.feed_tool_errors = feed_tool_errors
    task = TaskSpec(
        task_id="t1",
        task_kind="task1",
        item=ITEM,
        instruction="请完成「字词释义」这一段。",
        extra={"role": "solver_words"},
    )
    asyncio.run(loop.run(task, max_llm_calls=4))
    return list(loop.last_messages)


def test_tool_error_feedback_can_be_switched_off() -> None:
    """``ABL_NO_TOOL_ERROR_FEEDBACK``：工具失败时**不回灌错误详情**。"""
    on = _run_loop_with_boom(feed_tool_errors=True)
    off = _run_loop_with_boom(feed_tool_errors=False)

    on_tool = [m for m in on if m.get("role") == "tool"]
    off_tool = [m for m in off if m.get("role") == "tool"]
    assert on_tool and off_tool
    assert "机密细节" in on_tool[0]["content"]
    assert "机密细节" not in off_tool[0]["content"]
    assert off_tool[0]["content"] == TOOL_ERROR_SUPPRESSED
    # 消息槽位仍在（tool 消息配对不变量不能被破坏）
    assert len(off_tool) == len(on_tool)


def test_no_tool_error_feedback_arm_switch_is_off() -> None:
    backend = _backend("ABL_NO_TOOL_ERROR_FEEDBACK")
    assert backend._feed_tool_errors is False
    assert _backend("A2")._feed_tool_errors is True


# ------------------------------------------------------------------ 2. 上下文压缩
def _memory_with_turns(n: int) -> Memory:
    memory = Memory(roles=("solver_words",))
    for i in range(n):
        memory.append(
            "solver_words",
            {"role": "assistant", "content": f"第 {i} 轮" + ("x" * 50)},
        )
    return memory


def test_context_compression_can_be_switched_off() -> None:
    """``ABL_NO_CONTEXT_COMPRESSION``：不裁轮、不摘要（历史原样进上下文）。"""
    task = TaskSpec(task_id="t", task_kind="task1", item=ITEM, extra={"role": "solver_words"})
    on = ContextManager(max_turns=2).build(
        system="S", memory=_memory_with_turns(5), task=task, tools=None
    )
    off = ContextManager(max_turns=2, enable_compression=False).build(
        system="S", memory=_memory_with_turns(5), task=task, tools=None
    )
    assert len(off) > len(on)
    assert any("[EARLIER_CONTEXT_SUMMARY]" in str(m.get("content")) for m in on)
    assert not any("[EARLIER_CONTEXT_SUMMARY]" in str(m.get("content")) for m in off)


def test_no_context_compression_arm_switch_is_off() -> None:
    backend = _backend("ABL_NO_CONTEXT_COMPRESSION")
    assert backend._enable_context_compression is False
    assert _backend("A2")._enable_context_compression is True


# ------------------------------------------------------------------ 3. notes 注入
def _supervisor(*, enable_notes: bool, long_term: str) -> tuple[Any, FakeLLM]:
    llm = FakeLLM()
    contract = load_contract()
    registry = build_registry("task1", "B")
    roles = ("solver_words", "solver_sents", "solver_emotion")
    specs = {
        role: load_role_spec(role, toolset_id="task1_trackB", task_kind="task1")
        for role in roles
    }
    supervisor = Supervisor(
        llm=llm,
        registry=registry,
        toolset_id="task1_trackB",
        task_kind="task1",
        role_specs=specs,
        budget_factory=lambda: Budget(**{
            "max_llm_calls": 12,
            "max_tool_calls": 24,
            "max_prompt_tokens": 200000,
            "max_cost_usd": 1.0,
            "max_wall_seconds": 300,
        }),
        long_term=long_term,
        enable_notes=enable_notes,
    )
    return supervisor, llm


def test_notes_injection_can_be_switched_off() -> None:
    """``ABL_NO_NOTES``：经验规则块不再注入 system（notes 通道关闭）。"""
    rules = "[R1] 规则一：只填自己那一段。"
    sup_on, llm_on = _supervisor(enable_notes=True, long_term=rules)
    sup_off, llm_off = _supervisor(enable_notes=False, long_term=rules)

    asyncio.run(sup_on.run_item(dict(ITEM)))
    asyncio.run(sup_off.run_item(dict(ITEM)))

    assert llm_on.systems and llm_off.systems
    assert any(rules in text for text in llm_on.systems)
    assert not any(rules in text for text in llm_off.systems)
    assert sup_on._enable_notes is True
    assert sup_off._enable_notes is False


def test_no_notes_arm_switch_is_off() -> None:
    backend = _backend("ABL_NO_NOTES")
    assert backend._enable_notes is False
    assert _backend("A2")._enable_notes is True
    # A2 本来就不注入经验规则表（A3 才注入），因此本臂的 A 轨效果是「不写回历史」。
    from miniagent.runners.run_agent import agent_long_term

    assert agent_long_term("ABL_NO_NOTES") == ""
    assert agent_long_term("A3") != ""


# ------------------------------------------------------------------ 4. tool_choice
class _TextLLM:
    """假 LLM：直接返回一段纯文本（不调工具），并记录每次调用的 ``tool_choice``。"""

    def __init__(self) -> None:
        self.choices: list[Any] = []

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.choices.append(kwargs.get("tool_choice"))
        return LLMResponse(
            message={"role": "assistant", "content": "{}"},
            content="{}",
            reasoning=None,
            tool_calls=(),
            finish_reason="stop",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
            latency_ms=1,
            model="fake",
        )


def _loop_with_tool_choice(
    *, require_tool_call: bool, budget_calls: int
) -> tuple[Any, _TextLLM]:
    role = load_role_spec("solver_words", toolset_id="task1_trackB", task_kind="task1")
    llm = _TextLLM()
    loop = AgentLoop(
        llm=llm,
        tools=build_registry("task1", "B"),
        role=role,
        memory=Memory(roles=("solver_words",)),
        ctx=ContextManager(),
        budget=Budget(max_llm_calls=budget_calls),
    )
    loop.require_tool_call = require_tool_call
    task = TaskSpec(
        task_id="t1",
        task_kind="task1",
        item=ITEM,
        instruction="请完成「字词释义」这一段。",
        extra={"role": "solver_words"},
    )
    asyncio.run(loop.run(task, max_llm_calls=budget_calls))
    return loop, llm


def test_tool_choice_required_switch() -> None:
    """``ABL_TOOL_CHOICE_REQUIRED``：常规调用的 ``tool_choice`` 是 ``required``。"""
    _, llm = _loop_with_tool_choice(require_tool_call=True, budget_calls=4)
    assert llm.choices
    assert llm.choices[0] == "required"

    _, control = _loop_with_tool_choice(require_tool_call=False, budget_calls=4)
    assert control.choices[0] == "auto"


def test_tool_choice_required_does_not_break_final_step_convergence() -> None:
    """**不互相踩**：预算只剩 1 次调用时，仍然用具名 ``submit_answer``（契约优先）。"""
    _, llm = _loop_with_tool_choice(require_tool_call=True, budget_calls=1)
    assert llm.choices
    assert llm.choices[0] == {
        "type": "function",
        "function": {"name": "submit_answer"},
    }


def test_tool_choice_required_arm_switch_is_on() -> None:
    backend = _backend("ABL_TOOL_CHOICE_REQUIRED")
    assert backend._require_tool_call is True
    assert _backend("A2")._require_tool_call is False


def test_tool_choice_required_resolved_payload() -> None:
    """哈希载荷里的 ``tool_choice.default`` 与实际请求一致。"""
    contract = load_contract()
    registry = build_registry("task1", "B")
    resolved = agent_resolved_config(
        config_id="ABL_TOOL_CHOICE_REQUIRED",
        framework="miniagent",
        track="B",
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=_backend("ABL_TOOL_CHOICE_REQUIRED"),
    )
    assert resolved["tool_choice"]["default"] == "required"


# ------------------------------------------------------------------ 5. 预算 20
def test_max_calls_20_switch() -> None:
    backend = _backend("ABL_MAX_CALLS_20")
    assert backend._max_llm_calls == 20
    assert backend._budget_kwargs["max_llm_calls"] == 20
    base = _backend("A2")
    assert base._max_llm_calls == int(
        (load_contract().get("max_llm_calls") or {}).get("task1", 12)
    )


def test_max_calls_20_resolved_payload() -> None:
    contract = load_contract()
    registry = build_registry("task1", "B")
    resolved = agent_resolved_config(
        config_id="ABL_MAX_CALLS_20",
        framework="miniagent",
        track="B",
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=_backend("ABL_MAX_CALLS_20"),
    )
    assert resolved["max_llm_calls"] == 20


# ------------------------------------------------------------------ 6/7. thinking 档位
@pytest.mark.parametrize(
    ("config_id", "effort"),
    [
        ("ABL_THINKING_HIGH", "high"),
        ("ABL_THINKING_LOW", "low"),
        ("ABL_THINKING_MAX", "max"),
    ],
)
def test_thinking_effort_arms(config_id: str, effort: str) -> None:
    llm = FakeLLM()
    backend = _backend(config_id, llm=llm)
    asyncio.run(backend.run_item(dict(ITEM), seed=None, concurrency=2))
    assert llm.calls
    for call in llm.calls:
        assert call["kwargs"].get("thinking") is True, call["kwargs"]
        assert call["kwargs"].get("reasoning_effort") == effort, call["kwargs"]
    # 拓扑仍是 A2
    assert backend._enable_verifier is True
    assert backend._max_section_retries == 2
    assert backend._force_convergence is True


def test_thinking_arms_do_not_change_a2_control() -> None:
    llm = FakeLLM()
    backend = _backend("A2", llm=llm)
    asyncio.run(backend.run_item(dict(ITEM), seed=None, concurrency=2))
    for call in llm.calls:
        assert not call["kwargs"].get("thinking"), call["kwargs"]


# ------------------------------------------------------------------ 8/9. 采样口径（A 轨）
def test_temp_0_switch_on_track_a() -> None:
    """``ABL_TEMP_0``：主轨 A 的温度从 0.2 压到 0.0，并真的发给模型。"""
    base = _backend("A2", track="A")
    arm = _backend("ABL_TEMP_0", track="A")
    assert base._sampling["temperature"] == 0.2
    assert arm._sampling["temperature"] == 0.0

    llm = FakeLLM()
    arm_llm = _backend("ABL_TEMP_0", track="A", llm=llm)
    asyncio.run(arm_llm.run_item(dict(ITEM), seed=20261101, concurrency=1))
    assert llm.calls
    for call in llm.calls:
        assert call["kwargs"].get("temperature") == 0.0, call["kwargs"]


def test_temp_0_resolved_payload_on_track_a() -> None:
    contract = load_contract()
    registry = build_registry("task1", "A")
    resolved = agent_resolved_config(
        config_id="ABL_TEMP_0",
        framework="miniagent",
        track="A",
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=_backend("ABL_TEMP_0", track="A"),
    )
    assert resolved["sampling"]["temperature"] == 0.0


def test_seed_fixed_off_switch_on_track_a() -> None:
    """``ABL_SEED_FIXED_OFF``：主轨 A 也不再向模型传 seed。"""
    base = _backend("A2", track="A")
    arm = _backend("ABL_SEED_FIXED_OFF", track="A")
    assert base._effective_seed(20261101) == 20261101
    assert arm._effective_seed(20261101) is None

    llm = FakeLLM()
    arm_llm = _backend("ABL_SEED_FIXED_OFF", track="A", llm=llm)
    asyncio.run(arm_llm.run_item(dict(ITEM), seed=20261101, concurrency=1))
    assert llm.calls
    for call in llm.calls:
        assert "seed" not in call["kwargs"], call["kwargs"]


def test_seed_fixed_off_resolved_payload_on_track_a() -> None:
    contract = load_contract()
    registry = build_registry("task1", "A")
    resolved = agent_resolved_config(
        config_id="ABL_SEED_FIXED_OFF",
        framework="miniagent",
        track="A",
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=_backend("ABL_SEED_FIXED_OFF", track="A"),
    )
    assert resolved["sampling"]["seed"] is None


# ------------------------------------------------------------------ 既有配置未变
def _legacy_resolved_config(
    *,
    config_id: str,
    framework: str,
    track: str,
    task: str,
    eval_set: str,
    split: str | None,
    seed: int | None,
    contract: dict[str, Any],
    registry: Any,
    backend: Any,
    long_term: str,
) -> dict[str, Any]:
    """**改动前**的 ``agent_resolved_config`` 实现（逐行照抄）——parity 的参照系。"""
    key = "trackA" if str(track).strip().upper() == "A" else "trackB"
    sampling_cfg = ((contract.get("sampling") or {}).get(key)) or {}
    sampling = {
        "temperature": float(sampling_cfg.get("temperature", 0.2)),
        "max_tokens": int(sampling_cfg.get("max_tokens", 512)),
        "seed": seed if key == "trackA" else None,
        "thinking": str(sampling_cfg.get("thinking", "n/a")),
    }
    tool_choice = contract.get("tool_choice") or {}
    extra: dict[str, Any] = {
        "runner": "run_agent",
        "toolset_id": backend.toolset_id,
        "long_term_rules": bool(long_term),
        "prefix_cache_protocol": "seed_derived_order+drift_control",
    }
    # 改动前：``extra["ablation"]`` 只在「LLM 层有差异」时出现。
    from miniagent.runners.run_agent import ablation_llm_overrides

    llm_ablation = ablation_llm_overrides(config_id)
    if llm_ablation:
        extra["ablation"] = dict(llm_ablation)
    return build_resolved_config(
        config_id=config_id,
        track=str(track).upper(),
        framework=framework,
        task=task,
        eval_set=str(eval_set),
        split=split or "all",
        seeds=[int(seed)] if seed is not None else [],
        sampling=sampling,
        toolset_sha256=toolset_hash(
            CONFIGS_DIR / "toolsets" / f"{task}_track{str(track).upper()}.json"
        ),
        tools_sha256_by_role=tools_hash_by_role(registry, backend.roles),
        system_prompt_sha256=prompt_hash_by_role(backend.roles, long_term=long_term),
        max_llm_calls=int((contract.get("max_llm_calls") or {}).get(task, 12)),
        tool_choice={
            "default": str(tool_choice.get("default", "auto")),
            "final_step": tool_choice.get("final_step"),
        },
        extra=extra,
    )


@pytest.mark.parametrize("config_id", LEGACY_CONFIG_IDS)
@pytest.mark.parametrize("track", ["A", "B"])
def test_legacy_config_sha256_unchanged(config_id: str, track: str) -> None:
    """既有配置的 ``config_sha256`` 与 ``extra`` **逐键未变**。"""
    contract = load_contract()
    registry = build_registry("task1", track)
    framework = matrix_framework(config_id)
    from miniagent.runners.run_agent import agent_long_term

    long_term = agent_long_term(config_id)
    backend = build_backend(
        config_id=config_id,
        framework=framework,
        task="task1",
        track=track,
        registry=registry,
        contract=contract,
        long_term=long_term,
    )
    current = agent_resolved_config(
        config_id=config_id,
        framework=framework,
        track=track,
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=backend,
        long_term=long_term,
    )
    legacy = _legacy_resolved_config(
        config_id=config_id,
        framework=framework,
        track=track,
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=backend,
        long_term=long_term,
    )
    assert current["config_sha256"] == legacy["config_sha256"], config_id
    assert current["extra"] == legacy["extra"], config_id
    assert set(current) - {"config_sha256"} == set(REQUIRED_KEYS)


def test_legacy_behaviour_unchanged() -> None:
    """既有臂的**行为**开关未变（verifier / 重试 / 收敛 / 预算 / thinking / 模型）。"""
    base = _backend("A2")
    assert base._enable_verifier is True
    assert base._max_section_retries == 2
    assert base._force_convergence is True
    assert base._feed_tool_errors is True
    assert base._enable_context_compression is True
    assert base._enable_notes is True
    assert base._require_tool_call is False

    assert _backend("ABL_NO_VERIFIER")._enable_verifier is False
    assert _backend("ABL_NO_RETRY")._max_section_retries == 0
    assert _backend("ABL_TOOL_CHOICE_AUTO_FINAL")._force_convergence is False
    assert _backend("ABL_MAX_CALLS_6")._max_llm_calls == 6
    assert _backend("ABL_THINKING_HIGH")._reasoning_effort == "high"
    assert _backend("ABL_THINKING_HIGH")._thinking is True
    assert _backend("ABL_FLASH").llm_model == "deepseek-flash"


@pytest.mark.parametrize("config_id", EXTRA_ABLATION_IDS)
def test_new_arm_extra_records_all_overrides(config_id: str) -> None:
    """新臂的 ``extra["ablation"]`` 记录**全部**差异（LLM 层 + 采样层 + 拓扑层）。"""
    contract = load_contract()
    registry = build_registry("task1", "B")
    resolved = agent_resolved_config(
        config_id=config_id,
        framework="miniagent",
        track="B",
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=_backend(config_id),
    )
    assert resolved["extra"]["ablation"] == ablation_overrides(config_id)


def test_build_sampling_is_unchanged_for_legacy() -> None:
    """采样构造器本身没被改动（A2 / A3 的 sampling 口径不变）。"""
    contract = load_contract()
    assert build_sampling("A", 20261101, contract)["temperature"] == 0.2
    assert build_sampling("A", 20261101, contract)["seed"] == 20261101
    assert build_sampling("B", 20261101, contract)["temperature"] == 0.0
    assert build_sampling("B", 20261101, contract)["seed"] is None
