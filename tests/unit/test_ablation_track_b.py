"""副轨 B 专属消融臂的单元测试（``ABL_THINKING_HIGH`` / ``ABL_FLASH``）。

两个臂都**以 A2 为 base**（拓扑不变：verifier / 重试 / 强制收敛 / 预算全照旧），
只改 **LLM 调用层**：

- ``ABL_THINKING_HIGH`` → 每次 LLM 调用带 ``thinking=True`` + ``reasoning_effort="high"``；
  ``reasoning_content`` 由客户端**原样回灌**（``client._build_response`` 保留完整 message）。
- ``ABL_FLASH`` → 模型换成 ``deepseek-flash``（其余全照旧）。

两个臂在 **主轨 A 上必须被拒绝**（``configs/experiment_matrix.yaml`` 的
``ablations.track_only`` 声明只跑 B 轨），且**既有配置的 ``config_sha256`` 不得变化**。

**全程离线**：假 LLM，不联网。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from miniagent.runners.run_agent import (
    CONFIGS_DIR,
    CONFIG_IDS,
    MiniAgentBackend,
    ablation_llm_overrides,
    agent_resolved_config,
    build_backend,
    build_registry,
    load_contract,
    matrix_framework,
    matrix_tracks,
    prompt_hash_by_role,
    run_experiment,
    toolset_hash,
    tools_hash_by_role,
)
from miniagent.runners.resolved_config import REQUIRED_KEYS, build_resolved_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: 角色识别标记：只看该段的指令文案（``Supervisor._instruction`` 的固定句式）。
_ROLE_MARKERS = (
    ("「字词释义」这一段", "solver_words"),
    ("「诗句翻译」这一段", "solver_sents"),
    ("「情感选择」这一段", "solver_emotion"),
)

#: 既有配置（改动前就有的）——它们的哈希与行为都不得变化。
LEGACY_CONFIG_IDS = (
    "A2",
    "A3",
    "A1",
    "ABL_NO_VERIFIER",
    "ABL_NO_RETRY",
    "ABL_TOOL_CHOICE_AUTO_FINAL",
    "ABL_MAX_CALLS_6",
)


def _extract_payload(messages: Sequence[Any]) -> tuple[str, dict[str, Any]]:
    role = ""
    item: dict[str, Any] = {}
    for message in reversed(list(messages)):
        content = message.get("content") if isinstance(message, dict) else ""
        if not isinstance(content, str) or not content.strip():
            continue
        try:
            blob = json.loads(content)
        except (TypeError, ValueError):
            continue
        if not isinstance(blob, dict) or not isinstance(blob.get("item"), dict):
            continue
        item = blob["item"]
        instruction = str(blob.get("instruction") or "")
        for marker, name in _ROLE_MARKERS:
            if marker in instruction:
                role = name
                break
    return role, item


class FakeLLM:
    """离线假 LLM：按角色返回 ``submit_answer`` 工具调用，并**记录每次调用的 kwargs**。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        from miniagent.types import LLMResponse, ToolCall, Usage

        role, item = _extract_payload(messages)
        idx = int(item.get("idx") or 0)
        words = {str(w): "释义。" for w in (item.get("qa_words") or [])}
        sents = {str(s): "译文。" for s in (item.get("qa_sents") or [])}
        payload = {
            "idx": idx,
            "ans_qa_words": words if role == "solver_words" else {},
            "ans_qa_sents": sents if role == "solver_sents" else {},
            "choose_id": "A" if role == "solver_emotion" else "",
        }
        self.calls.append({"role": role, "idx": idx, "kwargs": dict(kwargs)})
        raw = json.dumps(payload, ensure_ascii=False)
        call_id = f"call_{role}_{len(self.calls)}"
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


ITEM: dict[str, Any] = {
    "idx": 0,
    "title": "九月九日忆山东兄弟",
    "content": "独在异乡为异客，每逢佳节倍思亲。",
    "qa_words": ["佳节"],
    "qa_sents": ["独在异乡为异客"],
    "choose": {"A": "思念", "B": "欢快", "C": "愤怒", "D": "恐惧"},
}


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


# ------------------------------------------------------------------ 开关定义
def test_b_only_ablations_are_registered() -> None:
    """两个新臂必须在 ``CONFIG_IDS`` 里，且矩阵声明**只跑 B 轨**。"""
    assert "ABL_THINKING_HIGH" in CONFIG_IDS
    assert "ABL_FLASH" in CONFIG_IDS
    assert matrix_tracks("ABL_THINKING_HIGH") == ["B"]
    assert matrix_tracks("ABL_FLASH") == ["B"]


def test_ablation_overrides_are_llm_level_only() -> None:
    """开关只改 LLM 调用层；既有配置一律没有 override。"""
    assert ablation_llm_overrides("ABL_THINKING_HIGH") == {
        "thinking": True,
        "reasoning_effort": "high",
    }
    assert ablation_llm_overrides("ABL_FLASH") == {"model": "deepseek-flash"}
    for cid in LEGACY_CONFIG_IDS:
        assert ablation_llm_overrides(cid) == {}, cid


# ------------------------------------------------------------------ thinking 臂
def test_thinking_high_changes_the_request_but_keeps_a2_topology() -> None:
    """``ABL_THINKING_HIGH``：请求里出现 thinking 参数，拓扑仍与 A2 一致。"""
    llm = FakeLLM()
    backend = _backend("ABL_THINKING_HIGH", llm=llm)
    outcome = asyncio.run(backend.run_item(ITEM, seed=None, concurrency=2))

    assert llm.calls, "假 LLM 必须真的被调到"
    for call in llm.calls:
        assert call["kwargs"].get("thinking") is True, call["kwargs"]
        assert call["kwargs"].get("reasoning_effort") == "high", call["kwargs"]
    # 拓扑仍是 A2：verifier 开 / 重试 2 次 / 强制收敛开 / 预算不被改
    assert backend._enable_verifier is True
    assert backend._max_section_retries == 2
    assert backend._force_convergence is True
    assert backend._max_llm_calls == int(
        (load_contract().get("max_llm_calls") or {}).get("task1", 12)
    )
    assert outcome.termination in ("ok", "validator_exhausted")


def test_thinking_is_off_for_a2_control() -> None:
    """对照组：A2 不带 thinking 参数（证明上面的开关**真的**改变了请求）。"""
    llm = FakeLLM()
    backend = _backend("A2", llm=llm)
    asyncio.run(backend.run_item(ITEM, seed=None, concurrency=2))
    assert llm.calls
    for call in llm.calls:
        assert not call["kwargs"].get("thinking"), call["kwargs"]


# ------------------------------------------------------------------ flash 臂
def test_flash_swaps_model_only() -> None:
    """``ABL_FLASH``：模型换成 ``deepseek-flash``，拓扑与模型调用参数都不变。"""
    flash = _backend("ABL_FLASH")
    base = _backend("A2")
    assert flash.llm_model == "deepseek-flash"
    assert base.llm_model == "deepseek-v4-pro"
    assert flash._enable_verifier == base._enable_verifier
    assert flash._max_section_retries == base._max_section_retries
    assert flash._force_convergence == base._force_convergence
    assert flash._max_llm_calls == base._max_llm_calls
    assert flash._thinking is False and base._thinking is False


def test_flash_request_carries_flash_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """真正的客户端拿到的后端模型名是 ``deepseek-flash``（离线构造，不发请求）。"""
    # 假 key（仅构造客户端用，不会发出任何请求）。
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-not-a-real-key")
    backend = _backend("ABL_FLASH")
    client = backend._client(seed=None, concurrency=2)
    assert client.backend.model == "deepseek-flash"
    assert client.backend.price == {"input_miss": 0.30, "input_hit": 0.006, "output": 1.20}


# ------------------------------------------------------------------ 轨道隔离
@pytest.mark.parametrize("config_id", ["ABL_THINKING_HIGH", "ABL_FLASH"])
def test_b_only_ablations_are_rejected_on_track_a(tmp_path: Path, config_id: str) -> None:
    """主轨 A 上跑这两个配置必须**被拒绝**（沿用 ``matrix_tracks`` 校验）。"""
    with pytest.raises(ValueError) as excinfo:
        asyncio.run(
            run_experiment(
                config_id=config_id,
                track="A",
                eval_set="eval_task1_p1dev",
                split=None,
                seed=20261101,
                concurrency=1,
                out=tmp_path / f"run_{config_id}",
                limit=1,
            )
        )
    assert "不允许轨" in str(excinfo.value)


# ------------------------------------------------------------------ 哈希 parity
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
    sampling = build_sampling_for_test(track, seed, contract)
    tool_choice = contract.get("tool_choice") or {}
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
        extra={
            "runner": "run_agent",
            "toolset_id": backend.toolset_id,
            "long_term_rules": bool(long_term),
            "prefix_cache_protocol": "seed_derived_order+drift_control",
        },
    )


def build_sampling_for_test(track: str, seed: int | None, contract: dict[str, Any]) -> dict[str, Any]:
    """照抄 ``run_agent.build_sampling``（避免改动被测模块本身）。"""
    key = "trackA" if str(track).strip().upper() == "A" else "trackB"
    sampling = ((contract.get("sampling") or {}).get(key)) or {}
    return {
        "temperature": float(sampling.get("temperature", 0.2)),
        "max_tokens": int(sampling.get("max_tokens", 512)),
        "seed": seed if key == "trackA" else None,
        "thinking": str(sampling.get("thinking", "n/a")),
    }


@pytest.mark.parametrize("config_id", LEGACY_CONFIG_IDS)
@pytest.mark.parametrize("track", ["A", "B"])
def test_legacy_config_sha256_unchanged(config_id: str, track: str) -> None:
    """既有配置的 ``config_sha256`` **逐字节未变**（与改动前的构造器对照）。"""
    contract = load_contract()
    registry = build_registry("task1", track)
    framework = matrix_framework(config_id)
    long_term = _long_term(config_id)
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
    assert current["config_sha256"] == legacy["config_sha256"]
    assert current["extra"] == legacy["extra"]
    assert set(current) - {"config_sha256"} == set(REQUIRED_KEYS)


def _long_term(config_id: str) -> str:
    from miniagent.runners.run_agent import agent_long_term

    return agent_long_term(config_id)


@pytest.mark.parametrize("config_id", ["ABL_THINKING_HIGH", "ABL_FLASH"])
def test_new_arm_payload_differs_from_a2_only_in_config_id_and_extra(
    config_id: str,
) -> None:
    """新臂的哈希载荷相对 A2 **只差** ``config_id`` 与 ``extra``（其余 12 键逐值相同）。"""
    contract = load_contract()
    registry = build_registry("task1", "B")
    payloads = {}
    for cid in ("A2", config_id):
        backend = build_backend(
            config_id=cid,
            framework="miniagent",
            task="task1",
            track="B",
            registry=registry,
            contract=contract,
        )
        payloads[cid] = agent_resolved_config(
            config_id=cid,
            framework="miniagent",
            track="B",
            task="task1",
            eval_set="eval_task1_testlike",
            split="dev",
            seed=20261101,
            contract=contract,
            registry=registry,
            backend=backend,
        )
    diff = {k for k in REQUIRED_KEYS if payloads["A2"][k] != payloads[config_id][k]}
    assert diff == {"config_id", "extra"}, sorted(diff)
    assert payloads[config_id]["extra"]["ablation"] == ablation_llm_overrides(config_id)
    # A2 的 extra 不得被污染
    assert "ablation" not in payloads["A2"]["extra"]
