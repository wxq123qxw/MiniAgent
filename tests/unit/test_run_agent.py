"""``miniagent.runners.run_agent`` 的单元测试（S4 Agent 运行器）。

**全程离线**：MiniAgent 侧用假 LLM（照 ``tests/unit/test_supervisor.py`` 的 ``FakeLLM``
写法），LangGraph 侧用假 chat model（照 ``tests/unit/test_lg2.py`` 的 ``FakeChatModel``
写法）。**不联网、不调真实 vLLM / DeepSeek**。

覆盖：

1. 产物齐全 + item 级字段名与基线运行器对齐；
2. ``--resume`` 跳过已有终态分片 / ``--fresh`` 清空重跑；
3. ``config_order_for_seed`` 的确定性与「不同 seed 顺序不同」；
4. 漂移对照顺序（seed 块末尾补跑一次 B0）；
5. 三种 framework 的接线（miniagent / LG1 / LG2 都能跑通整条链路）。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from miniagent.runners.run_agent import (
    CONFIG_IDS,
    DRIFT_CONTROL_CONFIG,
    config_order_for_seed,
    drift_control_order,
    load_matrix,
    matrix_framework,
    run_experiment,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: 与基线运行器对齐的 item 级字段名（S4 打分器依赖它们，**不能改名**）。
ITEM_FIELDS = (
    "idx",
    "termination",
    "llm_calls",
    "tool_calls",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "cost_usd",
    "latency_ms",
    "retries",
    "truncated_calls",
    "parse_ok",
    "finish_reason",
    "degraded",
    "failures",
)

#: 角色识别标记：**只看该段的指令文案**（``Supervisor._instruction`` 的固定句式）。
#: 不能扫整条消息：A3 会把经验规则表整段注入 system，规则文本里同样出现
#: 「字词释义」这类词，扫全文会认错角色。
_ROLE_MARKERS = (
    ("「字词释义」这一段", "solver_words"),
    ("「诗句翻译」这一段", "solver_sents"),
    ("「情感选择」这一段", "solver_emotion"),
    ("判断本题诗句是否包含典故", "solver_task2"),
)


# ------------------------------------------------------------------ 假 LLM（MiniAgent 侧）
def _extract_payload(messages: Sequence[Any]) -> tuple[str, dict[str, Any]]:
    """从消息里抠出 ``TaskSpec.render()`` 载荷：``(role, item)``。

    角色从载荷的 ``instruction``（该段指令文案）判定；题面从 ``item`` 取。
    """
    role = ""
    item: dict[str, Any] = {}
    for message in reversed(list(messages)):
        if isinstance(message, str):
            content = message
        elif isinstance(message, dict):
            content = message.get("content")
        else:
            content = getattr(message, "content", "")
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


def _role_of(messages: Sequence[Any]) -> str:
    role, _ = _extract_payload(messages)
    return role or "unknown"


class FakeLLM:
    """按角色 + 题面返回脚本化的 ``submit_answer`` 工具调用（离线）。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        from miniagent.types import LLMResponse, ToolCall, Usage

        role = _role_of(messages)
        _, item = _extract_payload(messages)
        idx = int(item.get("idx") or 0)
        words = {str(w): "这是该字词在诗中的含义。" for w in (item.get("qa_words") or [])}
        sents = {str(s): "这是该诗句的白话译文。" for s in (item.get("qa_sents") or [])}
        payload = {
            "idx": idx,
            "ans_qa_words": words if role == "solver_words" else {},
            "ans_qa_sents": sents if role == "solver_sents" else {},
            "choose_id": "A" if role == "solver_emotion" else "",
        }
        if role == "solver_task2":
            payload = {"idx": idx, "flag": 1, "answer": "典故：这是典故的释义。"}
        self.calls.append({"role": role, "idx": idx})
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


# ------------------------------------------------------------------ 假 chat model（LangGraph 侧）
class _BoundModel:
    def __init__(self, parent: "FakeChatModel", bound: dict[str, Any]) -> None:
        self._parent = parent
        self._bound = bound

    async def ainvoke(self, messages: Sequence[Any], **kwargs: Any) -> Any:
        return self._parent._respond(self._bound, messages)


class FakeChatModel:
    """假 chat model（LG2 侧）：``bind()`` → ``ainvoke()``，按角色 + 题面作答。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def bind(self, **kwargs: Any) -> _BoundModel:
        return _BoundModel(self, dict(kwargs))

    def _respond(self, bound: dict[str, Any], messages: Sequence[Any]) -> Any:
        from langchain_core.messages import AIMessage

        role, item = _extract_payload(messages)
        idx = int(item.get("idx") or 0)
        words = {str(w): "这是该字词在诗中的含义。" for w in (item.get("qa_words") or [])}
        sents = {str(s): "这是该诗句的白话译文。" for s in (item.get("qa_sents") or [])}
        args: dict[str, Any] = {
            "idx": idx,
            "ans_qa_words": words if role == "solver_words" else {},
            "ans_qa_sents": sents if role == "solver_sents" else {},
            "choose_id": "A" if role == "solver_emotion" else "",
        }
        if role == "solver_task2":
            args = {"idx": idx, "flag": 1, "answer": "典故：这是典故的释义。"}
        self.calls.append({"role": role, "idx": idx, "tools": bound.get("tools")})
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "submit_answer", "args": args, "id": f"c{len(self.calls)}", "type": "tool_call"}
            ],
        )


class ScriptedChatModel(BaseChatModel):
    """LG1 侧的假 chat model（``create_agent`` 需要 ``bind_tools`` 与 ``ainvoke``）。"""

    calls: list[dict[str, Any]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        self.calls.append({"tools": tools, "tool_choice": kwargs.get("tool_choice")})
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        contents = [str(getattr(m, "content", "") or "") for m in messages]
        role, item = _extract_payload(contents)
        idx = int(item.get("idx") or 0)
        words = {str(w): "这是该字词在诗中的含义。" for w in (item.get("qa_words") or [])}
        sents = {str(s): "这是该诗句的白话译文。" for s in (item.get("qa_sents") or [])}
        args: dict[str, Any] = {
            "idx": idx,
            "ans_qa_words": words if role == "solver_words" else {},
            "ans_qa_sents": sents if role == "solver_sents" else {},
            "choose_id": "A" if role == "solver_emotion" else "",
        }
        if role == "solver_task2":
            args = {"idx": idx, "flag": 1, "answer": "典故：这是典故的释义。"}
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": "submit_answer", "args": args, "id": f"c{len(self.calls)}", "type": "tool_call"}
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def _llm_type(self) -> str:
        return "scripted"

# ------------------------------------------------------------------ 矩阵级纯函数
def test_config_order_for_seed_is_deterministic() -> None:
    """同一个 seed → 同一个顺序（可复现）。"""
    configs = ["A2", "A3", "LG2", "LG1", "B0"]
    first = config_order_for_seed(20261101, configs)
    second = config_order_for_seed(20261101, list(reversed(configs)))
    assert first == second
    assert sorted(first) == sorted(configs)


def test_config_order_differs_between_seeds() -> None:
    """不同 seed → 顺序不同（避免「固定顺序 = 缓存冷热」）。"""
    configs = ["A2", "A3", "LG2", "LG1", "B0", "B0N", "TRIV", "A1"]
    orders = {seed: config_order_for_seed(seed, configs) for seed in (20261101, 20261102, 20261103)}
    assert len(set(map(tuple, orders.values()))) > 1, orders


def test_drift_control_order_appends_b0_at_the_end() -> None:
    """每个 seed 块末尾补跑一次 B0 作漂移对照。"""
    configs = ["A2", "LG2", "B0"]
    order = drift_control_order(20261101, configs)
    assert order[-1] == DRIFT_CONTROL_CONFIG
    assert order.count(DRIFT_CONTROL_CONFIG) == 2  # 随机序里一次 + 块尾漂移对照一次
    assert order[:-1] == config_order_for_seed(20261101, configs)


def test_matrix_is_the_single_source_of_framework() -> None:
    """framework 来自实验矩阵，不是本模块硬编码。"""
    matrix = load_matrix()
    assert matrix_framework("A2", matrix=matrix) == "miniagent"
    assert matrix_framework("LG2", matrix=matrix) == "langgraph"
    assert matrix_framework("B0", matrix=matrix) == "none"
    config_ids = {str(c["id"]) for c in matrix["configs"]}
    ablation_ids = {str(x) for x in (matrix.get("ablations") or {}).get("run") or []}
    # CONFIG_IDS 里的每一项都必须能在矩阵里找到（configs 段或 ablations.run 段）
    assert set(CONFIG_IDS) <= config_ids | ablation_ids
    # 消融臂的 framework 跟随 base（A2 → miniagent）
    assert matrix_framework("ABL_NO_VERIFIER", matrix=matrix) == "miniagent"


# ------------------------------------------------------------------ 端到端（离线）
def _run(config_id: str, out: Path, **kwargs: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "config_id": config_id,
        "track": "A",
        "eval_set": "eval_task1_p1dev",
        "split": None,
        "seed": 20261101,
        "concurrency": 2,
        "out": out,
        "limit": 3,
    }
    params.update(kwargs)
    return asyncio.run(run_experiment(**params))


def test_miniagent_run_produces_baseline_isomorphic_artifacts(tmp_path: Path) -> None:
    """A2：产物齐全 + item 级字段名与基线运行器对齐。"""
    llm = FakeLLM()
    summary = _run("A2", tmp_path / "run_a2", llm=llm)

    out = tmp_path / "run_a2"
    for name in ("config.json", "predictions.json", "items.jsonl", "summary.json"):
        assert (out / name).exists(), name
    assert (out / "records").is_dir() and (out / "items").is_dir()

    metas = [json.loads(line) for line in (out / "items.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(metas) == 3
    for meta in metas:
        assert tuple(meta.keys()) == ITEM_FIELDS, meta.keys()
        assert meta["idx"] >= 0
        assert isinstance(meta["failures"], list)
        assert meta["llm_calls"] >= 1

    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((out / "records").glob("*.json"))
    ]
    assert len(records) == 3
    for rec in records:
        assert set(rec.keys()) == {"idx", "ans_qa_words", "ans_qa_sents", "choose_id"}

    preds = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
    assert set(preds.keys()) == {"task1", "task2"}
    assert len(preds["task1"]) == 3

    resolved = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert resolved["framework"] == "miniagent"
    assert resolved["config_id"] == "A2"
    assert len(resolved["config_sha256"]) == 64
    assert summary["framework"] == "miniagent"
    assert summary["n_failed_items"] == 0
    assert llm.calls, "假 LLM 必须真的被调到"


def test_resume_skips_finished_shards_and_fresh_reruns(tmp_path: Path) -> None:
    """``--resume`` 跳过已有终态分片；``--fresh`` 清空重跑。"""
    out = tmp_path / "run_resume"
    llm = FakeLLM()
    _run("A2", out, llm=llm)
    calls_after_first = len(llm.calls)
    assert calls_after_first > 0

    # resume：分片齐全 → 一条都不该再跑
    _run("A2", out, llm=llm, resume=True)
    assert len(llm.calls) == calls_after_first

    # fresh：清空重跑 → LLM 会被再次调用
    _run("A2", out, llm=llm, fresh=True)
    assert len(llm.calls) > calls_after_first


def test_lg2_backend_runs_end_to_end(tmp_path: Path) -> None:
    """LG2：假 chat model 也能把整条链路跑通（产物同构）。"""
    model = FakeChatModel()
    summary = _run("LG2", tmp_path / "run_lg2", model=model)

    out = tmp_path / "run_lg2"
    metas = [json.loads(line) for line in (out / "items.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(metas) == 3
    for meta in metas:
        assert tuple(meta.keys()) == ITEM_FIELDS
    assert summary["framework"] == "langgraph"
    assert summary["backend"] == "langgraph"
    assert model.calls, "假 chat model 必须真的被调到"


def test_lg1_backend_runs_end_to_end(tmp_path: Path) -> None:
    """LG1：``create_agent`` 侧的假 chat model 也能跑通。"""
    model = ScriptedChatModel()
    summary = _run("LG1", tmp_path / "run_lg1", model=model)

    out = tmp_path / "run_lg1"
    metas = [json.loads(line) for line in (out / "items.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(metas) == 3
    for meta in metas:
        assert tuple(meta.keys()) == ITEM_FIELDS
    assert summary["framework"] == "langgraph"
    assert model.calls, "假 chat model 必须真的被调到"


def test_rejects_configs_outside_the_matrix(tmp_path: Path) -> None:
    """不在实验矩阵里的配置 → 明确失败（不静默跑）。"""
    with pytest.raises(KeyError):
        _run("NOPE", tmp_path / "run_bad")
