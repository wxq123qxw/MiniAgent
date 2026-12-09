"""``lgbaseline.lg2`` 的 **token 记账** 回归测试。

**被锁的坑**：``LG2Runner._add_usage`` 把每次调用的 usage **就地累加**进
**角色级** ``usage``（即「本角色历次调用之和」）。历史上 item 级 ``budget``
在调用它之后，把这个**角色级累计值**又加进了 budget → 第 k 次调用加进
budget 的是「前 k 次之和」→ **三角累加**（token 计数被放大成 O(k²)）。

本测试锁住修复后的口径：

* item 级 ``budget`` 的 prompt / completion token == **各次调用 usage 之和**；
* 角色级累计（``result.role_usage``）语义**未被破坏**；
* 3 次以上、且每次 usage 递增的调用下，修复值与「三角累加」值**明显不同**
  （旧实现会得到明显更大的值 → 测试能区分两者）。

**离线**：假的 chat model（脚本化的 ``AIMessage``，带 ``usage_metadata``），
不连 vLLM / DeepSeek；工具侧用真实 ``ToolRegistry``。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage

from lgbaseline.lg2 import LG2Config, LG2Runner, TASK1_ROLES
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.registry import ToolRegistry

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

#: 角色识别标记（取自 supervisor 的段指令文案，与 ``tests/unit/test_lg2.py`` 同口径）。
_ROLE_MARKERS = (
    ("字词释义", "solver_words"),
    ("诗句翻译", "solver_sents"),
    ("情感选择", "solver_emotion"),
    ("典故", "solver_task2"),
)


# ------------------------------------------------------------------ 测试夹具


def make_registry(task: str = "task1") -> ToolRegistry:
    toolset = f"{task}_trackA.json"
    reg = ToolRegistry(toolset_path=CONFIGS / "toolsets" / toolset)
    register_builtin_tools(reg, task=task)
    return reg


class _BoundModel:
    """``bind()`` 的产物：共享父模型的调用游标与 usage 记录。"""

    def __init__(self, parent: "UsageChatModel", bound: dict[str, Any]) -> None:
        self._parent = parent
        self._bound = bound

    async def ainvoke(self, messages: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        return self._parent._respond(self._bound, messages)


class UsageChatModel:
    """假的 chat model：每次调用返回一个**带 usage** 的 ``AIMessage``。

    * ``usage`` **每次调用递增**（第 n 次：prompt = ``100 + 50 * n``），
      这样「各次调用之和」与「三角累加」必然不同 → 测试能区分修好与没修好；
    * 回复恒为**不可解析的纯文本** → 每个角色都会在段内校验上重试，
      于是**同一个角色**必然产生多次调用（真实覆盖「多次调用累加到
      item 级 budget」这条路径）；
    * 记录每次调用的 usage，便于断言期望值。
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.usages: list[dict[str, int]] = []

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

    def _respond(self, bound: dict[str, Any], messages: Sequence[BaseMessage]) -> AIMessage:
        n = len(self.calls) + 1
        usage = {
            "prompt_tokens": 100 + 50 * n,
            "completion_tokens": 10 + 5 * n,
            "cached_tokens": 0,
        }
        role = self._role_of(messages)
        self.calls.append({"role": role, "usage": usage})
        self.usages.append(usage)
        return AIMessage(
            content="这里没有任何可解析的 JSON。",
            usage_metadata={
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
                "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"],
            },
        )


def make_runner(**config_kwargs: Any) -> tuple[LG2Runner, UsageChatModel]:
    cfg = LG2Config.from_contract(
        task_kind="task1",
        track="trackA",
        toolset_id="task1_trackA",
        **config_kwargs,
    )
    model = UsageChatModel()
    return LG2Runner(model=model, registry=make_registry("task1"), config=cfg), model


def run(coro):  # type: ignore[no-untyped-def]
    return asyncio.run(coro)


def _triangular(values: Sequence[int]) -> int:
    """旧实现（三角累加）会得到的值：``sum(前缀和)``。"""
    total = 0
    acc = 0
    for value in values:
        acc += value
        total += acc
    return total


# ------------------------------------------------------------------ 记账口径


def test_item_budget_token_counts_equal_sum_of_per_call_usages() -> None:
    """item 级 budget 的 token == **各次调用 usage 之和**（不是三角累加）。"""
    runner, model = make_runner()
    result = run(runner.run_item(ITEM))

    # 前置：真的走了多次调用（否则本测试无法区分两种实现）。
    assert len(model.usages) >= 3, "测试前提失败：调用次数不足 3 次"
    assert result.llm_calls == len(model.usages)

    expected_prompt = sum(u["prompt_tokens"] for u in model.usages)
    expected_completion = sum(u["completion_tokens"] for u in model.usages)

    assert result.prompt_tokens == expected_prompt
    assert result.completion_tokens == expected_completion

    # **区分修好 / 没修好**：旧实现会把「角色级累计值」加进 budget。
    buggy_prompt = _triangular([u["prompt_tokens"] for u in model.usages])
    buggy_completion = _triangular([u["completion_tokens"] for u in model.usages])
    assert buggy_prompt > expected_prompt, "usage 递增时三角值必须更大"
    assert buggy_completion > expected_completion
    assert result.prompt_tokens != buggy_prompt
    assert result.completion_tokens != buggy_completion


def test_role_level_cumulative_usage_semantics_are_preserved() -> None:
    """角色级累计（``role_usage``）语义未被破坏：仍是**该角色本轮**调用之和。

    注意口径：``role_usage[role]`` 记的是该角色**最后一次尝试**的累计值
    （回灌重试时会被覆盖，见 ``lg2.py`` 的 ``role_usage[role] = outcome["usage"]``），
    所以这里取该角色**最后 ``llm_calls`` 次**调用来比对。
    """
    runner, model = make_runner()
    result = run(runner.run_item(ITEM))

    role_usage = getattr(result, "role_usage")
    assert role_usage, "没有角色级 usage 记录"

    by_role: dict[str, list[int]] = {}
    for call in model.calls:
        by_role.setdefault(call["role"], []).append(call["usage"]["prompt_tokens"])

    # 至少有一个角色真的被调用过多次（多轮 / 多角色路径）。
    assert any(len(values) > 1 for values in by_role.values())

    for role, values in by_role.items():
        if role not in role_usage:
            continue
        last_attempt_calls = int(role_usage[role]["llm_calls"])
        assert last_attempt_calls >= 1
        assert len(values) >= last_attempt_calls
        window = values[-last_attempt_calls:]
        assert role_usage[role]["prompt_tokens"] == sum(window)

    # 角色级累计是 item 级 budget 的**子集**（每角色只记最后一次尝试）。
    total_role_prompt = sum(int(role_usage[role]["prompt_tokens"]) for role in role_usage)
    assert 0 < total_role_prompt <= result.prompt_tokens


def test_add_usage_returns_per_call_delta_and_keeps_cumulative() -> None:
    """``_add_usage`` 返回**本次**增量，同时仍然就地累加角色级计数。"""
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    responses = [
        AIMessage(
            content="x",
            usage_metadata={"input_tokens": 11, "output_tokens": 3, "total_tokens": 14},
        ),
        AIMessage(
            content="x",
            usage_metadata={"input_tokens": 22, "output_tokens": 4, "total_tokens": 26},
        ),
    ]
    deltas = [LG2Runner._add_usage(usage, response) for response in responses]

    assert deltas == [
        {"prompt_tokens": 11, "completion_tokens": 3, "cached_tokens": 0},
        {"prompt_tokens": 22, "completion_tokens": 4, "cached_tokens": 0},
    ]
    # 角色级累计 = 各次之和。
    assert usage == {
        "prompt_tokens": 33,
        "completion_tokens": 7,
        "cached_tokens": 0,
    }
    # item 级口径 = 各次之和（用 delta 累加）。
    assert sum(d["prompt_tokens"] for d in deltas) == usage["prompt_tokens"]


def test_missing_usage_counts_as_zero() -> None:
    """没有 usage 的 response 按 0 计（不改变既有语义）。"""
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    delta = LG2Runner._add_usage(usage, AIMessage(content="x"))
    assert delta == {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    assert usage["prompt_tokens"] == 0


def test_roles_are_the_task1_role_set() -> None:
    """夹具自检：角色集合与 LG2 的 task1 一致（避免测试悄悄跑偏）。"""
    assert TASK1_ROLES == ("solver_words", "solver_sents", "solver_emotion")
