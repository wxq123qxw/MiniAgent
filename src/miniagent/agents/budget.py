"""``BudgetGuard``（方案 §7.11）：item 级预算的实时判断与降级阶梯。

职责：

1. **超限判定**：把 :class:`miniagent.types.Budget` 的运行期计数映射成
   :data:`miniagent.types.Termination`（方案 §7.12「Agent 预算 → termination 落盘」）。
2. **降级阶梯**：``warn(0.8)`` → 收紧 ``max_tokens`` → 强制 ``submit_answer`` →
   换小模型 → 终止并落 ``degraded``。阶梯与
   ``configs/harness_contract.json`` 的 ``budget.degrade_ladder`` **逐项对齐**。
3. **降级记账**：每次进入新等级记一条事件（供调用方写 span，属性
   ``miniagent.degrade_level``）并计入 ``degrade_counts``（进 run summary）。

依赖方向（方案 §7.1）：本模块**只依赖标准库 + ``miniagent.types``**，不 import
``miniagent.tools`` / ``miniagent.eval`` / ``miniagent.llm``。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from miniagent.types import Budget, Termination

__all__ = [
    "BudgetGuard",
    "DEFAULT_DEGRADE_LADDER",
    "DEGRADE_LEVEL_ATTR",
    "DegradeEvent",
]

#: 默认降级阶梯（与 ``configs/harness_contract.json`` 的 ``budget.degrade_ladder`` 一致）。
DEFAULT_DEGRADE_LADDER: tuple[str, ...] = (
    "warn(0.8)",
    "tighten_max_tokens",
    "force_submit_answer",
    "switch_smaller_model",
    "terminate_degraded",
)

#: 降级 span 的属性名（方案 §7.11：每次降级写 span ``miniagent.degrade_level``）。
DEGRADE_LEVEL_ATTR = "miniagent.degrade_level"

#: 阶梯里「终止并降级落盘」那一步的名字。
TERMINATE_STEP = "terminate_degraded"

#: 阶梯里「只告警」那一步的名字（阈值从 ``warn(x)`` 里解析）。
WARN_STEP = "warn"

_STEP_RE = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\((?P<arg>[0-9]*\.?[0-9]+)\)$")

#: 阈值比较的容差（避免 0.8 + 0.2 * 1/4 这类浮点误差把 0.85 判成「未达标」）。
_EPS = 1e-9


def _met(ratio: float, threshold: float) -> bool:
    """使用率是否达到阈值（带容差）。"""
    return ratio >= threshold - _EPS


@dataclass(frozen=True)
class DegradeEvent:
    """一次降级事件（调用方据此写 span）。"""

    level: int
    step: str
    usage_ratio: float
    at: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "step": self.step,
            "usage_ratio": round(self.usage_ratio, 4),
            "at": self.at,
        }


class BudgetGuard:
    """item 级预算守卫。

    用法::

        guard = BudgetGuard(budget)
        if guard.check() is not None:
            ...          # 超限，按 termination 落盘（degraded=True）
        if guard.should_force_submit():
            tool_choice = SUBMIT_TOOL_CHOICE

    Args:
        budget: 运行期预算（计数由 LLMClient / ToolRegistry / AgentLoop 累加）。
        degrade_ladder: 降级阶梯；``None`` 用
            :data:`DEFAULT_DEGRADE_LADDER`（与 harness 契约一致）。
    """

    budget: Budget
    degrade_ladder: tuple[str, ...] = DEFAULT_DEGRADE_LADDER
    events: list[DegradeEvent] = field(default_factory=list)
    _peak_level: int = 0

    def __init__(
        self,
        budget: Budget,
        *,
        degrade_ladder: Sequence[str] | None = None,
    ) -> None:
        self.budget = budget
        self.degrade_ladder = tuple(
            str(s) for s in (degrade_ladder if degrade_ladder is not None else DEFAULT_DEGRADE_LADDER)
        )
        self.events = []
        self._peak_level = 0

    # ------------------------------------------------------------------ 超限判定
    def check(self) -> Termination | None:
        """超限则返回终止原因，否则 ``None``。

        直接复用 :meth:`miniagent.types.Budget.exceeded`，保证与 AgentLoop 里的
        预算前置检查**同一口径**（同一个维度优先级）。
        """
        return self.budget.exceeded()

    def exceeded(self) -> bool:
        """是否已超限。"""
        return self.check() is not None

    # ------------------------------------------------------------------ 降级阶梯
    def level(self) -> int:
        """当前所处的降级等级：``0``=正常，``>=1`` 表示已进入阶梯第几级。

        等级由**当前**预算使用率实时推导（不是单调计数器）：使用率回落到阈值以下时
        等级会回落（恢复），便于「预算压力缓解后撤销收紧」的场景。
        """
        ratio = self.budget.usage_ratio()
        level = 0
        for _name, threshold in self._thresholds():
            if _met(ratio, threshold):
                level += 1
            else:
                break
        if level > self._peak_level:
            self._peak_level = level
            self.events.append(
                DegradeEvent(
                    level=level,
                    step=self._step_name(level),
                    usage_ratio=ratio,
                    at=time.time(),
                )
            )
        return level

    def peak_level(self) -> int:
        """历史最高降级等级（进 run summary 的 ``degrade_counts``）。"""
        return self._peak_level

    def step(self) -> str | None:
        """当前等级对应的阶梯步骤名；等级 0 返回 ``None``。"""
        level = self.level()
        return self._step_name(level) if level else None

    def active_steps(self) -> list[str]:
        """当前已触发的所有阶梯步骤名。"""
        ratio = self.budget.usage_ratio()
        active: list[str] = []
        for name, threshold in self._thresholds():
            if _met(ratio, threshold):
                active.append(name)
            else:
                break
        return active

    def degrade_counts(self) -> dict[str, int]:
        """各降级步骤的触发次数（方案 §7.11：计入 summary 的 ``degrade_counts``）。"""
        counts: dict[str, int] = {}
        for event in self.events:
            counts[event.step] = counts.get(event.step, 0) + 1
        return counts

    # ------------------------------------------------------------------ 动作建议
    def should_warn(self) -> bool:
        """是否到了告警档（``warn(x)`` 步骤触发）。"""
        return any(name.startswith(WARN_STEP) for name in self.active_steps())

    def should_tighten_max_tokens(self) -> bool:
        """是否应收紧 ``max_tokens``。"""
        return "tighten_max_tokens" in self.active_steps()

    def should_force_submit(self) -> bool:
        """是否应强制 ``submit_answer``（收敛）。"""
        return "force_submit_answer" in self.active_steps()

    def should_switch_model(self) -> bool:
        """是否应换更小的模型。"""
        return "switch_smaller_model" in self.active_steps()

    def suggested_max_tokens(self, base: int) -> int:
        """按当前降级等级给出的 ``max_tokens`` 建议值。

        - 正常 / 仅告警：原值；
        - ``tighten_max_tokens``：折半；
        - ``force_submit_answer`` 及以上：折到四分之一（最小 64）。
        """
        level = self.level()
        value = max(1, int(base))
        if level >= 3:
            value = max(64, value // 4)
        elif level >= 2:
            value = max(64, value // 2)
        return value

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> dict[str, Any]:
        """与 :meth:`miniagent.types.Budget.snapshot` **同构**的只读快照。

        键集合与取值完全一致，因此可以直接喂给 ``budget_probe`` 工具
        （``miniagent.tools.builtin.budget_probe``）。
        """
        return dict(self.budget.snapshot())

    # ------------------------------------------------------------------ 内部
    def _thresholds(self) -> list[tuple[str, float]]:
        """阶梯每一步的触发阈值（使用率）。

        - ``warn(x)`` 用显式阈值 ``x``（契约里是 0.8）；
        - 其余「动作」步骤在 ``warn`` 阈值到 1.0 之间**等距**分布（保证严格递增、
          终止步严格晚于换模型步）；
        - ``terminate_degraded`` 阈值固定 1.0（与 :meth:`Budget.exceeded` 对齐：
          使用率 ≥1 时必有某个维度超限）。
        """
        steps = self.degrade_ladder or DEFAULT_DEGRADE_LADDER
        names: list[str] = []
        explicit: dict[str, float] = {}
        for raw in steps:
            match = _STEP_RE.match(raw.strip())
            if match:
                name = match.group("name")
                explicit[name] = float(match.group("arg"))
            else:
                name = raw.strip()
            names.append(name)

        warn_threshold = explicit.get(WARN_STEP, self.budget.warn_ratio)
        warn_threshold = min(max(warn_threshold, 0.0), 1.0)

        actionable = [
            n
            for n in names
            if n != WARN_STEP and n != TERMINATE_STEP
        ]
        thresholds: list[tuple[str, float]] = []
        for name in names:
            if name == WARN_STEP:
                thresholds.append((name, round(warn_threshold, 6)))
            elif name == TERMINATE_STEP:
                thresholds.append((name, 1.0))
            else:
                index = actionable.index(name)
                step = (index + 1) / (len(actionable) + 1)
                value = warn_threshold + (1.0 - warn_threshold) * step
                thresholds.append((name, round(value, 6)))
        return thresholds

    def _step_name(self, level: int) -> str:
        thresholds = self._thresholds()
        if level <= 0:
            return ""
        index = min(level, len(thresholds)) - 1
        return thresholds[index][0]
