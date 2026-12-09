"""``BudgetGuard`` 的单测（方案 §7.11 / §7.12）。

覆盖：

1. 五个预算维度超限 → 各自对应的 ``Termination``；
2. 未超限 → ``check()`` 返回 ``None``；
3. 降级阶梯**逐级触发**（warn → 收紧 max_tokens → 强制 submit → 换小模型 → 终止降级）
   与**恢复**（使用率回落后等级回落）；
4. ``snapshot()`` 与 ``Budget.snapshot()`` 同构（可直接喂 ``budget_probe``）；
5. 降级事件与 ``degrade_counts`` 记账。
"""

from __future__ import annotations

from miniagent.agents.budget import DEFAULT_DEGRADE_LADDER, BudgetGuard
from miniagent.types import Budget


def _budget(**kwargs) -> Budget:
    """默认给一个「几乎不占预算」的 item 级预算。"""
    base = {
        "max_llm_calls": 100,
        "max_tool_calls": 100,
        "max_prompt_tokens": 100_000,
        "max_cost_usd": 10.0,
        "max_wall_seconds": 300,
        "warn_ratio": 0.8,
    }
    base.update(kwargs)
    return Budget(**base)


# ------------------------------------------------------------------ 1. 各维度超限
def test_check_returns_none_within_budget() -> None:
    guard = BudgetGuard(_budget())
    assert guard.check() is None
    assert guard.level() == 0
    assert guard.exceeded() is False


def test_llm_calls_exceeded() -> None:
    budget = _budget(max_llm_calls=10)
    budget.llm_calls = 10
    assert BudgetGuard(budget).check() == "max_llm_calls"


def test_tool_calls_exceeded() -> None:
    budget = _budget(max_tool_calls=10)
    budget.tool_calls = 10
    assert BudgetGuard(budget).check() == "max_tool_calls"


def test_prompt_tokens_exceeded() -> None:
    budget = _budget(max_prompt_tokens=1000)
    budget.prompt_tokens = 1000
    assert BudgetGuard(budget).check() == "budget_tokens"


def test_cost_exceeded() -> None:
    budget = _budget(max_cost_usd=0.5)
    budget.cost_usd = 0.5
    assert BudgetGuard(budget).check() == "budget_cost"


def test_wall_clock_exceeded() -> None:
    budget = _budget(max_wall_seconds=0)
    assert BudgetGuard(budget).check() == "wall_clock"


def test_check_matches_budget_exceeded() -> None:
    """guard 与 AgentLoop 用的是同一口径。"""
    budget = _budget(max_llm_calls=3)
    budget.llm_calls = 2
    guard = BudgetGuard(budget)
    assert guard.check() == budget.exceeded()
    budget.llm_calls = 3
    assert guard.check() == budget.exceeded() == "max_llm_calls"


# ------------------------------------------------------------------ 2. 降级阶梯逐级触发
def test_ladder_triggers_step_by_step() -> None:
    budget = _budget(max_llm_calls=100)
    guard = BudgetGuard(budget)

    assert guard.level() == 0
    budget.llm_calls = 80  # 0.8 → warn
    assert guard.level() == 1
    assert guard.should_warn() is True
    assert guard.should_tighten_max_tokens() is False

    budget.llm_calls = 85  # 0.85 → 收紧 max_tokens
    assert guard.level() == 2
    assert guard.should_tighten_max_tokens() is True
    assert guard.should_force_submit() is False

    budget.llm_calls = 90  # 0.90 → 强制 submit_answer
    assert guard.level() == 3
    assert guard.should_force_submit() is True
    assert guard.should_switch_model() is False

    budget.llm_calls = 95  # 0.95 → 换小模型
    assert guard.level() == 4
    assert guard.should_switch_model() is True

    budget.llm_calls = 100  # 1.0 → 终止并落 degraded
    assert guard.level() == 5
    assert guard.step() == "terminate_degraded"
    assert guard.check() == "max_llm_calls"


def test_ladder_matches_harness_contract() -> None:
    """默认阶梯与 harness 契约的 budget.degrade_ladder 逐项一致。"""
    import json
    from pathlib import Path

    contract_path = Path(__file__).resolve().parents[2] / "configs" / "harness_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    expected = contract["budget"]["degrade_ladder"]
    assert list(DEFAULT_DEGRADE_LADDER) == expected
    assert list(BudgetGuard(_budget()).degrade_ladder) == expected


def test_level_recovers_when_pressure_drops() -> None:
    budget = _budget(max_llm_calls=100)
    guard = BudgetGuard(budget)
    budget.llm_calls = 90
    assert guard.level() == 3
    assert guard.peak_level() == 3

    budget.llm_calls = 5  # 压力缓解 → 恢复
    assert guard.level() == 0
    assert guard.peak_level() == 3


def test_custom_ladder_is_respected() -> None:
    budget = _budget(max_llm_calls=100)
    guard = BudgetGuard(budget, degrade_ladder=["warn(0.5)", "tighten_max_tokens", "terminate_degraded"])

    budget.llm_calls = 49
    assert guard.level() == 0
    budget.llm_calls = 50
    assert guard.level() == 1
    budget.llm_calls = 80
    assert guard.level() == 2
    assert guard.step() == "tighten_max_tokens"


def test_warn_threshold_parsed_from_ladder() -> None:
    budget = _budget(max_llm_calls=100)
    guard = BudgetGuard(budget, degrade_ladder=["warn(0.3)", "terminate_degraded"])
    budget.llm_calls = 30
    assert guard.level() == 1
    assert guard.should_warn() is True


# ------------------------------------------------------------------ 3. 动作建议
def test_suggested_max_tokens_tightens_with_level() -> None:
    budget = _budget(max_llm_calls=100)
    guard = BudgetGuard(budget)
    assert guard.suggested_max_tokens(512) == 512

    budget.llm_calls = 85
    assert guard.suggested_max_tokens(512) == 256

    budget.llm_calls = 90
    assert guard.suggested_max_tokens(512) == 128


# ------------------------------------------------------------------ 4. 快照同构
def test_snapshot_is_isomorphic_to_budget_snapshot() -> None:
    budget = _budget()
    budget.llm_calls = 3
    guard = BudgetGuard(budget)
    assert guard.snapshot() == budget.snapshot()
    assert set(guard.snapshot()) == set(budget.snapshot())
    assert "llm_calls_left" in guard.snapshot()


# ------------------------------------------------------------------ 5. 降级记账
def test_degrade_events_and_counts() -> None:
    budget = _budget(max_llm_calls=100)
    guard = BudgetGuard(budget)

    budget.llm_calls = 85
    guard.level()
    budget.llm_calls = 90
    guard.level()

    counts = guard.degrade_counts()
    assert sum(counts.values()) == len(guard.events)
    assert set(counts) <= {"warn", "tighten_max_tokens", "force_submit_answer",
                           "switch_smaller_model", "terminate_degraded"}
    assert guard.events[0].level == 2
    assert guard.events[0].step == "tighten_max_tokens"


def test_guard_does_not_mutate_budget() -> None:
    budget = _budget(max_llm_calls=100)
    guard = BudgetGuard(budget)
    budget.llm_calls = 90
    guard.level()
    guard.check()
    assert budget.llm_calls == 90
