"""框架对照的**契约检查**（方案 §8.2，硬门禁）。

方案原文：同一 item、同一 harness 下，两套框架的 **LLM 调用次数相等**、**prompt token 数相差 ≤2%**；
不通过就说明拓扑/上下文没对齐，**实验不得开始**。

**适用范围**：本检查针对 **MiniAgent ↔ LG2**（拓扑受控的公平对照）。
LG1（``create_agent`` 预置工厂）是**单 agent** 拓扑，调用次数本来就不同，
**不适用**本契约——它的模型侧 tools 数组还是 LangChain 派生的（见 ``lg1.py`` 的说明），
属于「用现成工厂能拿到什么」这一问题的固有代价。

**两种用法**

- :func:`check_contract`：已经拿到两边的运行结果（``LGRunResult`` 或等价结构）时直接比；
- :func:`check_from_run_dirs`：S4 跑完真实 run 之后，从两个 run 目录的 ``items.jsonl`` 读，
  逐 item 比对并汇总（跨 item 的差异要暴露出来，不能被平均掉）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

#: prompt token 允许的相对差异（§8.2）。
DEFAULT_TOKEN_TOLERANCE = 0.02


@dataclass
class SideStats:
    """一侧的汇总统计。"""

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    n_items: int = 0


@dataclass
class ContractReport:
    """契约检查结果。"""

    miniagent: SideStats
    langgraph: SideStats
    tolerance: float = DEFAULT_TOKEN_TOLERANCE
    mismatched_items: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def calls_equal(self) -> bool:
        return self.miniagent.llm_calls == self.langgraph.llm_calls

    @property
    def token_ratio(self) -> float:
        base = self.miniagent.prompt_tokens
        if base <= 0:
            return 0.0
        return abs(self.langgraph.prompt_tokens - base) / base

    @property
    def passed(self) -> bool:
        return (
            self.calls_equal
            and self.token_ratio <= self.tolerance
            and not self.mismatched_items
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "calls_equal": self.calls_equal,
            "token_ratio": round(self.token_ratio, 6),
            "tolerance": self.tolerance,
            "miniagent": vars(self.miniagent),
            "langgraph": vars(self.langgraph),
            "mismatched_items": list(self.mismatched_items),
            "notes": list(self.notes),
        }


def _stats_from_obj(obj: Any) -> SideStats:
    """从 ``LGRunResult`` / item meta dict / 任何带同名字段的对象取统计。"""
    if isinstance(obj, Mapping):
        get = obj.get
    else:
        get = lambda key, default=0: getattr(obj, key, default)  # noqa: E731
    return SideStats(
        llm_calls=int(get("llm_calls", 0) or 0),
        prompt_tokens=int(get("prompt_tokens", 0) or 0),
        completion_tokens=int(get("completion_tokens", 0) or 0),
        tool_calls=int(get("tool_calls", 0) or 0),
        n_items=1,
    )


def check_contract(
    *,
    miniagent: Any,
    langgraph: Any,
    tolerance: float = DEFAULT_TOKEN_TOLERANCE,
    notes: Iterable[str] = (),
) -> ContractReport:
    """比对两侧的**单条 item** 结果。"""
    return ContractReport(
        miniagent=_stats_from_obj(miniagent),
        langgraph=_stats_from_obj(langgraph),
        tolerance=tolerance,
        notes=list(notes),
    )


def _read_items(run_dir: Path) -> dict[int, dict[str, Any]]:
    path = Path(run_dir) / "items.jsonl"
    out: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            meta = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(meta, dict) and "idx" in meta:
            out[int(meta["idx"])] = meta
    return out


def check_from_run_dirs(
    miniagent_dir: Path,
    langgraph_dir: Path,
    *,
    tolerance: float = DEFAULT_TOKEN_TOLERANCE,
) -> ContractReport:
    """S4 用：从两个真实 run 目录逐 item 比对并汇总。

    只比对**两侧都有**的 idx；缺 item 记进 ``mismatched_items``（不静默跳过）。
    """
    a = _read_items(miniagent_dir)
    b = _read_items(langgraph_dir)
    shared = sorted(set(a) & set(b))
    report = ContractReport(
        miniagent=SideStats(),
        langgraph=SideStats(),
        tolerance=tolerance,
    )
    for idx in shared:
        sa = _stats_from_obj(a[idx])
        sb = _stats_from_obj(b[idx])
        report.miniagent.llm_calls += sa.llm_calls
        report.miniagent.prompt_tokens += sa.prompt_tokens
        report.miniagent.completion_tokens += sa.completion_tokens
        report.miniagent.tool_calls += sa.tool_calls
        report.langgraph.llm_calls += sb.llm_calls
        report.langgraph.prompt_tokens += sb.prompt_tokens
        report.langgraph.completion_tokens += sb.completion_tokens
        report.langgraph.tool_calls += sb.tool_calls
        if sa.llm_calls != sb.llm_calls:
            report.mismatched_items.append(
                f"idx={idx}: llm_calls {sa.llm_calls} vs {sb.llm_calls}"
            )
        if sa.prompt_tokens > 0 and sb.prompt_tokens > 0:
            ratio = abs(sb.prompt_tokens - sa.prompt_tokens) / sa.prompt_tokens
            if ratio > tolerance:
                report.mismatched_items.append(
                    f"idx={idx}: prompt_tokens {sa.prompt_tokens} vs {sb.prompt_tokens}"
                    f"（差 {ratio:.1%} > {tolerance:.0%}）"
                )
    report.miniagent.n_items = len(shared)
    report.langgraph.n_items = len(shared)
    missing = sorted(set(a) ^ set(b))
    if missing:
        report.mismatched_items.append(f"两侧 item 集合不一致：{missing}")
    if not shared:
        report.notes.append("两侧没有共同 item，契约检查无意义")
    return report
