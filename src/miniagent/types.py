"""MiniAgent 的核心数据类型（方案 §7.2）。

**这是 S1 三个并行分片的共享契约**：`llm/`、`tools/`、`agents/` 都只依赖本模块，
因此各分片可以在不互相等待的情况下并行实现。禁止在本模块里 import 任何其它
`miniagent.*` 模块（否则会形成循环依赖）。

消息不变量（方案 §7.2）不在这里实现，而在 `miniagent.llm.message` 里实现并单测，
但本模块的 `LLMResponse.message` 字段是它的载体：**必须是完整的 assistant 消息**
（含 `reasoning_content` / `tool_calls`），因为 DeepSeek 要求带 `tools` 的请求把历史
`reasoning_content` 原样回传，否则返回 400。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# ------------------------------------------------------------------ 基础枚举
class Role(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"
    tool = "tool"


#: 工具错误分类（方案 §7.4）。`NONE` 表示成功。
ErrorKind = Literal[
    "NONE",
    "TOOL_NOT_FOUND",
    "ARG_JSON_ERROR",
    "ARG_SCHEMA_ERROR",
    "RUNTIME_ERROR",
    "TIMEOUT",
    "PERMISSION_DENIED",
    "BUDGET_EXCEEDED",
    "DUPLICATE_CALL",
    "SKIPPED",
]

#: Agent 的终止原因（方案 §7.6）。
Termination = Literal[
    "ok",
    "max_llm_calls",
    "max_tool_calls",
    "budget_tokens",
    "budget_cost",
    "wall_clock",
    "loop_detected",
    "validator_exhausted",
    "llm_error",
    "cancelled",
]


# ------------------------------------------------------------------ LLM 交互
@dataclass(frozen=True)
class ToolCall:
    """一次工具调用请求。

    ``arguments`` 只在 JSON 解析成功时有值；失败时 ``parse_error`` 带上错误文本，
    由 ToolRegistry 转成 ``ARG_JSON_ERROR`` observation 回灌（绝不抛异常）。
    """

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.arguments is not None and self.parse_error is None


@dataclass(frozen=True)
class Usage:
    """一次 LLM 调用的用量。cached 单列，**不**与 prompt_tokens 相加（方案 §20.1）。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    gpu_seconds: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            gpu_seconds=self.gpu_seconds + other.gpu_seconds,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "gpu_seconds": round(self.gpu_seconds, 4),
        }


@dataclass(frozen=True)
class LLMResponse:
    """一次 LLM 调用的完整结果。

    ``message`` 是**完整的 assistant 消息字典**（含 ``reasoning_content`` 与
    ``tool_calls``），必须原样 append 回 messages —— 这是 DeepSeek thinking+tools
    不返回 400 的前提（方案 §7.2 消息不变量 3）。
    """

    message: dict[str, Any]
    content: str | None
    reasoning: str | None
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str
    usage: Usage
    latency_ms: int
    model: str
    response_id: str | None = None
    #: **本次调用**实际发生的重试次数（0 = 一次成功）。
    #: 不用 `LLMClient.n_retries`（那是跨调用累计值，并发下按 item 差分会串味）。
    retries: int = 0

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


# ------------------------------------------------------------------ 预算
@dataclass
class Budget:
    """item 级预算（方案 §7.2 / §7.11）。

    运行期计数与上限放在一起，便于 BudgetGuard 统一判断与降级。
    「最大步数」= **LLM 调用次数**（方案 §8.4：LangGraph 的 super-step 与之不等价）。
    """

    max_llm_calls: int = 12
    max_tool_calls: int = 24
    max_prompt_tokens: int = 200_000
    max_cost_usd: float = 1.0
    max_wall_seconds: int = 300
    warn_ratio: float = 0.8

    # ---- 运行期计数（由 LLMClient / ToolRegistry / AgentLoop 累加）----
    llm_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    started_at: float = field(default_factory=time.monotonic)

    # ---------------------------------------------------------------- 查询
    @property
    def llm_calls_left(self) -> int:
        return max(0, self.max_llm_calls - self.llm_calls)

    @property
    def tool_calls_left(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls)

    @property
    def tokens_left(self) -> int:
        return max(0, self.max_prompt_tokens - self.prompt_tokens)

    @property
    def cost_left(self) -> float:
        return max(0.0, self.max_cost_usd - self.cost_usd)

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def wall_left(self) -> float:
        return max(0.0, self.max_wall_seconds - self.elapsed_seconds)

    def usage_ratio(self) -> float:
        """多维度里最紧张的那个维度的使用率（≥1 即超限）。"""
        ratios = [
            self.llm_calls / self.max_llm_calls if self.max_llm_calls else 0.0,
            self.tool_calls / self.max_tool_calls if self.max_tool_calls else 0.0,
            self.prompt_tokens / self.max_prompt_tokens if self.max_prompt_tokens else 0.0,
            self.cost_usd / self.max_cost_usd if self.max_cost_usd else 0.0,
            self.elapsed_seconds / self.max_wall_seconds if self.max_wall_seconds else 0.0,
        ]
        return max(ratios)

    def should_warn(self) -> bool:
        return self.usage_ratio() >= self.warn_ratio

    def exceeded(self) -> Termination | None:
        """返回首个超限维度对应的终止原因；未超限返回 None。"""
        if self.llm_calls >= self.max_llm_calls:
            return "max_llm_calls"
        if self.tool_calls >= self.max_tool_calls:
            return "max_tool_calls"
        if self.prompt_tokens >= self.max_prompt_tokens:
            return "budget_tokens"
        if self.cost_usd >= self.max_cost_usd:
            return "budget_cost"
        if self.elapsed_seconds >= self.max_wall_seconds:
            return "wall_clock"
        return None

    def add_usage(self, usage: Usage) -> None:
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.cached_tokens += usage.cached_tokens
        self.cost_usd += usage.cost_usd

    def snapshot(self) -> dict[str, Any]:
        """给 ``budget_probe`` 工具与 trace 用的只读快照。"""
        return {
            "llm_calls_left": self.llm_calls_left,
            "tool_calls_left": self.tool_calls_left,
            "tokens_left": self.tokens_left,
            "cost_left": round(self.cost_left, 6),
            "elapsed_s": round(self.elapsed_seconds, 2),
            "usage_ratio": round(self.usage_ratio(), 4),
        }


# ------------------------------------------------------------------ 工具与 Agent 结果
class ToolResult(BaseModel):
    """工具执行结果。**永不抛异常**：一切失败都变成可回灌的 observation。"""

    ok: bool
    content: str
    error_kind: ErrorKind = "NONE"
    meta: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """一个角色（或整条 item）的执行结果。"""

    ok: bool
    record: dict[str, Any] | None = None
    termination: Termination = "ok"
    degraded: bool = False
    steps: int = 0
    tool_calls: int = 0
    usage: Usage = Field(default_factory=Usage)
    notes: list[str] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}
