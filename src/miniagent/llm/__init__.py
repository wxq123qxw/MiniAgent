"""LLM 接入层（方案 §7.3 / §7.2）。

- `Backend` / `backend_from_tracks`：两轨后端定义（vLLM 本地 / DeepSeek 云端）。
- `LLMClient`：一个 OpenAI 兼容出口——启动自检、重试、熔断、限流、记账、thinking、
  strict 工具、cassette 离线重放、trace span。
- `message`：四条消息不变量（DeepSeek thinking+tools 返回 400 的根因）。

依赖方向：`llm` → `types` + `trace`（不 import tools/agents/eval）。

S0 阶段的 `minimal.py`（B0/B1 基线用的最小客户端）已在 S1 删除：基线运行器
`runners/run_baseline.py` 全面切到 `LLMClient`，避免两套 Usage/ChatResult 并存。
切换时请求体逐字段保持一致；差异只有并发来源、预算降级与重试记账三处，
均在 `run_baseline.build_client` 里显式处理并写进注释。
"""
from __future__ import annotations

from miniagent.llm.client import (
    Backend,
    CircuitOpenError,
    LLMClient,
    LLMError,
    backend_from_tracks,
)
from miniagent.llm.message import (
    MessageInvariantError,
    append_assistant,
    append_tool_results,
    assert_message_invariants,
    assert_tools_stable,
    tools_fingerprint,
)

__all__ = [
    "Backend",
    "CircuitOpenError",
    "LLMClient",
    "LLMError",
    "MessageInvariantError",
    "append_assistant",
    "append_tool_results",
    "assert_message_invariants",
    "assert_tools_stable",
    "backend_from_tracks",
    "tools_fingerprint",
]
