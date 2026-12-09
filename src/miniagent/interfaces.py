"""S1 三个并行分片的**接口契约**（Protocol）。

`llm/`（LLMClient + 消息不变量）、`tools/`（ToolRegistry）、`agents/`（AgentLoop）
三个分片并行实现，互不等待，因此必须先约定接口。本模块只声明**形状**，不含实现，
三方都对着它写，最后由根会话集成。

三方约定（不可单方面改动）：
1. `LLMClient.complete(...)` 的签名与返回类型以本模块为准（方案 §7.3）。
2. `ToolRegistry.run(...)` **永不抛异常**，失败一律转成 `ToolResult`（方案 §7.4）。
3. `TraceWriter` 的 span 接口是「开始/结束」两段式，name 用 OTel GenAI 约定
   （`chat {model}` / `execute_tool {tool}` / `invoke_agent {role}` / `invoke_workflow {node}`）。
4. 「最大步数」= **LLM 调用次数**（方案 §8.4），由 `Budget.llm_calls` 记账。
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from miniagent.types import Budget, LLMResponse, ToolResult


@runtime_checkable
class LLMClientProtocol(Protocol):
    """方案 §7.3 的 `LLMClient`。

    实现方必须保证：
    - 启动时用 `GET {base_url}/models` 断言目标模型存在，不在则立即失败；
    - 重试 3 次、指数退避 + 抖动；429/5xx/超时/连接错误可重试，**400/401/403 不重试**；
    - 带 `tools` 的请求必须**原样回传历史 assistant 消息里的 `reasoning_content`**
      （DeepSeek thinking+tools 否则 400）；
    - `tools` 数组在同一次 item 运行内**字节稳定**（保前缀缓存）；
    - 记账从 `response.usage` 读，含 `prompt_cache_hit_tokens`（DeepSeek）。
    """

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        response_format: dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        seed: int | None = None,
        thinking: bool = False,
        reasoning_effort: str = "high",
        tag: str = "",
    ) -> LLMResponse: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class ToolContextProtocol(Protocol):
    """工具执行上下文（方案 §7.4 的 `ctx`）。"""

    budget: Budget
    item_idx: int | None
    role: str
    notes: dict[str, str]
    trace_span_id: str | None

    def fingerprint_hits(self, name: str, canonical_args: str) -> int:
        """同一 (name, canonical_args) 在本次运行内已出现的次数（用于去重与循环检测）。"""
        ...


@runtime_checkable
class ToolRegistryProtocol(Protocol):
    """方案 §7.4 的 `ToolRegistry`。

    实现方必须保证：
    - `run()` **永不抛异常**（除 `asyncio.CancelledError`），一切失败转成 `ToolResult`；
    - 错误分类用 `types.ErrorKind`，回灌文本用 §7.4 的**固定模板**（P3 要提取）；
    - `openai_specs(role=...)` 按角色权限过滤；越权调用返回 `PERMISSION_DENIED`；
    - 单条 observation >2000 字符截断并附 `[已截断, 全文见 trace span {span_id}]`；
    - 并发执行后**按 `tool_call_id` 顺序**回填 observation。
    """

    def openai_specs(self, *, role: str | None = None, strict: bool = False) -> list[dict[str, Any]]: ...

    def get(self, name: str) -> Any | None: ...

    async def run(
        self, name: str, raw_args: dict[str, Any] | str, *, ctx: ToolContextProtocol
    ) -> ToolResult: ...

    def roles(self) -> Sequence[str]: ...


@runtime_checkable
class SpanProtocol(Protocol):
    """一个正在进行的 span（方案 §7.10）。"""

    span_id: str

    def set_attributes(self, **attrs: Any) -> None: ...

    def set_tokens(self, prompt: int, completion: int, cached: int = 0) -> None: ...

    def set_cost(self, cost_usd: float) -> None: ...

    def set_error(self, error_type: str, message: str) -> None: ...

    def set_refs(self, input_ref: str | None = None, output_ref: str | None = None) -> None: ...


@runtime_checkable
class TraceWriterProtocol(Protocol):
    """方案 §7.10 的 `TraceWriter`。

    span 名必须用 OTel GenAI 约定：
    - LLM：`chat {model}`
    - 工具：`execute_tool {tool}`
    - agent：`invoke_agent {role}`
    - 节点：`invoke_workflow {node}`
    属性键用 `gen_ai.*`（`gen_ai.operation.name` / `gen_ai.provider.name` /
    `gen_ai.request.model` / `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens` /
    `gen_ai.usage.cache_read.input_tokens` / `gen_ai.tool.name` / `gen_ai.tool.call.id` …）。
    """

    def start_span(
        self,
        *,
        type: str,
        name: str,
        parent_span_id: str | None = None,
        tags: Sequence[str] = (),
    ) -> SpanProtocol: ...

    def end_span(self, span: SpanProtocol, *, status: str = "ok") -> None: ...

    def write_content(self, text: str) -> str:
        """把 prompt/response 全文写进 content sidecar，返回引用路径（`content/<sha1>.txt`）。"""
        ...
