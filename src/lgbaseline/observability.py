"""观测对齐层：把 LangChain / LangGraph 的回调事件转成**与 MiniAgent 同构**的 span
（方案 §7.10 + §8.5）。

**为什么要有这一层**：对照实验要成立，「可观测性」这一维必须是**同一把尺子**量出来的。
MiniAgent 自己写的 trace（:mod:`miniagent.trace`）与 LangGraph 的回调事件是两套完全不同的
数据结构；如果直接读 LangGraph 的 trace，「延迟/调用次数/token」这些列就不可比。所以这里
把 LangChain 的回调事件**翻译**成 MiniAgent 的 span schema（同名、同 `gen_ai.*` 属性键、
同 content sidecar 机制），写进**同一个** :class:`miniagent.trace.TraceWriter`。

**映射表**（§7.10 的 OTel 对齐约定）：

======================  ==============================================
LangChain 事件          MiniAgent span
======================  ==============================================
``on_chain_start``      根链 → ``invoke_agent {role}``（type=agent）
（``langgraph_node``）  图节点 → ``invoke_workflow {node}``（type=node）
``on_chat_model_start`` ``chat {model}``（type=llm）
``on_tool_start``       ``execute_tool {tool}``（type=tool）
======================  ==============================================

**父子关系**：用 LangChain 的 ``run_id`` / ``parent_run_id`` 还原调用树
（agent → 图节点 → llm / tool）。这比 MiniAgent 的「agent → llm / tool」多一层，
因为 LangGraph 的图节点是真实的调度单元；span 的**字段与命名**仍然完全同构。

**token / cost 口径**（与 MiniAgent 一致）：
- ``gen_ai.usage.input_tokens`` = ``usage_metadata.input_tokens``；
- ``gen_ai.usage.output_tokens`` = ``usage_metadata.output_tokens``；
- ``gen_ai.usage.cache_read.input_tokens`` = ``usage_metadata.input_token_details.cache_read``，
  **单列，不与 input_tokens 相加**（缓存命中已含在 input_tokens 里）。

**内容外置与脱敏**：全文走 :meth:`miniagent.trace.TraceWriter.write_content`
（内部已 ``redact``），span 里只留引用 + ≤300 字预览；预览也额外过一遍
:func:`miniagent.trace.redact.redact`，避免摘要里漏出凭证。

**依赖方向**：只依赖 ``miniagent.trace`` / ``langchain-core``；**不得** import
``miniagent.eval``（金标隔离）。
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from miniagent.trace import TraceWriter
from miniagent.trace.redact import redact
from miniagent.trace.span import Span

__all__ = ["LGTraceCallbackHandler"]


def _dump(value: Any) -> str:
    """把任意对象序列化成可外置的文本（不抛异常）。"""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001 - 观测层不能因为序列化失败而搞垮运行
        return str(value)


def _message_texts(messages: Any) -> list[str]:
    """把 ``on_chat_model_start`` 的 messages 参数拉平成文本列表。"""
    out: list[str] = []
    stack = messages if isinstance(messages, (list, tuple)) else [messages]
    for group in stack:
        items = group if isinstance(group, (list, tuple)) else [group]
        for message in items:
            content = getattr(message, "content", None)
            if content is None and isinstance(message, dict):
                content = message.get("content")
            out.append(content if isinstance(content, str) else _dump(content))
    return out


def _usage_of(response: Any) -> tuple[int, int, int]:
    """从 ``on_llm_end`` 的响应里取 ``(input, output, cached)``；取不到就返回 0。"""
    generations = getattr(response, "generations", None) or []
    try:
        message = generations[0][0].message  # chat 模型的 generations 是 list[list[...]]
    except (IndexError, TypeError, AttributeError):
        message = None
    usage = getattr(message, "usage_metadata", None) if message is not None else None
    if not isinstance(usage, dict):
        usage = getattr(response, "usage_metadata", None) if not isinstance(
            getattr(response, "usage_metadata", None), dict
        ) else usage
    if not isinstance(usage, dict):
        return 0, 0, 0
    details = usage.get("input_token_details") or {}
    cached = 0
    if isinstance(details, dict):
        cached = int(details.get("cache_read") or 0)
    return (
        int(usage.get("input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
        cached,
    )


class LGTraceCallbackHandler(BaseCallbackHandler):
    """把 LangChain / LangGraph 回调写成 MiniAgent 风格的 span。

    参数
    ----
    trace:
        目标 :class:`miniagent.trace.TraceWriter`（与 MiniAgent **同一个** writer）。
    role:
        角色名 → 写进 ``miniagent.role`` 与 agent span 名字 ``invoke_agent {role}``。
    provider:
        ``vllm`` / ``deepseek`` → ``gen_ai.provider.name``。
    model_name:
        模型 id → span 名 ``chat {model}`` 与 ``gen_ai.request.model``。

    计数器（``llm_calls`` / ``tool_calls`` / token 三元组）供 :mod:`lgbaseline.lg1`
    组装 ``LGRunResult``，口径与 MiniAgent 一致（cached 单列）。
    """

    def __init__(
        self,
        *,
        trace: TraceWriter,
        role: str,
        provider: str = "vllm",
        model_name: str = "unknown",
    ) -> None:
        self.trace = trace
        self.role = role
        self.provider = provider
        self.model_name = model_name

        self.llm_calls = 0
        self.tool_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0

        self._spans: dict[str, Span] = {}
        self._step = 0

    # ------------------------------------------------------------------ 内部
    def _parent_of(self, parent_run_id: str | None) -> str | None:
        if parent_run_id is None:
            return None
        span = self._spans.get(parent_run_id)
        return span.span_id if span is not None else None

    def _end(self, run_id: str, *, status: str = "ok") -> None:
        span = self._spans.pop(run_id, None)
        if span is not None:
            self.trace.end_span(span, status=status)

    # ------------------------------------------------------------------ chain
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: str,
        parent_run_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        meta = metadata or {}
        node = meta.get("langgraph_node")
        parent = self._parent_of(parent_run_id)
        if node:
            span = self.trace.start_span(
                type="node", name=f"invoke_workflow {node}", parent_span_id=parent
            )
            span.set_attributes(
                **{
                    "gen_ai.operation.name": "invoke_workflow",
                    "miniagent.node": str(node),
                    "miniagent.role": self.role,
                }
            )
            self._spans[run_id] = span
        elif parent_run_id is None:
            # 根链 = create_agent 这一次运行 → agent span（与 MiniAgent 的 agent span 同名同义）
            span = self.trace.start_span(
                type="agent", name=f"invoke_agent {self.role}", parent_span_id=None
            )
            span.set_attributes(
                **{
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": self.role,
                    "miniagent.role": self.role,
                    "gen_ai.request.model": self.model_name,
                    "gen_ai.provider.name": self.provider,
                }
            )
            self._spans[run_id] = span
        # 其它中间链（middleware 之类）不落 span，但也不打断父子映射

    def on_chain_end(self, outputs: Any, *, run_id: str, **kwargs: Any) -> None:
        self._end(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: str, **kwargs: Any) -> None:
        span = self._spans.pop(run_id, None)
        if span is not None:
            span.set_error(type(error).__name__, str(error))
            self.trace.end_span(span, status="error")

    # ------------------------------------------------------------------ llm
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: Any,
        *,
        run_id: str,
        parent_run_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.llm_calls += 1
        self._step += 1
        span = self.trace.start_span(
            type="llm",
            name=f"chat {self.model_name}",
            parent_span_id=self._parent_of(parent_run_id),
        )
        span.set_attributes(
            **{
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": self.provider,
                "gen_ai.request.model": self.model_name,
                "miniagent.role": self.role,
                "miniagent.step": self._step,
            }
        )
        texts = _message_texts(messages)
        body = "\n\n".join(texts)
        span.set_refs(input_ref=self.trace.write_content(body))
        span.set_input_preview(redact(body))
        self._spans[run_id] = span

    def on_llm_end(self, response: Any, *, run_id: str, **kwargs: Any) -> None:
        span = self._spans.get(run_id)
        prompt, completion, cached = _usage_of(response)
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cached_tokens += cached
        if span is None:
            return
        span.set_tokens(prompt=prompt, completion=completion, cached=cached)
        span.set_attributes(**{"gen_ai.response.model": self.model_name})
        text = ""
        try:
            text = str(response.generations[0][0].message.content or "")
        except (IndexError, TypeError, AttributeError):
            text = ""
        if text:
            span.set_refs(output_ref=self.trace.write_content(text))
            span.set_output_preview(redact(text))
        self._end(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: str, **kwargs: Any) -> None:
        span = self._spans.pop(run_id, None)
        if span is not None:
            span.set_error(type(error).__name__, str(error))
            self.trace.end_span(span, status="error")

    # ------------------------------------------------------------------ tool
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: str,
        parent_run_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.tool_calls += 1
        name = (serialized or {}).get("name") or "unknown"
        span = self.trace.start_span(
            type="tool",
            name=f"execute_tool {name}",
            parent_span_id=self._parent_of(parent_run_id),
        )
        span.set_attributes(
            **{
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": str(name),
                "miniagent.role": self.role,
            }
        )
        if input_str:
            span.set_refs(input_ref=self.trace.write_content(str(input_str)))
            span.set_input_preview(redact(str(input_str)))
        self._spans[run_id] = span

    def on_tool_end(self, output: Any, *, run_id: str, **kwargs: Any) -> None:
        span = self._spans.get(run_id)
        if span is None:
            return
        call_id = getattr(output, "tool_call_id", None)
        if call_id:
            span.set_attributes(**{"gen_ai.tool.call.id": str(call_id)})
        text = getattr(output, "content", None)
        if text is None:
            text = _dump(output)
        text = str(text)
        span.set_refs(output_ref=self.trace.write_content(text))
        span.set_output_preview(redact(text))
        self._end(run_id)

    def on_tool_error(self, error: BaseException, *, run_id: str, **kwargs: Any) -> None:
        span = self._spans.pop(run_id, None)
        if span is not None:
            span.set_error(type(error).__name__, str(error))
            self.trace.end_span(span, status="error")
