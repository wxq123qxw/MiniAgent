"""Span 模型（方案 §7.10）。

**OTel GenAI 对齐**（方案 §2.6 / §7.10）：
- LLM span：type=`gen_ai.client.inference`，name=`chat {model}`，kind=CLIENT
- 工具 span：type=`gen_ai.execute_tool`，name=`execute_tool {tool}`，kind=INTERNAL
- agent span：name=`invoke_agent {role}`
- 节点 span：name=`invoke_workflow {node}`
属性键统一用 `gen_ai.*`，这样面板与任何 OTel 后端读同一份文件。

**内容外置**：prompt/response 全文写 `runs/<id>/content/<sha1>.txt`，
span 只存 `input_ref`/`output_ref` 引用 + ≤300 字预览（避免 JSONL 爆炸与敏感内容落盘）。
"""
from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

PREVIEW_LIMIT = 300

SPAN_TYPES = ("run", "node", "agent", "llm", "tool", "validator", "memory")


def new_span_id() -> str:
    return "s_" + uuid.uuid4().hex[:16]


def preview(text: str | None, limit: int = PREVIEW_LIMIT) -> str:
    if text is None:
        return ""
    s = str(text)
    return s if len(s) <= limit else s[:limit] + "…"


def content_ref(text: str) -> str:
    """content sidecar 的相对引用：`content/<sha1>.txt`（同一内容自动去重）。"""
    return "content/" + hashlib.sha1(text.encode("utf-8")).hexdigest() + ".txt"


@dataclass
class Span:
    """一个 span。实现 `interfaces.SpanProtocol`。"""

    run_id: str
    span_id: str
    parent_span_id: str | None
    type: str
    name: str
    tags: tuple[str, ...] = ()
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    latency_ms: int | None = None
    status: str = "running"
    error: dict[str, str] | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=lambda: {"prompt": 0, "completion": 0, "cached": 0, "total": 0})
    cost_usd: float = 0.0
    input_ref: str | None = None
    output_ref: str | None = None
    input_preview: str = ""
    output_preview: str = ""

    # ---------------------------------------------------------------- 写属性
    def set_attributes(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def set_tokens(self, prompt: int, completion: int, cached: int = 0) -> None:
        self.tokens = {
            "prompt": int(prompt),
            "completion": int(completion),
            "cached": int(cached),
            "total": int(prompt) + int(completion),
        }
        # OTel 约定（方案 §2.6）
        self.attributes["gen_ai.usage.input_tokens"] = int(prompt)
        self.attributes["gen_ai.usage.output_tokens"] = int(completion)
        self.attributes["gen_ai.usage.cache_read.input_tokens"] = int(cached)

    def set_cost(self, cost_usd: float) -> None:
        self.cost_usd = float(cost_usd)

    def set_error(self, error_type: str, message: str) -> None:
        self.error = {"type": str(error_type), "message": str(message)[:500]}
        self.attributes["error.type"] = str(error_type)

    def set_refs(self, input_ref: str | None = None, output_ref: str | None = None) -> None:
        if input_ref is not None:
            self.input_ref = input_ref
        if output_ref is not None:
            self.output_ref = output_ref

    def set_input_preview(self, text: str | None) -> None:
        self.input_preview = preview(text)

    def set_output_preview(self, text: str | None) -> None:
        self.output_preview = preview(text)

    # ---------------------------------------------------------------- 结束与序列化
    def finish(self, *, status: str = "ok") -> None:
        self.ended_at = time.time()
        self.latency_ms = int((self.ended_at - self.started_at) * 1000)
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "type": self.type,
            "name": self.name,
            "tags": list(self.tags),
            "started_at": round(self.started_at, 3),
            "ended_at": round(self.ended_at, 3) if self.ended_at else None,
            "latency_ms": self.latency_ms,
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
            "tokens": self.tokens,
            "cost_usd": round(self.cost_usd, 8),
            "input_ref": self.input_ref,
            "output_ref": self.output_ref,
            "input_preview": self.input_preview,
            "output_preview": self.output_preview,
        }


def make_span(
    *,
    run_id: str,
    type: str,
    name: str,
    parent_span_id: str | None = None,
    tags: Sequence[str] = (),
) -> Span:
    if type not in SPAN_TYPES:
        raise ValueError(f"未知 span type={type!r}，允许：{SPAN_TYPES}")
    return Span(
        run_id=run_id,
        span_id=new_span_id(),
        parent_span_id=parent_span_id,
        type=type,
        name=name,
        tags=tuple(tags),
    )
