"""全链路可观测（方案 §7.10）。

- `Span` / `make_span`：span 模型，OTel GenAI 对齐（`chat {model}` / `execute_tool {tool}` /
  `invoke_agent {role}` / `invoke_workflow {node}`，属性键用 `gen_ai.*`）。
- `TraceWriter`：JSONL 顺序落盘 + content sidecar（脱敏）+ run 汇总。
- `replay` / `build_tree` / `read_spans` / `prompt_of` / `output_of`：从 run_id 重建执行树并还原任一 prompt。
- `Cassette`：`MINIAGENT_REPLAY=1` 离线重放（单测与调试不需要 GPU / API）。
- `redact`：content sidecar 落盘前脱敏（§1.4 凭证不得入 trace）。

依赖方向：本包只依赖 `miniagent.types`（不 import llm/tools/agents/eval）。
"""
from __future__ import annotations

from miniagent.trace.context import CURRENT_SPAN, current_span, use_span
from miniagent.trace.redact import contains_secret, redact
from miniagent.trace.replay import (
    CASSETTE_ENV,
    Cassette,
    build_tree,
    find_span,
    output_of,
    prompt_of,
    read_spans,
    replay,
    request_hash,
)
from miniagent.trace.span import (
    PREVIEW_LIMIT,
    SPAN_TYPES,
    Span,
    content_ref,
    make_span,
    new_span_id,
    preview,
)
from miniagent.trace.writer import NullTraceWriter, TraceWriter

__all__ = [
    "CASSETTE_ENV",
    "CURRENT_SPAN",
    "PREVIEW_LIMIT",
    "SPAN_TYPES",
    "Cassette",
    "NullTraceWriter",
    "Span",
    "TraceWriter",
    "build_tree",
    "contains_secret",
    "content_ref",
    "current_span",
    "find_span",
    "make_span",
    "new_span_id",
    "output_of",
    "preview",
    "prompt_of",
    "read_spans",
    "redact",
    "replay",
    "request_hash",
    "use_span",
]
