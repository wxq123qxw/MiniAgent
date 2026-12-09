"""TraceWriter：JSONL span 落盘 + content sidecar + run 汇总（方案 §7.10）。

**写入语义**：span 按结束顺序**顺序**写入 `runs/<id>/spans.jsonl`，**每行 flush**
（方案 §7.10；崩溃时最多丢最后一条未写完的行）。实现上用同步写 + 每行 flush，
而不是「单协程 asyncio.Queue」——顺序性与崩溃安全等价，且不依赖事件循环，
测试里也能直接用。

**内容外置**：prompt/response 全文写 `runs/<id>/content/<sha1>.txt`（同一内容自动去重），
span 只存 `input_ref`/`output_ref` + ≤300 字预览。**落盘前必须过 `redact()`**
（方案 §1.4：凭证不得写入任何 trace）。

**读端容忍**：末行截断时跳过非法行并记数（方案 §7.10）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from miniagent.trace.redact import redact
from miniagent.trace.span import Span, content_ref, make_span


class TraceWriter:
    """一个 run 的 trace 写入器。实现 `interfaces.TraceWriterProtocol`。"""

    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        run_id: str,
        *,
        tags: Sequence[str] = (),
        enabled: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.tags = tuple(tags)
        self.enabled = enabled
        self.content_dir = self.run_dir / "content"
        self.spans_path = self.run_dir / "spans.jsonl"
        self.summary_path = self.run_dir / "summary.json"
        self.n_spans = 0
        self.n_content_files = 0
        self._fh = None
        if self.enabled:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.content_dir.mkdir(parents=True, exist_ok=True)
            self._fh = self.spans_path.open("a", encoding="utf-8", newline="\n")

    # ---------------------------------------------------------------- span
    def start_span(
        self,
        *,
        type: str,
        name: str,
        parent_span_id: str | None = None,
        tags: Sequence[str] = (),
    ) -> Span:
        return make_span(
            run_id=self.run_id,
            type=type,
            name=name,
            parent_span_id=parent_span_id,
            tags=tuple(self.tags) + tuple(tags),
        )

    def end_span(self, span: Span, *, status: str = "ok") -> None:
        span.finish(status=status)
        self.n_spans += 1
        if not self.enabled or self._fh is None:
            return
        self._fh.write(json.dumps(span.to_dict(), ensure_ascii=False) + "\n")
        self._fh.flush()  # 每行 flush：崩溃时最多丢最后一条

    # ---------------------------------------------------------------- content sidecar
    def write_content(self, text: str) -> str:
        """把全文写进 content sidecar，返回相对引用 `content/<sha1>.txt`。

        落盘前脱敏；同一内容（同 sha1）只写一次。
        """
        safe = redact(text or "")
        ref = content_ref(safe)
        if not self.enabled:
            return ref
        path = self.run_dir / ref
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(safe, encoding="utf-8")
            self.n_content_files += 1
        return ref

    def read_content(self, ref: str) -> str:
        path = self.run_dir / ref
        return path.read_text(encoding="utf-8") if path.exists() else ""

    # ---------------------------------------------------------------- 汇总
    def write_summary(self, summary: dict[str, Any]) -> None:
        if not self.enabled:
            return
        payload = dict(summary)
        payload.setdefault("run_id", self.run_id)
        payload["n_spans"] = self.n_spans
        payload["n_content_files"] = self.n_content_files
        self.summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    # ---------------------------------------------------------------- 便捷封装
    def llm_span(self, *, model: str, parent_span_id: str | None, role: str | None = None) -> Span:
        span = self.start_span(type="llm", name=f"chat {model}", parent_span_id=parent_span_id)
        span.set_attributes(
            **{
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model,
                "miniagent.role": role,
            }
        )
        return span

    def tool_span(self, *, tool: str, parent_span_id: str | None, call_id: str | None = None) -> Span:
        span = self.start_span(type="tool", name=f"execute_tool {tool}", parent_span_id=parent_span_id)
        span.set_attributes(
            **{
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": tool,
                "gen_ai.tool.call.id": call_id,
            }
        )
        return span

    def agent_span(self, *, role: str, parent_span_id: str | None = None) -> Span:
        span = self.start_span(type="agent", name=f"invoke_agent {role}", parent_span_id=parent_span_id)
        span.set_attributes(**{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": role})
        return span

    def node_span(self, *, node: str, parent_span_id: str | None = None) -> Span:
        span = self.start_span(type="node", name=f"invoke_workflow {node}", parent_span_id=parent_span_id)
        span.set_attributes(**{"gen_ai.operation.name": "invoke_workflow", "miniagent.node": node})
        return span


class NullTraceWriter(TraceWriter):
    """禁用 trace 时的空实现（冒烟/单测用）。"""

    def __init__(self, run_id: str = "null") -> None:  # noqa: D107
        super().__init__(run_dir=os.devnull, run_id=run_id, enabled=False)
