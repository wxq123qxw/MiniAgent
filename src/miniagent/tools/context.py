"""工具执行上下文（方案 §7.4 的 ``ctx``）。

:class:`ToolContext` 是 ``miniagent.interfaces.ToolContextProtocol`` 的具体实现，
额外携带工具执行所需的**只读输入**：

- ``budget``：item 级预算（记账由 ``ToolRegistry`` 做）；
- ``item_idx``：当前 item 编号；
- ``role``：当前角色名 —— 决定权限过滤（越权调用 → ``PERMISSION_DENIED``）；
- ``notes``：草稿本（``notes_write`` / ``notes_read`` 的唯一载体，**不写进上下文**）；
- ``trace_span_id``：当前 span id —— observation 超长截断时回填提示；
- ``qa_words`` / ``qa_sents``：本题的字词问句 / 诗句问句 —— ``submit_answer`` 用它做
  「键集合与问句完全一致」校验（§7.5 / §20.4）；
- ``que``：本题原句 —— ``selfcheck(kind="allusion")`` 用它判断「是否只解释了句中
  实际出现的典故」；
- ``sandbox``：文件写入沙箱根目录 —— ``write_submission`` 的越界检查基准。

**指纹计数**放在这里（而不是 registry 内部），是因为 ``ToolContextProtocol`` 要求
``fingerprint_hits(name, canonical_args)`` 返回「本次运行内已出现的次数」——
AgentLoop 靠它在连续 3 次相同指纹时以 ``loop_detected`` 终止（§7.6 step 6）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from miniagent.types import Budget

from .schema import fingerprint_key

__all__ = ["ToolContext"]


class ToolContext:
    """工具执行上下文（默认实现）。"""

    def __init__(
        self,
        *,
        budget: Budget | None = None,
        item_idx: int | None = None,
        role: str = "solver",
        notes: dict[str, str] | None = None,
        trace_span_id: str | None = None,
        qa_words: list[str] | None = None,
        qa_sents: list[str] | None = None,
        que: str = "",
        sandbox: Path | str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.budget = budget if budget is not None else Budget()
        self.item_idx = item_idx
        self.role = role
        self.notes: dict[str, str] = notes if notes is not None else {}
        self.trace_span_id = trace_span_id
        self.qa_words: list[str] = list(qa_words or [])
        self.qa_sents: list[str] = list(qa_sents or [])
        self.que = que
        self.sandbox = Path(sandbox).resolve() if sandbox is not None else None
        self.run_id = run_id
        # 指纹计数：total = 本次运行内该指纹出现次数；consecutive = 连续出现次数
        self._fingerprint_total: dict[str, int] = {}
        self._fingerprint_consecutive: dict[str, int] = {}
        self._last_fingerprint_key: str | None = None

    # ---------------------------------------------------------------- 指纹计数
    def fingerprint_hits(self, name: str, canonical_args: str) -> int:
        """同一 ``(name, canonical_args)`` 在本次运行内已出现的次数。"""
        return self._fingerprint_total.get(fingerprint_key(name, canonical_args), 0)

    def consecutive_fingerprint_hits(self, name: str, canonical_args: str) -> int:
        """同一 ``(name, canonical_args)`` **连续**出现的次数（跨别的调用会清零）。"""
        return self._fingerprint_consecutive.get(fingerprint_key(name, canonical_args), 0)

    def bump_fingerprint(self, name: str, canonical_args: str) -> tuple[int, int]:
        """指纹计数 +1，返回 ``(总次数, 连续次数)``。

        由 ``ToolRegistry`` 在每次调用前调用一次；registry 是唯一写入方，
        AgentLoop 只通过 :meth:`fingerprint_hits` 读。
        """
        key = fingerprint_key(name, canonical_args)
        total = self._fingerprint_total.get(key, 0) + 1
        self._fingerprint_total[key] = total
        if self._last_fingerprint_key == key:
            consecutive = self._fingerprint_consecutive.get(key, 0) + 1
        else:
            consecutive = 1
            self._fingerprint_consecutive = {key: 1}
        self._fingerprint_consecutive[key] = consecutive
        self._last_fingerprint_key = key
        return total, consecutive

    # ---------------------------------------------------------------- 杂项
    def snapshot(self) -> dict[str, Any]:
        """给 trace / 日志用的上下文快照（不含任何凭证）。"""
        return {
            "item_idx": self.item_idx,
            "role": self.role,
            "run_id": self.run_id,
            "trace_span_id": self.trace_span_id,
            "n_notes": len(self.notes),
            "n_qa_words": len(self.qa_words),
            "n_qa_sents": len(self.qa_sents),
            "sandbox": str(self.sandbox) if self.sandbox else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"ToolContext(role={self.role!r}, item_idx={self.item_idx!r}, "
            f"notes={len(self.notes)}, span={self.trace_span_id!r})"
        )
