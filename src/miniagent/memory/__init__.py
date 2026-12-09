"""``memory/`` 分片：短期记忆、工作记忆（草稿本）与上下文构建（方案 §7.9）。

分层对应方案 §7.9 的表：

- **短期**：:class:`Memory` —— 每个角色一份独立消息列表，角色之间不共享历史；
- **工作记忆**：``notes_write`` / ``notes_read`` 草稿本（结构化 dict 存 state，
  **不进上下文**）；
- **长期**：主轨是 ``configs/experience_rules.json`` 经验规则表，整段注入 system
  prompt（由 prompt 层负责），**无向量库、无查询时检索**（主轨禁止 RAG）。

:class:`ContextManager` 负责把 ``system + 记忆 + 一条 user 任务消息`` 拼成最终消息
序列，并按方案 §7.9 的裁剪优先级裁剪；system 消息字节在同一次 item 运行内保持稳定。

依赖方向（方案 §7.1）：本包只依赖标准库 + ``miniagent.types``（本实现连 types 都不
需要），**不 import** ``miniagent.agents`` / ``miniagent.tools`` / ``miniagent.eval``。
"""

from __future__ import annotations

from miniagent.memory.context import (
    DEFAULT_MAX_TURNS,
    SUMMARY_TAG,
    TRUNCATION_MARK,
    ContextManager,
)
from miniagent.memory.store import DEFAULT_ROLE, NOTES_SECTIONS, Memory, RoleState
from miniagent.memory.tokens import estimate_tokens

__all__ = [
    "Memory",
    "ContextManager",
    "RoleState",
    "DEFAULT_ROLE",
    "DEFAULT_MAX_TURNS",
    "NOTES_SECTIONS",
    "SUMMARY_TAG",
    "TRUNCATION_MARK",
    "estimate_tokens",
]
