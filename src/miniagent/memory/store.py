"""短期记忆与工作记忆（草稿本）（方案 §7.9）。

分层对应（方案 §7.9 的表）：

- **短期**：每个角色一份**独立**的消息列表（``messages``）。角色之间**绝不共享**
  历史——这与 harness 契约 ``langgraph_guardrails.role_message_isolation``
  （LG2 侧按角色分桶）是同一口径，MiniAgent 侧由本模块保证。
- **工作记忆**：``notes_write`` / ``notes_read`` 草稿本，结构化 dict 存 **state**，
  **不进入上下文**（不进 messages），因此不消耗上下文预算、也不污染对话历史。
- **长期**：主轨是 ``configs/experience_rules.json`` 经验规则表，**整段注入 system
  prompt**（由 prompt 层负责），本模块不实现检索（主轨禁止 RAG）。

本模块只依赖标准库；:class:`~miniagent.agents.roles.TaskSpec` 仅在类型检查时导入，
避免 ``memory/ → agents/`` 的反向依赖（方案 §7.1）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
    from miniagent.agents.roles import TaskSpec

__all__ = ["Memory", "RoleState", "DEFAULT_ROLE", "NOTES_SECTIONS"]

#: 未显式给出角色时的兜底角色名。
DEFAULT_ROLE = "default"

#: 草稿本分区（与 ``miniagent.tools.builtin.notes`` 的 ``NOTES_SECTIONS`` 一致）。
NOTES_SECTIONS = ("plan", "draft", "issues")


@dataclass
class RoleState:
    """单个角色的短期记忆 + 工作记忆。"""

    messages: list[dict[str, Any]] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)


class Memory:
    """按角色隔离的短期记忆 + 工作记忆草稿本。

    满足 ``agents.loop.MemoryProtocol``（``build_messages(task) -> list[dict]``），
    因此可以直接注入 :class:`~miniagent.agents.loop.AgentLoop`，**不需要改 loop.py**。

    角色从 ``task.extra["role"]``（或 ``task.extra["role_name"]``）解析；解析不到时
    用 ``roles`` 里唯一的那一个，或 ``DEFAULT_ROLE``。
    """

    def __init__(
        self,
        *,
        roles: Sequence[str] | None = None,
        state: Mapping[str, Any] | None = None,
        max_messages: int | None = None,
    ) -> None:
        """构造记忆。

        Args:
            roles: 已知角色名列表；``None`` 表示角色集合由实际使用决定（自动建桶）。
            state: 可选的初始 state（由 :meth:`to_state` 产生），用于跨进程恢复。
            max_messages: 每个角色保留的最大消息条数；``None`` 表示不限制
                （滑窗与摘要压缩由 ContextManager 负责）。
        """
        self._roles: list[str] = [str(r) for r in (roles or ())]
        self._max_messages = max_messages
        self._buckets: dict[str, RoleState] = {}
        for role in self._roles:
            self._buckets[role] = RoleState()
        if state:
            self.load_state(state)

    # ------------------------------------------------------------------ 角色
    def role_of(self, task: "TaskSpec | Any") -> str:
        """从任务里解析角色名。"""
        extra = getattr(task, "extra", None)
        if isinstance(extra, Mapping):
            for key in ("role", "role_name"):
                value = extra.get(key)
                if isinstance(value, str) and value:
                    return value
        if len(self._roles) == 1:
            return self._roles[0]
        return DEFAULT_ROLE

    def roles(self) -> list[str]:
        """已建桶的角色名列表。"""
        return list(self._buckets)

    def _bucket(self, role: str) -> RoleState:
        bucket = self._buckets.get(role)
        if bucket is None:
            bucket = RoleState()
            self._buckets[role] = bucket
        return bucket

    # ------------------------------------------------------------------ 短期记忆
    def append(self, role: str, message: Mapping[str, Any]) -> None:
        """往某个角色的消息列表追加一条消息（浅拷贝，不持有调用方引用）。"""
        bucket = self._bucket(str(role))
        bucket.messages.append(dict(message))
        if self._max_messages is not None and len(bucket.messages) > self._max_messages:
            del bucket.messages[: len(bucket.messages) - self._max_messages]

    def append_many(self, role: str, messages: Sequence[Mapping[str, Any]]) -> None:
        """批量追加（assistant 消息 + 其 tool 消息应一起传入）。"""
        for message in messages:
            self.append(role, message)

    def messages(self, role: str) -> list[dict[str, Any]]:
        """某角色的消息列表副本。"""
        return [dict(m) for m in self._bucket(str(role)).messages]

    def build_messages(self, task: "TaskSpec | Any") -> list[dict[str, Any]]:
        """``MemoryProtocol`` 入口：返回该角色自己的历史消息（**不含草稿本**）。"""
        return self.messages(self.role_of(task))

    def record(
        self, role: str, messages: Sequence[Mapping[str, Any]]
    ) -> int:
        """把一次运行的消息写回短期记忆，返回写入条数。

        只保留 ``assistant`` / ``tool`` 消息：``system`` 与开头的 user 任务消息
        每次运行都会重建，写回会造成历史污染（也会让 system 出现多条）。

        **调用方应只传「本轮新增」的消息**（``AgentLoop.last_new_messages``）：
        若传入含 memory 注入历史的整段 messages，历史会被再写一遍，角色桶在
        回灌重试时重复膨胀。签名与语义保持兼容，本方法只做「过滤 + 追加」。
        """
        written = 0
        for message in messages:
            if message.get("role") in ("assistant", "tool"):
                self.append(role, message)
                written += 1
        return written

    def clear_role(self, role: str) -> None:
        """清空某个角色的短期记忆（草稿本保留）。"""
        self._bucket(str(role)).messages.clear()

    def reset(self) -> None:
        """清空全部短期记忆与草稿本。"""
        for bucket in self._buckets.values():
            bucket.messages.clear()
            bucket.notes.clear()

    # ------------------------------------------------------------------ 工作记忆
    def write_note(self, role: str, section: str, content: str) -> dict[str, Any]:
        """写草稿本分区（结构化 state，**不进上下文**）。"""
        key = str(section or "").strip()
        if key not in NOTES_SECTIONS:
            return {
                "ok": False,
                "section": key,
                "chars": 0,
                "error": f"section 必须是 {list(NOTES_SECTIONS)} 之一",
            }
        text = "" if content is None else str(content)
        self._bucket(str(role)).notes[key] = text
        return {"ok": True, "section": key, "chars": len(text)}

    def read_note(self, role: str, section: str) -> str:
        """读草稿本分区（不存在返回空串）。"""
        return self._bucket(str(role)).notes.get(str(section or "").strip(), "")

    def notes(self, role: str) -> dict[str, str]:
        """某角色草稿本副本。"""
        return dict(self._bucket(str(role)).notes)

    # ------------------------------------------------------------------ state
    def to_state(self) -> dict[str, Any]:
        """可序列化的 state 快照（供 supervisor 落盘 / 跨进程恢复）。"""
        return {
            "messages": {
                role: [dict(m) for m in bucket.messages]
                for role, bucket in self._buckets.items()
            },
            "notes": {
                role: dict(bucket.notes) for role, bucket in self._buckets.items()
            },
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """从 :meth:`to_state` 的产物恢复。"""
        messages = state.get("messages") or {}
        notes = state.get("notes") or {}
        for role, items in messages.items():
            self._bucket(str(role)).messages = [dict(m) for m in items]
        for role, items in notes.items():
            self._bucket(str(role)).notes = {str(k): str(v) for k, v in items.items()}

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        *,
        roles: Sequence[str] | None = None,
        max_messages: int | None = None,
    ) -> "Memory":
        """从 state 构造（便捷入口）。"""
        return cls(roles=roles, state=state, max_messages=max_messages)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"Memory(roles={self.roles()}, "
            f"messages={{{', '.join(f'{r}: {len(b.messages)}' for r, b in self._buckets.items())}}})"
        )
