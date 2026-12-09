"""``notes_write`` / ``notes_read``：草稿本（工作记忆，方案 §7.5）。

草稿写进 **state（``ctx.notes``）而不是上下文**，因此不消耗上下文预算、也不会污染
对话历史。``notes_read`` 默认关闭（见 ``configs/toolsets/*.json`` 的
``VARIANT_NOTES_READ``），只在显式开启变体时出现在模型可见的工具数组里。

``notes_write`` 不是文件系统副作用（``side_effects="none"``），但它是**非幂等**的：
同样内容写两次语义上也算两次动作。
"""
from __future__ import annotations

from typing import Any, Literal

__all__ = ["NOTES_SECTIONS", "notes_write", "notes_read"]

#: 草稿本分区（方案 §7.5：``plan`` / ``draft`` / ``issues``）。
NOTES_SECTIONS = ("plan", "draft", "issues")


def notes_write(
    section: Literal["plan", "draft", "issues"], content: str, *, ctx: Any
) -> dict[str, Any]:
    """写入草稿本的一个分区，返回 ``{ok, section, chars}``。"""
    key = str(section or "").strip()
    if key not in NOTES_SECTIONS:
        return {
            "ok": False,
            "section": key,
            "chars": 0,
            "error": f"section 必须是 {list(NOTES_SECTIONS)} 之一",
        }
    text = "" if content is None else str(content)
    ctx.notes[key] = text
    return {"ok": True, "section": key, "chars": len(text)}


def notes_read(section: str, *, ctx: Any) -> dict[str, Any]:
    """读回草稿本的一个分区，返回 ``{section, content}``。"""
    key = str(section or "").strip()
    return {"section": key, "content": ctx.notes.get(key, "")}
