"""``emotion_check``：情感选项校验（方案 §7.5）。

校验三件事（ER03 / ER05 / ER14）：

1. ``answer_letter`` ∈ ``{A, B, C, D}``；
2. ``options`` 非空，且每个选项文本非空；
3. 所选字母必须在 ``options`` 里存在。

返回 ``{ok, issues}``。
"""
from __future__ import annotations

from typing import Any, Mapping

__all__ = ["LETTERS", "emotion_check"]

#: 情感选项字母（与 ``miniagent.eval.schema.LETTERS`` 一致）。
LETTERS = ("A", "B", "C", "D")


def emotion_check(options: Mapping[str, Any], answer_letter: str) -> dict[str, Any]:
    """校验情感题的选项与所选字母。"""
    issues: list[str] = []

    if not isinstance(options, Mapping) or not options:
        issues.append("选项为空：必须提供本题的 A/B/C/D 四个选项")
        options = {}

    for key, value in options.items():
        if not str(value or "").strip():
            issues.append(f"选项 {key} 的文本为空")

    letter = str(answer_letter or "").strip().upper()
    if letter not in LETTERS:
        issues.append(f"情感字母非法：{answer_letter!r}（必须是 A/B/C/D）")
    elif options and letter not in {str(k).strip().upper() for k in options}:
        issues.append(f"所选字母 {letter} 不在本题选项里")

    return {"ok": not issues, "issues": issues}
