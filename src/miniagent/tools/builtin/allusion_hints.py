"""``allusion_hints``：典故线索（方案 §7.5，**边界情形**）。

两种模式：

- **prompt 模式（默认，主轨）**：把 ``vendor/p1/configs/allusion_lexicon.json`` 的线索块
  **内嵌进 prompt**（等价 P1 的 ``--with-lexicon``），工具本身**不做任何查询** ——
  这是 P1 口径，不是查询时检索，因此主轨合规（§1.2）。
- **tool 模式（消融臂 ``VARIANT_ALLUSION_HINTS_TOOL``）**：按 ``term`` 查静态触发词表。
  报告里必须写明「静态触发词表查询，非语料检索，但属边界情形」。

**词表不是金标**（P1 原话：它只是启发式线索）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from miniagent.tools.registry import PROJECT_ROOT

__all__ = [
    "PROJECT_ROOT",
    "LEXICON_PATH",
    "load_allusion_lexicon",
    "allusion_hints",
    "CATEGORIES",
]

#: P1 的典故触发词表（vendor 只读）。
LEXICON_PATH = PROJECT_ROOT / "vendor" / "p1" / "configs" / "allusion_lexicon.json"

#: 词表的四个类别（顺序固定，保证输出稳定）。
CATEGORIES = ("人物", "典事", "地名", "作品")

_CACHE: dict[str, Any] | None = None


def load_allusion_lexicon() -> dict[str, list[str]]:
    """加载静态触发词表（``{类别: [触发词, ...]}``）。"""
    global _CACHE
    if _CACHE is None:
        raw = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
        _CACHE = {
            category: [str(x) for x in raw.get(category, [])]
            for category in CATEGORIES
            if isinstance(raw.get(category), list)
        }
    return _CACHE


def allusion_hints(mode: str = "prompt", term: str = "") -> dict[str, Any]:
    """返回典故线索。

    - ``mode="prompt"``（默认）→ **no-op**：线索块已经内嵌进 prompt，工具不查表。
    - ``mode="tool"``（消融臂）→ 在静态触发词表里查 ``term``，返回命中的词与类别。
    """
    kind = str(mode or "prompt").strip().lower()
    if kind != "tool":
        return {
            "mode": "prompt",
            "hints": [],
            "note": "prompt 模式：典故线索块已内嵌进 prompt，本工具不做任何查询。",
        }

    text = str(term or "")
    hints: list[dict[str, Any]] = []
    lexicon = load_allusion_lexicon()
    for category in CATEGORIES:
        for entry in lexicon.get(category, []):
            if entry and entry in text:
                hints.append({"term": entry, "category": category})
    return {"mode": "tool", "term": text, "hints": hints}
