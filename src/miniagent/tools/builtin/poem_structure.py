"""``poem_structure``：纯规则的诗句结构分析（方案 §7.5）。

**无外部知识**：不查词典、不查语料、不调用任何模型 —— 只做「按标点分子句 / 统计字数 /
取末字韵脚 / 相邻句等长判对仗」四条确定性规则。主轨合规（§1.2 禁止 RAG）。

返回（与 ``configs/toolsets/*.json`` 的 ``tool_catalog`` 一致）::

    {"clauses": [{"text": ..., "chars": ...}, ...],
     "sentences": [...],
     "line_lengths": [...],
     "rhyme_chars": [...],
     "has_parallel_pairs": bool}
"""
from __future__ import annotations

import re
from typing import Any

__all__ = ["CLAUSE_DELIMITERS", "SENTENCE_DELIMITERS", "poem_structure"]

#: 子句分隔符（方案 §7.5：按 ``，。；？！、`` 分子句）。
CLAUSE_DELIMITERS = "，。；？！、"

#: 句子分隔符（句末标点 + 换行）。
SENTENCE_DELIMITERS = "。！？\n"

_CLAUSE_RE = re.compile(f"[{re.escape(CLAUSE_DELIMITERS)}]")
_SENTENCE_RE = re.compile(f"[{re.escape(SENTENCE_DELIMITERS)}]")


def _split(text: str, pattern: re.Pattern[str]) -> list[str]:
    return [piece.strip() for piece in pattern.split(text or "") if piece and piece.strip()]


def poem_structure(content: str) -> dict[str, Any]:
    """分析一首诗的子句 / 句子 / 字数 / 韵脚 / 对仗（纯规则）。"""
    text = content or ""
    clauses = [{"text": piece, "chars": len(piece)} for piece in _split(text, _CLAUSE_RE)]
    sentences = _split(text, _SENTENCE_RE)
    line_lengths = [len(sentence) for sentence in sentences]
    rhyme_chars = [sentence[-1] for sentence in sentences if sentence]
    has_parallel_pairs = any(
        line_lengths[i] == line_lengths[i + 1] and line_lengths[i] > 0
        for i in range(len(line_lengths) - 1)
    )
    return {
        "clauses": clauses,
        "sentences": sentences,
        "line_lengths": line_lengths,
        "rhyme_chars": rhyme_chars,
        "has_parallel_pairs": has_parallel_pairs,
    }
