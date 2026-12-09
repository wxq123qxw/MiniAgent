"""``lexicon_lookup``：训练集静态词典（**flagged 消融**，方案 §7.5 / §20.2）。

**主轨默认禁用**（``VARIANT_LEXICON_LOOKUP``，``default:false``）：

- 官方任务禁止 RAG，但「训练集静态词典」在 P1 口径里**不构成** RAG（提示词内嵌 /
  训练集查表）；不过 P1 实测「查表默认开启导致 ``word_score=0.9719`` 而 ``emo_acc=0``」，
  而且任何训练集词典在 test 上都有泄漏面（4 个同名诗题，P1 实测命中上限 12.1%）。
  → 因此本工具只作**消融臂**，报告里必须单列。

**交叉拟合**（§5.5 泄漏防护）：``fold`` 参数指定「要排除的折」。

- ``fold = -1``（默认）→ 使用全部训练集（**有泄漏**，仅作消融基线）；
- ``fold = 0..n_folds-1`` → 排除第 ``fold`` 折的诗，只用其余折建词典
  （评测第 ``fold`` 折时调用，确保被评测的诗不在词典里）。

返回 ``{word, found, definition, fold, n_folds, n_excluded_poems, source}``。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from miniagent.tools.registry import PROJECT_ROOT

__all__ = [
    "PROJECT_ROOT",
    "TRAIN_TASK1_PATH",
    "N_FOLDS",
    "load_train_lexicon",
    "lexicon_lookup",
]

#: 训练集（task1 的 keywords 字段就是 P1 的查表来源）。
TRAIN_TASK1_PATH = PROJECT_ROOT / "data" / "train_task1.json"

#: 交叉拟合的默认折数。
N_FOLDS = 5

_TRAIN_CACHE: list[dict[str, Any]] | None = None


def _load_train() -> list[dict[str, Any]]:
    global _TRAIN_CACHE
    if _TRAIN_CACHE is None:
        raw = json.loads(TRAIN_TASK1_PATH.read_text(encoding="utf-8"))
        _TRAIN_CACHE = [rec for rec in raw if isinstance(rec, dict)]
    return _TRAIN_CACHE


def load_train_lexicon(fold: int = -1, *, n_folds: int = N_FOLDS) -> dict[str, str]:
    """按折构建「词 → 释义」词典。

    ``fold=-1`` → 全量（含泄漏）；``fold>=0`` → 排除第 ``fold`` 折的诗。
    与 P1 的 ``LookupDict.from_train()`` 一致：**首次出现优先**（``setdefault``）。
    """
    lexicon: dict[str, str] = {}
    excluded = 0
    for index, poem in enumerate(_load_train()):
        if 0 <= fold < n_folds and index % n_folds == fold:
            excluded += 1
            continue
        keywords = poem.get("keywords")
        if not isinstance(keywords, dict):
            continue
        for word, definition in keywords.items():
            lexicon.setdefault(str(word), str(definition))
    return lexicon


def lexicon_lookup(word: str, fold: int = -1) -> dict[str, Any]:
    """在训练集静态词典里查一个词（**flagged 消融**）。"""
    key = str(word or "").strip()
    lexicon = load_train_lexicon(int(fold))
    definition = lexicon.get(key)
    return {
        "word": key,
        "found": definition is not None,
        "definition": definition if definition is not None else "",
        "fold": int(fold),
        "n_folds": N_FOLDS,
        "n_dict_words": len(lexicon),
        "source": "train_task1_keywords",
        "warning": "训练集静态词典属 flagged 消融；fold=-1 存在泄漏，报告须单列。",
    }
