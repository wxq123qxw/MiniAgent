"""``corpus_search``：**flagged 消融**的检索工具（副轨专属 ``ABL_RETRIEVAL_ON``）。

**合规边界（重要）**：本工具**违反官方「禁止 RAG」**，因此

- 只在**副轨 B** 的 ``ABL_RETRIEVAL_ON`` 臂里出现（``configs/toolsets/task1_trackB_abl_retrieval.json``）；
- 产物必须标注「**违反禁止 RAG，不作为竞赛提交**」；
- 语料**不含任何金标**（见下）。

**语料口径（防泄漏优先）**：语料只由**诗题 / 作者 / 正文**构成，
来源是公开的 ``data/train_task1.json`` 与 ``data/test_task1.json``。
**不读** ``keywords`` / ``trans`` / ``emotion`` / ``qa_*`` / ``choose`` 任何一个字段
—— 这些字段承载的是「答案侧」信息（训练集的参考释义与译文、评测集的问句与候选标签）。
因此本臂测的是「**多一个检索通道**（语料不含答案）对成绩/成本的影响」，
而不是「检索能不能直接命中答案」（那需要含答案的语料，被防泄漏约束排除）。

**打分**：自带的确定性 BM25（不依赖 ``rank_bm25``，避免装依赖失败），
分词与 :func:`miniagent.tools.builtin.kb_search.tokenize` 同口径
（ASCII 词 + 中文单字 + 相邻二字）。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from miniagent.tools.builtin.kb_search import tokenize
from miniagent.tools.registry import PROJECT_ROOT

__all__ = [
    "CORPUS_SOURCES",
    "CORPUS_FIELDS",
    "build_corpus",
    "corpus_search",
]

#: 语料来源（公开数据文件；**只读**，不写回）。
CORPUS_SOURCES: tuple[tuple[str, Path], ...] = (
    ("train_task1", PROJECT_ROOT / "data" / "train_task1.json"),
    ("test_task1", PROJECT_ROOT / "data" / "test_task1.json"),
)

#: **只允许进入语料的字段**（其余字段一律丢弃——它们是答案侧信息）。
CORPUS_FIELDS: tuple[str, ...] = ("title", "author", "content")

_ASCII_RE = re.compile(r"[a-z0-9]+")

_CORPUS: list[dict[str, Any]] | None = None


def build_corpus() -> list[dict[str, Any]]:
    """构造检索语料（**只含诗题/作者/正文**）。"""
    global _CORPUS
    if _CORPUS is not None:
        return _CORPUS
    docs: list[dict[str, Any]] = []
    for source, path in CORPUS_SOURCES:
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # pragma: no cover - 坏文件跳过
            continue
        if not isinstance(raw, list):
            continue
        for index, poem in enumerate(raw):
            if not isinstance(poem, dict):
                continue
            text = " ".join(str(poem.get(field) or "") for field in CORPUS_FIELDS).strip()
            if not text:
                continue
            docs.append(
                {
                    "source": source,
                    "title": str(poem.get("title") or f"{source}#{index}"),
                    "author": str(poem.get("author") or ""),
                    "text": text,
                }
            )
    _CORPUS = docs
    return _CORPUS


def _bm25_scores(query_tokens: list[str], docs: list[dict[str, Any]]) -> list[float]:
    """确定性 BM25 打分（``k1=1.5`` / ``b=0.75``；纯 Python，无外部依赖）。"""
    tokenized = [tokenize(doc["text"]) for doc in docs]
    n = len(tokenized)
    if not n:
        return []
    avgdl = sum(len(t) for t in tokenized) / max(n, 1)
    df: dict[str, int] = {}
    for tokens in tokenized:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1
    k1, b = 1.5, 0.75
    scores: list[float] = []
    for tokens in tokenized:
        tf: dict[str, int] = {}
        for term in tokens:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        for term in set(query_tokens):
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            denom = freq + k1 * (1 - b + b * len(tokens) / max(avgdl, 1e-9))
            score += idf * (freq * (k1 + 1)) / max(denom, 1e-9)
        scores.append(score)
    return scores


def corpus_search(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """在**无金标**语料里做 BM25 检索（**flagged 消融**：违反官方禁止 RAG）。"""
    corpus = build_corpus()
    if not corpus:
        return []
    text = str(query or "").strip()
    if not text:
        return []
    scores = _bm25_scores(tokenize(text), corpus)
    k = max(1, int(top_k))
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:k]
    out: list[dict[str, Any]] = []
    for index in order:
        doc = corpus[index]
        out.append(
            {
                "title": doc["title"],
                "author": doc["author"],
                "snippet": doc["text"].replace("\n", " ")[:120],
                "score": round(float(scores[index]), 6),
                "source": doc["source"],
            }
        )
    return out
