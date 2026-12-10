"""``memory_search``：**flagged 消融**的向量记忆检索（副轨专属 ``ABL_EXPERIENCE_MEMORY``）。

**向量口径（如实标注）**：本机**无 GPU、无 embedding 服务**，因此这里用
**不依赖任何模型**的近似：*hashing 词袋（字符二元组）* + *余弦相似度*。

- **不是**语义向量（没有词义泛化能力，同义不同形就匹配不上）；
- 它只是为了让「接一个向量记忆库」这件事**可运行、可断言**，
  报告里必须按「非语义向量，仅为该臂的可运行近似」表述。

**记忆库里放什么（防泄漏优先）**：只有 ``configs/experience_rules.json`` 里的
**流程/格式规则**（该文件自带 ``content_constraint``：不含诗歌内容知识）。
**不读**任何金标字段，也**不读** ``artifacts/eval/**``。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from miniagent.tools.registry import PROJECT_ROOT

__all__ = [
    "RULES_PATH",
    "build_memory_store",
    "hashing_vector",
    "memory_search",
]

#: 经验规则表（流程/格式规则，不含诗歌内容知识）。
RULES_PATH = PROJECT_ROOT / "configs" / "experience_rules.json"

#: hashing 的维度（固定值，保证同一输入两次运行逐字节相同）。
VECTOR_DIM = 256

_STORE: list[dict[str, Any]] | None = None


def _tokens(text: str) -> list[str]:
    """字符二元组 + 单字（确定性分词，不依赖 jieba / 模型）。"""
    chars = [ch for ch in str(text or "") if not ch.isspace()]
    out = list(chars)
    out.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return out


def hashing_vector(text: str, dim: int = VECTOR_DIM) -> dict[str, float]:
    """hashing 词袋向量（``sha1`` 哈希到固定维度，L2 归一化）。"""
    counts: dict[str, float] = {}
    for token in _tokens(text):
        slot = int(hashlib.sha1(token.encode("utf-8")).hexdigest()[:8], 16) % int(dim)
        counts[str(slot)] = counts.get(str(slot), 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def build_memory_store() -> list[dict[str, Any]]:
    """构造记忆库：经验规则表的每条规则一条记忆。"""
    global _STORE
    if _STORE is not None:
        return _STORE
    docs: list[dict[str, Any]] = []
    if RULES_PATH.exists():
        try:
            blob = json.loads(RULES_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # pragma: no cover - 坏文件跳过
            blob = {}
        for rule in blob.get("rules") or []:
            if not isinstance(rule, dict):
                continue
            statement = str(rule.get("statement") or "").strip()
            if not statement:
                continue
            rid = str(rule.get("id") or "")
            docs.append(
                {
                    "id": rid,
                    "text": statement,
                    "source": "experience_rules",
                    "vector": hashing_vector(f"{rid} {statement}"),
                }
            )
    _STORE = docs
    return _STORE


def memory_search(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """在向量记忆库里做近邻检索（**flagged 消融**：副轨专属）。"""
    store = build_memory_store()
    if not store:
        return []
    text = str(query or "").strip()
    if not text:
        return []
    qvec = hashing_vector(text)
    scored: list[tuple[float, dict[str, Any]]] = []
    for doc in store:
        vec = doc["vector"]
        common = set(qvec) & set(vec)
        score = sum(qvec[k] * vec[k] for k in common)
        scored.append((float(score), doc))
    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("id") or "")))
    out: list[dict[str, Any]] = []
    for score, doc in scored[: max(1, int(top_k))]:
        out.append(
            {
                "id": doc["id"],
                "text": doc["text"],
                "score": round(score, 6),
                "source": doc["source"],
            }
        )
    return out
