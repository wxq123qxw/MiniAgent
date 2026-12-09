"""``kb_search`` / ``experience_search``：**flagged 消融**的检索类工具（方案 §7.5 / §9.2）。

两个工具都**不在主轨默认工具集里**，只在显式开启的 flagged 变体下出现：

- ``kb_search``（``VARIANT_RETRIEVAL_ON`` / ``ABL_RETRIEVAL_ON``）：BM25 检索
  ``train_task1`` + ``train_task2`` + P1 的 5 条 few-shot。**违反官方「禁止 RAG」，
  不作为竞赛提交**，报告里必须单列。
- ``experience_search``（``VARIANT_EXPERIENCE_MEMORY``）：P3 的钩子 —— 检索历史失败经验。
  这里给一个**最小可用实现**：读一份 JSONL（历史失败记录），按关键词重合度打分。
  不建向量库（P2 主轨禁止向量库）。

分词说明：中文用「单字 + 相邻二字」切分（确定性、无外部依赖、无需 jieba）。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from miniagent.tools.registry import PROJECT_ROOT

__all__ = [
    "PROJECT_ROOT",
    "TRAIN_TASK1_PATH",
    "TRAIN_TASK2_PATH",
    "FEWSHOT_PATH",
    "EXPERIENCE_ENV_VAR",
    "EXPERIENCE_DEFAULT_PATH",
    "tokenize",
    "build_kb_corpus",
    "kb_search",
    "experience_search",
]

TRAIN_TASK1_PATH = PROJECT_ROOT / "data" / "train_task1.json"
TRAIN_TASK2_PATH = PROJECT_ROOT / "data" / "train_task2.json"
FEWSHOT_PATH = PROJECT_ROOT / "vendor" / "p1" / "configs" / "fewshot_task1.json"

#: 经验库 JSONL 的环境变量（测试与离线环境用）。
EXPERIENCE_ENV_VAR = "MINIAGENT_EXPERIENCE_JSONL"

#: 经验库 JSONL 的默认位置。
EXPERIENCE_DEFAULT_PATH = PROJECT_ROOT / "artifacts" / "experience" / "failures.jsonl"

_ASCII_RE = re.compile(r"[a-z0-9]+")
_TITLE_RE = re.compile(r'"title"\s*:\s*"([^"]+)"')

_CORPUS: list[dict[str, Any]] | None = None


def tokenize(text: str) -> list[str]:
    """确定性分词：ASCII 词 + 中文单字 + 相邻二字。"""
    lowered = (text or "").lower()
    tokens: list[str] = _ASCII_RE.findall(lowered)
    chars = [ch for ch in lowered if "一" <= ch <= "鿿"]
    tokens.extend(chars)
    tokens.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return tokens


def build_kb_corpus() -> list[dict[str, Any]]:
    """构造检索语料：``train_task1`` + ``train_task2`` + 5 条 few-shot。"""
    global _CORPUS
    if _CORPUS is not None:
        return _CORPUS
    docs: list[dict[str, Any]] = []

    for poem in json.loads(TRAIN_TASK1_PATH.read_text(encoding="utf-8")):
        if not isinstance(poem, dict):
            continue
        keywords = poem.get("keywords") or {}
        kw_text = " ".join(f"{k} {v}" for k, v in keywords.items()) if isinstance(keywords, dict) else ""
        body = " ".join(
            str(part)
            for part in (poem.get("title"), poem.get("content"), kw_text, poem.get("trans"), poem.get("emotion"))
            if part
        )
        docs.append(
            {
                "source": "train_task1",
                "title": str(poem.get("title") or ""),
                "author": str(poem.get("author") or ""),
                "text": body,
            }
        )

    for index, item in enumerate(json.loads(TRAIN_TASK2_PATH.read_text(encoding="utf-8"))):
        if not isinstance(item, dict):
            continue
        body = f"{item.get('que', '')} {item.get('answer', '')}".strip()
        docs.append(
            {
                "source": "train_task2",
                "title": f"train_task2#{index}",
                "author": "",
                "text": body,
            }
        )

    for index, shot in enumerate(json.loads(FEWSHOT_PATH.read_text(encoding="utf-8"))):
        if not isinstance(shot, dict):
            continue
        user = str(shot.get("user") or "")
        assistant = str(shot.get("assistant") or "")
        match = _TITLE_RE.search(user)
        docs.append(
            {
                "source": "fewshot_task1",
                "title": match.group(1) if match else f"fewshot#{index}",
                "author": "",
                "text": f"{user} {assistant}".strip(),
            }
        )

    _CORPUS = docs
    return _CORPUS


def kb_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """BM25 检索（**flagged 消融**：违反官方「禁止 RAG」，不作为竞赛提交）。"""
    from rank_bm25 import BM25Okapi  # 惰性 import：rank-bm25 只在消融臂里需要

    corpus = build_kb_corpus()
    if not corpus:
        return []
    tokens = [tokenize(doc["text"]) for doc in corpus]
    bm25 = BM25Okapi(tokens)
    scores = bm25.get_scores(tokenize(query))
    k = max(1, int(top_k))
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:k]
    out: list[dict[str, Any]] = []
    for index in order:
        doc = corpus[index]
        text = doc["text"].replace("\n", " ")
        out.append(
            {
                "title": doc["title"],
                "author": doc["author"],
                "snippet": text[:120],
                "score": round(float(scores[index]), 6),
                "source": doc["source"],
            }
        )
    return out


def _experience_path() -> Path:
    env = os.environ.get(EXPERIENCE_ENV_VAR)
    return Path(env) if env else EXPERIENCE_DEFAULT_PATH


def experience_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """检索历史失败经验（P3 钩子的最小实现；**flagged 消融**）。

    经验库是一份 JSONL，每行 ``{run_id, idx, failure_mode, lesson, score, text?}``。
    打分 = 查询词与记录文本的关键词重合度（不建向量库）。
    """
    path = _experience_path()
    if not path.exists():
        return []
    query_tokens = set(tokenize(query))
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:  # pragma: no cover - 读盘异常的兜底
        return []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:  # noqa: BLE001 —— 坏行跳过，不让工具整体失败
            continue
        if not isinstance(obj, dict):
            continue
        records.append(obj)

    scored: list[dict[str, Any]] = []
    for record in records:
        haystack = " ".join(
            str(record.get(key) or "")
            for key in ("failure_mode", "lesson", "text", "question", "answer")
        )
        overlap = len(query_tokens & set(tokenize(haystack)))
        scored.append(
            {
                "run_id": str(record.get("run_id") or ""),
                "idx": record.get("idx"),
                "failure_mode": str(record.get("failure_mode") or ""),
                "lesson": str(record.get("lesson") or ""),
                "score": float(record.get("score") or 0.0),
                "match": overlap,
            }
        )
    scored.sort(key=lambda r: (-int(r["match"]), -float(r["score"]), str(r["run_id"])))
    return scored[: max(1, int(top_k))]
