"""评测集 record schema 与加载 / 切分辅助。

约定（方案 §5.2 / §5.6 / §11.4）：

- 每个评测集是一个 JSON 文件，顶层固定键：
  ``eval_set / task / version / seed / splits / records``
  （``task2_official_125`` 额外带一个 ``gold_ref`` 块，**金标不内联**）。
- 每个 ``.json`` 产物旁写 ``.sha256`` 旁车，**P1 约定**：
  规范化 JSON（``json.dumps(obj, ensure_ascii=False, sort_keys=True)``）的
  SHA-256 **前 8 位十六进制**。
- task1 record 字段顺序即 P1 ``dev_task1.json`` 的顺序（评测器按字段名取值，
  顺序只影响人读 diff）。
- ``idx`` 是**稳定合成 idx**（``0..N-1``，按构建顺序），与官方 test 的 idx
  无关，禁止与官方 test 混用（§5.2 step 8）。

本模块**不读取任何金标**（``task2_labels.json`` / ``task2_answer_refs.json``
由评测器自己的 accessor 读取并写访问日志，见 §5.5）。
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

#: 评测集 JSON 的 ``version`` 字段。
EVAL_FORMAT_VERSION = "1.0"

#: task1 / task2 的选项字母。
LETTERS: tuple[str, ...] = ("A", "B", "C", "D")

#: 情感选项默认的干扰项来源（严格口径：不触碰官方 test 的选项词表）。
DISTRACTOR_SOURCE_STRICT = "p1_short_pool"

#: 允许的 task1 记录字段（评测器按名取值）。
TASK1_RECORD_KEYS: tuple[str, ...] = (
    "idx",
    "title",
    "author",
    "content",
    "qa_words",
    "qa_sents",
    "choose",
    "ans_qa_words",
    "ans_qa_sents",
    "choose_id",
    "gold_emotion",
    "option_style",
    "length_rank",
    "align_fallback",
    "align_confidence",
    "clause_count",
    "span_len",
    "gold_len",
    "distractor_source",
    # 以下为附加的核验字段（评测器可忽略）
    "clause_counts",
    "span_lens",
)

#: 允许的 task2 记录字段。
TASK2_RECORD_KEYS: tuple[str, ...] = ("idx", "que", "flag", "answer", "source")


# ---------------------------------------------------------------- 哈希 / 读写


def canonical_json(obj: Any) -> str:
    """规范化 JSON 文本（P1 ``sha256_short`` 的口径）。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def canonical_sha256(obj: Any, length: int = 8) -> str:
    """规范化 JSON 的 SHA-256 前 ``length`` 位十六进制（P1 约定）。"""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:length]


def file_sha256(path: Path) -> str:
    """文件原始字节的 SHA-256（完整 64 位）。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json_with_sidecar(path: Path, obj: Any, force: bool = False) -> Path:
    """写 JSON 产物并写 ``.sha256`` 旁车。

    旁车口径与 P1 ``common.write_json`` 一致（规范化 JSON 的前 8 位）。
    ``force=False``（默认，同 P1）：同名文件已存在且**内容不同**时抛
    ``FileExistsError``；内容相同则原样重写（可重入）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = canonical_sha256(obj)
    if path.exists() and not force:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            old = None
        if old is not None and canonical_sha256(old) != digest:
            raise FileExistsError(f"{path} 已存在且内容不同，确认后用 --force 覆盖")
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    path.with_suffix(path.suffix + ".sha256").write_text(digest, encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_sidecar(path: Path) -> bool:
    """校验 ``.sha256`` 旁车与文件内容一致。"""
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.exists():
        return False
    obj = json.loads(path.read_text(encoding="utf-8"))
    return sidecar.read_text(encoding="utf-8").strip() == canonical_sha256(obj)


# ---------------------------------------------------------------- record


@dataclass
class Task1Record:
    """一条 task1 评测记录。

    ``align_confidence`` 是**逐子句**置信度（方案 §5.2 step 4：各子句
    ``(score*coverage)**0.5``），按 span 顺序拼接，因此长度等于
    ``sum(clause_counts)``；``clause_count`` / ``span_len`` 是该记录所有
    span 的**合计**（子句数 / 字符数），单 span 记录时即该 span 的值。
    """

    idx: int
    title: str
    author: str
    content: str
    qa_words: list[str]
    qa_sents: list[str]
    choose: dict[str, str]
    ans_qa_words: dict[str, str]
    ans_qa_sents: dict[str, str]
    choose_id: str
    gold_emotion: str
    option_style: str
    length_rank: int
    align_fallback: bool
    align_confidence: list[float]
    clause_count: int
    span_len: int
    gold_len: int
    distractor_source: str
    clause_counts: list[int] = field(default_factory=list)
    span_lens: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "title": self.title,
            "author": self.author,
            "content": self.content,
            "qa_words": list(self.qa_words),
            "qa_sents": list(self.qa_sents),
            "choose": dict(self.choose),
            "ans_qa_words": dict(self.ans_qa_words),
            "ans_qa_sents": dict(self.ans_qa_sents),
            "choose_id": self.choose_id,
            "gold_emotion": self.gold_emotion,
            "option_style": self.option_style,
            "length_rank": self.length_rank,
            "align_fallback": self.align_fallback,
            "align_confidence": list(self.align_confidence),
            "clause_count": self.clause_count,
            "span_len": self.span_len,
            "gold_len": self.gold_len,
            "distractor_source": self.distractor_source,
            "clause_counts": list(self.clause_counts),
            "span_lens": list(self.span_lens),
        }

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "Task1Record":
        return cls(**{k: obj[k] for k in cls.__dataclass_fields__ if k in obj})


@dataclass
class Task2Record:
    """一条 task2 评测记录。"""

    idx: int
    que: str
    flag: int
    answer: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "que": self.que,
            "flag": self.flag,
            "answer": self.answer,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "Task2Record":
        return cls(**{k: obj[k] for k in cls.__dataclass_fields__ if k in obj})


@dataclass
class EvalSet:
    """一个评测集文件。"""

    eval_set: str
    task: str
    version: str
    seed: int
    splits: dict[str, list[int]]
    records: list[dict[str, Any]]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "eval_set": self.eval_set,
            "task": self.task,
            "version": self.version,
            "seed": self.seed,
            "splits": {k: list(v) for k, v in self.splits.items()},
            "records": list(self.records),
        }
        out.update(self.extra)
        return out

    def records_for(self, split: str) -> list[dict[str, Any]]:
        if split not in self.splits:
            raise KeyError(f"{self.eval_set} 没有 split={split!r}，可用：{sorted(self.splits)}")
        return [self.records[i] for i in self.splits[split]]


def load_eval_set(path: Path) -> EvalSet:
    """读一个评测集文件。"""
    obj = read_json(Path(path))
    known = {"eval_set", "task", "version", "seed", "splits", "records"}
    extra = {k: v for k, v in obj.items() if k not in known}
    return EvalSet(
        eval_set=obj["eval_set"],
        task=obj["task"],
        version=obj["version"],
        seed=obj["seed"],
        splits={k: list(v) for k, v in obj["splits"].items()},
        records=list(obj["records"]),
        extra=extra,
    )


# ---------------------------------------------------------------- 切分


def stratified_split(
    records: Sequence[Mapping[str, Any]],
    dev_ratio: float,
    seed: int,
    stratum_key: Callable[[Mapping[str, Any]], Any],
    group_key: Callable[[Mapping[str, Any]], Any] | None = None,
) -> tuple[list[int], list[int]]:
    """分层切分成 (dev_idx, locked_idx)。

    - ``group_key`` 相同的记录**整体**落在同一侧（防同题泄漏；P1 的
      ``split_poems`` 同样按诗题分组切分）。
    - ``stratum_key`` 定义分层（§5.2 step 6：``length_rank`` /
      ``clause_count`` / content 长度分位）。
    - 同一层内用固定 ``seed`` 打乱后取前若干组，因此结果可复现。
    """
    if group_key is None:

        def group_key(rec: Mapping[str, Any]) -> Any:  # pragma: no cover - 默认分支
            return rec.get("idx")

    groups: dict[Any, list[int]] = {}
    for i, rec in enumerate(records):
        groups.setdefault(group_key(rec), []).append(i)

    group_ids = sorted(groups, key=lambda g: (str(groups[g][0]), str(g)))
    strata: dict[Any, list[Any]] = {}
    for g in group_ids:
        rep = records[groups[g][0]]
        strata.setdefault(stratum_key(rep), []).append(g)

    target_groups = int(round(dev_ratio * len(group_ids)))
    raw: dict[Any, int] = {}
    for s in sorted(strata, key=str):
        raw[s] = int(round(dev_ratio * len(strata[s])))

    # 把各层四舍五入造成的总量偏差补回来（优先补到余数最大的层）。
    def _adjust(delta: int) -> None:
        guard = 0
        while delta != 0 and guard < 10000:
            guard += 1
            order = sorted(
                strata,
                key=lambda s: (
                    -(raw[s] / len(strata[s])) if strata[s] else 0.0,
                    str(s),
                ),
            )
            moved = False
            for s in order:
                if delta > 0 and raw[s] < len(strata[s]):
                    raw[s] += 1
                    delta -= 1
                    moved = True
                    break
                if delta < 0 and raw[s] > 0:
                    raw[s] -= 1
                    delta += 1
                    moved = True
                    break
            if not moved:
                break

    _adjust(target_groups - sum(raw.values()))

    rng = random.Random(seed)
    dev_groups: list[Any] = []
    for s in sorted(strata, key=str):
        gs = list(strata[s])
        rng.shuffle(gs)
        dev_groups.extend(gs[: raw[s]])

    dev_set = set(dev_groups)
    dev_idx: list[int] = []
    locked_idx: list[int] = []
    for g in group_ids:
        if g in dev_set:
            dev_idx.extend(groups[g])
        else:
            locked_idx.extend(groups[g])
    return sorted(dev_idx), sorted(locked_idx)


# ---------------------------------------------------------------- 小工具


def quantile_bucket(values: Sequence[float], q: int, buckets: int = 4) -> list[int]:
    """把一组数值按分位切成 ``buckets`` 档（0..buckets-1）。"""
    if not values:
        return []
    ordered = sorted(values)
    n = len(ordered)
    out: list[int] = []
    for v in values:
        pos = sum(1 for x in ordered if x < v)
        eq = sum(1 for x in ordered if x == v)
        rank = pos + max(eq - 1, 0) / max(eq, 1)
        b = int(rank * buckets / n)
        out.append(min(b, buckets - 1))
    return out


def counter_to_dict(counter: Mapping[Any, int]) -> dict[str, int]:
    """Counter → 字符串键字典（键按字符串排序，保证输出稳定）。"""
    return {str(k): int(v) for k, v in sorted(counter.items(), key=lambda kv: str(kv[0]))}


def iter_records(payload: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    """迭代一个评测集 payload 的记录。"""
    return iter(payload.get("records") or [])
