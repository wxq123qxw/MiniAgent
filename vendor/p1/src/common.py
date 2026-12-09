"""公共能力：路径、分句、JSON 修复、schema 校验、文本指标、产物写入。

本模块是全流水线唯一的口径来源。训练、推理、评测三段必须共用这里的
分句规则与 JSON 修复链，否则训练与评测的句子边界会漂移。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------- 路径

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
PRED_DIR = ROOT / "preds"
REPORT_DIR = ROOT / "reports"
RUN_DIR = ROOT / "runs"
LOG_DIR = ROOT / "logs"
DOCS_DIR = ROOT / "docs"
CONFIG_DIR = ROOT / "configs"

for _d in (DATA_DIR, ARTIFACTS_DIR, PRED_DIR, REPORT_DIR, RUN_DIR, LOG_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 日志

_LOG_FMT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FMT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


LOG = get_logger("common")

# ---------------------------------------------------------------- 分句

#: 诗句切分用的分隔符集合。逗号计入切分，因为古诗的“句”以逗号为界；
#: 顿号保留，因为它连接的是同一句内的并列成分，切开会破坏语义。
CLAUSE_SPLIT_RE = re.compile(r"[。！？；，\n]+")

#: 译文切分额外按顿号与冒号切，译文常用它们分隔并列成分。
TRANS_SPLIT_RE = re.compile(r"[。！？；，：\n]+")


def split_clauses(text: str, pattern: re.Pattern[str] = CLAUSE_SPLIT_RE) -> list[str]:
    """把文本切成句子单元，去掉空白项。"""
    if not text:
        return []
    return [c.strip() for c in pattern.split(text) if c and c.strip()]


def split_content_clauses(text: str) -> list[str]:
    return split_clauses(text, CLAUSE_SPLIT_RE)


def split_trans_clauses(text: str) -> list[str]:
    return split_clauses(text, TRANS_SPLIT_RE)


def normalize_punct(text: str) -> str:
    """统一中英文标点，供文本相似度计算使用。"""
    table = str.maketrans(
        {
            "，": ",", "。": ".", "；": ";", "：": ":", "？": "?", "！": "!",
            "（": "(", "）": ")", "“": '"', "”": '"', "‘": "'", "’": "'",
            "《": "<", "》": ">", "、": ",", "—": "-", "～": "~",
        }
    )
    return re.sub(r"\s+", "", text.translate(table))


# ---------------------------------------------------------------- JSON 修复

_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_MD_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
_CN_QUOTE_RE = re.compile(r"[“”‘’]")


def _try_json(text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _balanced_object(text: str) -> str | None:
    """截取第一个平衡的花括号块，跳过字符串内部的括号。"""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """多级 JSON 修复链，任何一级成功即返回。

    级别：直接解析 → 去代码围栏 → 去尾逗号 → 中文引号替换 → 平衡括号截取
    → 正则提取三个目标字段。
    """
    if not raw:
        return None
    text = raw.strip()

    obj = _try_json(text)
    if obj is not None:
        return obj

    obj = _try_json(_MD_FENCE_RE.sub("", text))
    if obj is not None:
        return obj

    obj = _try_json(_TRAILING_COMMA_RE.sub(r"\1", text))
    if obj is not None:
        return obj

    obj = _try_json(_TRAILING_COMMA_RE.sub(r"\1", _CN_QUOTE_RE.sub("『", text)))
    if obj is not None:
        return obj

    obj = _try_json(_TRAILING_COMMA_RE.sub(r"\1", _CN_QUOTE_RE.sub('"', text)))
    if obj is not None:
        return obj

    balanced = _balanced_object(text)
    if balanced:
        for candidate in (balanced, _TRAILING_COMMA_RE.sub(r"\1", balanced)):
            obj = _try_json(candidate)
            if obj is not None:
                return obj

    return _regex_fields(text)


_WORD_FIELD_RE = re.compile(r"[\"“]([^\"”]{1,24})[\"”]\s*[:：]\s*[\"“]([^\"”]{0,300})[\"”]")
_CHOOSE_RE = re.compile(r"[\"“]?choose_id[\"”]?\s*[:：]\s*[\"“]?([ABCD])[\"”]?", re.IGNORECASE)


def _regex_fields(text: str) -> dict[str, Any] | None:
    """最后的兜底：用正则捞出成对字段。"""
    pairs = _WORD_FIELD_RE.findall(text)
    if not pairs:
        return None
    out: dict[str, Any] = {"ans_qa_words": {}, "ans_qa_sents": {}}
    for key, value in pairs:
        if key in ("ans_qa_words", "ans_qa_sents"):
            continue
        target = "ans_qa_words" if len(key) <= 4 else "ans_qa_sents"
        out[target][key] = value
    m = _CHOOSE_RE.search(text)
    if m:
        out["choose_id"] = m.group(1).upper()
    if not out["ans_qa_words"] and not out["ans_qa_sents"] and "choose_id" not in out:
        return None
    return out


# ---------------------------------------------------------------- 校验

_LETTERS = ("A", "B", "C", "D")


@dataclass
class ValidationReport:
    total: int = 0
    valid: int = 0
    empty_word_fields: int = 0
    empty_sent_fields: int = 0
    bad_choose: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def compliance_rate(self) -> float:
        return self.valid / self.total if self.total else 0.0

    @property
    def empty_rate(self) -> float:
        if not self.total:
            return 0.0
        empty = self.empty_word_fields + self.empty_sent_fields
        return empty / self.total

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "valid": self.valid,
            "compliance_rate": round(self.compliance_rate, 4),
            "empty_word_fields": self.empty_word_fields,
            "empty_sent_fields": self.empty_sent_fields,
            "empty_rate": round(self.empty_rate, 4),
            "bad_choose": self.bad_choose,
            "problems": self.problems[:50],
        }


def validate_task1_record(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    """校验一条 task1 预测是否满足提交契约。"""
    problems: list[str] = []
    idx = item.get("idx")
    if record.get("idx") != idx:
        problems.append(f"idx 不匹配: 期望 {idx}, 实际 {record.get('idx')}")

    words = record.get("ans_qa_words")
    if not isinstance(words, dict):
        problems.append("ans_qa_words 不是对象")
        words = {}
    for w in item.get("qa_words", []):
        val = words.get(w)
        if val is None:
            problems.append(f"缺少词条: {w}")
        elif not str(val).strip():
            problems.append(f"空词条: {w}")

    sents = record.get("ans_qa_sents")
    if not isinstance(sents, dict):
        problems.append("ans_qa_sents 不是对象")
        sents = {}
    for s in item.get("qa_sents", []):
        if s not in sents:
            problems.append(f"缺少句条: {s}")
        elif not str(sents[s]).strip():
            problems.append(f"空句条: {s}")

    choose = record.get("choose_id")
    if not isinstance(choose, str) or choose.strip().upper() not in _LETTERS:
        problems.append(f"choose_id 非法: {choose!r}")
    return (not problems), problems


def validate_task2_record(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    problems: list[str] = []
    idx = item.get("idx")
    if record.get("idx") != idx:
        problems.append(f"idx 不匹配: 期望 {idx}, 实际 {record.get('idx')}")
    flag = record.get("flag")
    if flag not in (0, 1):
        problems.append(f"flag 非法: {flag!r}")
    if not isinstance(record.get("answer", ""), str):
        problems.append("answer 不是字符串")
    if flag == 1 and not str(record.get("answer", "")).strip():
        problems.append("flag=1 但 answer 为空")
    return (not problems), problems


def audit_predictions(records: list[dict[str, Any]], items: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """对一批预测做整体合规审计。"""
    rep = ValidationReport(total=len(items))
    by_idx = {r.get("idx"): r for r in records}
    validator = validate_task1_record if kind == "task1" else validate_task2_record
    for item in items:
        rec = by_idx.get(item.get("idx"))
        if rec is None:
            rep.problems.append(f"缺失 idx={item.get('idx')}")
            continue
        ok, problems = validator(rec, item)
        if ok:
            rep.valid += 1
        else:
            rep.problems.extend(problems)
        if kind == "task1":
            words = rec.get("ans_qa_words") or {}
            sents = rec.get("ans_qa_sents") or {}
            for w in item.get("qa_words", []):
                if not str(words.get(w, "")).strip():
                    rep.empty_word_fields += 1
            for s in item.get("qa_sents", []):
                if not str(sents.get(s, "")).strip():
                    rep.empty_sent_fields += 1
            if str(rec.get("choose_id", "")).strip().upper() not in _LETTERS:
                rep.bad_choose += 1
    return rep.to_dict()


# ---------------------------------------------------------------- 文本指标

_CJK_RE = re.compile(r"[一-鿿]")
_TOKEN_RE = re.compile(r"[一-鿿]|[a-zA-Z0-9]+")

STOPWORDS = {
    "的", "了", "着", "过", "是", "在", "和", "与", "也", "都", "而", "及", "或",
    "一", "个", "这", "那", "有", "为", "以", "于", "其", "之", "则", "但", "却",
    "不", "无", "并", "又", "如", "若", "则", "很", "更", "最", "被", "把", "对",
    "a", "an", "the", "of", "and", "to", "in", "is", "are", "was",
}


def tokenize_zh(text: str) -> list[str]:
    """中文按字切，英文数字按词切。轻量且无外部依赖。"""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def tokenize_zh_jieba(text: str) -> list[str]:
    """jieba 词级切分；jieba 不可用时回退到字级。"""
    if not text:
        return []
    try:
        import jieba  # type: ignore

        return [t for t in jieba.lcut(text) if t.strip()]
    except Exception:
        return tokenize_zh(text)


def content_tokens(text: str, drop_stop: bool = True) -> list[str]:
    toks = tokenize_zh(text)
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def token_f1(pred: str, ref: str) -> float:
    """关键义素 F1：分词后算 token 级 F1。"""
    p = content_tokens(pred)
    r = content_tokens(ref)
    if not p or not r:
        return 1.0 if (not p and not r) else 0.0
    common: dict[str, int] = {}
    for t in p:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in r:
        if common.get(t, 0) > 0:
            common[t] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(p)
    rec = overlap / len(r)
    return 2 * prec * rec / (prec + rec)


def semantic_coverage(pred: str, ref: str) -> float:
    """语义覆盖度：参考句的实词有多少被预测覆盖。"""
    r = content_tokens(ref)
    if not r:
        return 1.0
    p = set(content_tokens(pred))
    hit = sum(1 for t in r if t in p)
    return hit / len(r)


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_n(pred: str, ref: str, n: int) -> float:
    p = tokenize_zh_jieba(pred)
    r = tokenize_zh_jieba(ref)
    if len(p) < n or len(r) < n:
        return 0.0
    from collections import Counter

    pc, rc = Counter(tuple(p[i : i + n]) for i in range(len(p) - n + 1)), None
    rc = Counter(tuple(r[i : i + n]) for i in range(len(r) - n + 1))
    overlap = sum(min(c, rc[g]) for g, c in pc.items())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(pc.values())
    rec = overlap / sum(rc.values())
    return 2 * prec * rec / (prec + rec)


def rouge_l_builtin(pred: str, ref: str) -> float:
    """内置 ROUGE-L（标准 LCS）。rouge_score 可用时优先用其 union-LCS。"""
    p = tokenize_zh_jieba(pred)
    r = tokenize_zh_jieba(ref)
    if not p or not r:
        return 0.0
    l = _lcs_len(p, r)
    if l == 0:
        return 0.0
    prec = l / len(p)
    rec = l / len(r)
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L（F1）。

    **统一用内置的 jieba + LCS 实现，不走 rouge_score 库。**

    原因（2026-11-02 一次真实跨机不一致）：`rouge_score` 的默认分词器
    只保留 `a-z0-9`，纯中文会被**整段清空**，于是 target 与 prediction 都变成空串，
    LCS = 0，ROUGE-L 恒为 0.0。而本地环境没装该库、走内置实现得 1.0，
    服务器装了 `rouge_score` 得 0.0——同一份预测、同一份代码，两台机器结果不同。
    这类「库装没装取决于机器」的不确定性必须从实现里根除：
    指标只允许有一个来源，且该来源必须支持中文。
    """
    return rouge_l_builtin(pred, ref)


def confusion_metrics(pairs: Iterable[tuple[str, str]]) -> dict[str, Any]:
    """由 (gold, pred) 对计算 accuracy、macro-F1 与混淆矩阵。"""
    from collections import Counter, defaultdict

    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    conf: dict[str, Counter[str]] = defaultdict(Counter)
    correct = 0
    total = 0
    for gold, pred in pairs:
        total += 1
        conf[gold][pred] += 1
        if gold == pred:
            correct += 1
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lab in labels:
        tp = conf[lab][lab]
        fp = sum(conf[g][lab] for g in labels if g != lab)
        fn = sum(conf[lab][p] for p in labels if p != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[lab] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": tp + fn}
        f1s.append(f1)
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_class": per_class,
        "confusion_matrix": {g: dict(conf[g]) for g in labels},
        "labels": labels,
        "total": total,
    }


# ---------------------------------------------------------------- 产物写入


def sha256_short(obj: Any, length: int = 8) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def write_json(path: Path, obj: Any, force: bool = False, indent: int = 2) -> Path:
    """写 JSON 产物。同名文件已存在且内容不同则拒绝覆盖。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_short(obj)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if path.exists() and not force:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            old = None
        if old is not None and sha256_short(old) != digest:
            raise FileExistsError(f"{path} 已存在且内容不同，确认后用 force=True 覆盖")
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")
    sidecar.write_text(digest, encoding="utf-8")
    return path


def write_jsonl(path: Path, rows: Iterable[Any], force: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"{path} 已存在，确认后用 force=True 覆盖")
    materialized = list(rows)
    with path.open("w", encoding="utf-8") as fh:
        for row in materialized:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    # 与 write_json 一致地写旁车哈希，便于跨机器核对产物是否一致。
    # 用与 sha256_short 相同的规范化口径（sort_keys），因此核对脚本
    # 可以对 JSONL 也用「读进来再规范化哈希」的方式复算。
    path.with_suffix(path.suffix + ".sha256").write_text(
        sha256_short(materialized), encoding="utf-8"
    )
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[Any]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_data(name: str) -> Any:
    return read_json(DATA_DIR / name)


def relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)
