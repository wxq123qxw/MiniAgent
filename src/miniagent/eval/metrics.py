"""Item 级分数：L1a / L1b、word/sent/emo/poem、``pass@τ``、``strict_pass``（方案 §6.1–§6.3）。

口径说明（**必须写清楚，否则会被误用**）
----------------------------------------
* **语料级**（与 P1 可比的数字）由 :mod:`miniagent.eval.p1_adapter` 转调 P1 的
  ``score_task1`` / ``score_task2`` 算出，见 :mod:`miniagent.eval.score`。
* **item 级**（本模块）只用于阈值成功率与配对 bootstrap。**句级 BLEU 的均值 ≠
  语料级 BLEU**：brevity penalty 与 n-gram 统计口径不同，两者不可互换、也不能互相
  校验。语料级分数才是与 P1 可比的数字。
* item 级 BLEU 用 sacreBLEU 的**句级** BLEU（``tokenize='zh'``、``effective_order=True``），
  与 P1 语料级 BLEU（``effective_order=False``）刻意不同。
* item 级 BERTScore 与 P1 用**同一个** ``BERTScorer`` 实例（``lang='zh'``、
  ``rescale_with_baseline=False``），并且词/句分两次批量计算，与 P1 的调用方式一致。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from . import p1_adapter

__all__ = [
    "ANSWER_FORMAT_RE",
    "Task1ItemScore",
    "Task2ItemScore",
    "sentence_bleu_zh",
    "sentence_bleu_signature",
    "bertscore_f1_per_item",
    "check_l1a_task1",
    "check_l1b_task1",
    "check_l1a_task2",
    "check_l1b_task2",
    "score_task1_items",
    "score_task2_items",
    "aggregate_task1_items",
    "aggregate_task2_items",
    "TAUS",
]

#: τ 网格。**已按用户裁决（决策 3）加密**：原 {0.4,0.5,0.6} 中有两个值落在
#: ``poem_item`` 双峰之间的空隙（实测 0.264–0.569 无样本），导致 ``pass@0.40 = pass@0.50 = pass@0.55``
#: 三者相同且等于 ``emo_acc``——对词句质量零信息量。
TAUS: tuple[float, ...] = (0.4, 0.5, 0.55, 0.6, 0.65, 0.7)
PRIMARY_TAU = 0.5

#: **主效应量（决策 3）**：5 个预注册主比较一律用**连续指标**的配对 bootstrap 差值
#: （``mean_poem_item`` / ``mean_word_item`` / ``mean_sent_item``）；
#: ``success@τ`` 降为辅助，并新增**问题级**成功率（分母是词/句题目数，不是诗数）。
PRIMARY_EFFECT_SIZES: tuple[str, ...] = ("mean_poem_item", "mean_word_item", "mean_sent_item")
QUESTION_LEVEL_TAU = 0.4

#: task2 ``flag=1`` 时 answer 必须形如 ``<典故名>：<释义>``（兼容半角冒号）。
ANSWER_FORMAT_RE = re.compile(r"^[^：:]{1,20}[：:]")

_LETTERS = ("A", "B", "C", "D")

#: ``strict_pass`` 的分量阈值（方案 §6.3）。
STRICT_WORD_MIN = 0.4
STRICT_SENT_MIN = 0.4


# ------------------------------------------------------------------ BLEU


_BLEU_SENTENCE = None


def _sentence_bleu() -> Any:
    """sacreBLEU 句级 BLEU 实例（``tokenize='zh'`` + ``effective_order=True``）。"""
    global _BLEU_SENTENCE
    if _BLEU_SENTENCE is None:
        from sacrebleu.metrics import BLEU

        _BLEU_SENTENCE = BLEU(tokenize="zh", effective_order=True)
    return _BLEU_SENTENCE


def sentence_bleu_zh(pred: str, gold: str) -> float:
    """句级 sacreBLEU（0–1）。

    与 P1 的**语料级** BLEU 刻意不同口径：这里用 ``effective_order=True``，
    因此短句不会因为凑不齐 4-gram 而被 brevity penalty 归零。
    """
    pred = str(pred or "")
    gold = str(gold or "")
    if not pred.strip() or not gold.strip():
        return 0.0
    result = _sentence_bleu().sentence_score(pred, [gold])
    return round(float(result.score) / 100.0, 6)


def sentence_bleu_signature() -> str:
    """句级 BLEU 的签名（与语料级签名不同，便于在产物里区分口径）。"""
    return str(_sentence_bleu().get_signature())


def bertscore_f1_per_item(
    pairs: Sequence[tuple[str, str]],
    *,
    device: str = "cpu",
    batch_size: int = 64,
) -> list[float]:
    """逐条 BERTScore F1（0–1），用 P1 自己的 scorer 实例。"""
    if not pairs:
        return []
    scorer = p1_adapter.p1_bertscorer(device=device, rescale=False, batch_size=batch_size)
    _, _, f1 = scorer.score([p for p, _ in pairs], [r for _, r in pairs])
    return [float(x) for x in f1]


# ------------------------------------------------------------------ L1a / L1b


def check_l1a_task1(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    """L1a（官方口径）：直接用 P1 的 ``validate_task1_record``。

    P1 的校验器**允许额外键**，只要求必需键齐全且非空。
    """
    return p1_adapter.p1_validate_task1_record(record, item)


def check_l1b_task1(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    """L1b（P2 严格）：键集合与 ``qa_words``/``qa_sents`` **完全一致**。

    追加要求：
    - ``ans_qa_words`` / ``ans_qa_sents`` 的键集合与题目**完全相同**（不多不少）；
    - 每个值都是非空字符串；
    - ``choose_id`` 去掉首尾空白后必须**恰好**是 ``A``/``B``/``C``/``D``（大小写敏感，
      与官方提交格式一致；L1a 允许大小写不敏感）。
    """
    problems: list[str] = []

    for field_name, item_key in (("ans_qa_words", "qa_words"), ("ans_qa_sents", "qa_sents")):
        values = record.get(field_name)
        if not isinstance(values, dict):
            problems.append(f"{field_name} 不是对象")
            continue
        expected = {str(x) for x in (item.get(item_key) or [])}
        actual = {str(x) for x in values.keys()}
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing:
            problems.append(f"{field_name} 缺少键: {missing}")
        if extra:
            problems.append(f"{field_name} 多余键: {extra}")
        for key in sorted(expected & actual):
            value = next((v for k, v in values.items() if str(k) == key), None)
            if not isinstance(value, str):
                problems.append(f"{field_name}[{key}] 不是字符串")
            elif not value.strip():
                problems.append(f"{field_name}[{key}] 为空")

    choose = record.get("choose_id")
    if not isinstance(choose, str) or choose.strip() not in _LETTERS:
        problems.append(f"choose_id 非法: {choose!r}")

    return (not problems), problems


def check_l1a_task2(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    """L1a（官方口径）：P1 的 ``validate_task2_record``。"""
    return p1_adapter.p1_validate_task2_record(record, item)


def check_l1b_task2(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    """L1b（P2 严格）的 task2 部分。

    - ``flag`` 必须是 **int** 0/1（不接受 ``True`` / ``1.0`` / ``"1"``）；
    - ``flag=0 ⇒ answer == ""``（恰好空串）；
    - ``flag=1 ⇒ answer`` 匹配 ``^[^：:]{1,20}[：:]``（典故名 + 冒号）。
    """
    problems: list[str] = []

    flag = record.get("flag")
    if isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
        problems.append(f"flag 非法: {flag!r}")

    answer = record.get("answer")
    if not isinstance(answer, str):
        problems.append("answer 不是字符串")
        answer = ""

    if flag == 0 and answer != "":
        problems.append("flag=0 但 answer 非空")
    if flag == 1 and not ANSWER_FORMAT_RE.match(answer):
        problems.append(f"flag=1 但 answer 不符合 '<典故名>：<释义>' 格式: {answer!r}")

    return (not problems), problems


# ------------------------------------------------------------------ item 分数


@dataclass
class Task1ItemScore:
    """一首诗的 item 级分数。"""

    idx: int
    word_item: float
    sent_item: float
    emo_item: float
    poem_item: float
    l1a: bool
    l1b: bool
    l1a_problems: list[str] = field(default_factory=list)
    l1b_problems: list[str] = field(default_factory=list)
    #: **问题级**分数（每首诗的每个词/每句各一个），用于问题级成功率（决策 3）。
    word_scores: list[float] = field(default_factory=list)
    sent_scores: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "word_item": round(self.word_item, 6),
            "sent_item": round(self.sent_item, 6),
            "emo_item": self.emo_item,
            "poem_item": round(self.poem_item, 6),
            "l1a": self.l1a,
            "l1b": self.l1b,
            "l1a_problems": self.l1a_problems,
            "l1b_problems": self.l1b_problems,
            "word_scores": [round(x, 6) for x in self.word_scores],
            "sent_scores": [round(x, 6) for x in self.sent_scores],
        }


@dataclass
class Task2ItemScore:
    """一条 task2 记录的 item 级分数。"""

    idx: int
    flag_item: float
    l1a: bool
    l1b: bool
    l1a_problems: list[str] = field(default_factory=list)
    l1b_problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "flag_item": self.flag_item,
            "l1a": self.l1a,
            "l1b": self.l1b,
            "l1a_problems": self.l1a_problems,
            "l1b_problems": self.l1b_problems,
        }


def _mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def score_task1_items(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    *,
    device: str = "cpu",
    batch_size: int = 64,
) -> list[Task1ItemScore]:
    """逐首（poem）算 item 级分数。

    ``gold_records`` 需带 ``idx`` / ``qa_words`` / ``qa_sents`` /
    ``ans_qa_words`` / ``ans_qa_sents`` / ``choose_id``。
    """
    by_idx = {p.get("idx"): p for p in predictions}

    # 先把所有 (pred, gold) 文本对收集起来，词/句各做一次 BERTScore 批量计算，
    # 与 P1 的调用方式（词一批、句一批）保持一致。
    word_pairs: list[tuple[str, str]] = []
    word_slots: list[tuple[int, str]] = []
    sent_pairs: list[tuple[str, str]] = []
    sent_slots: list[tuple[int, str]] = []
    per_poem: list[dict[str, Any]] = []

    for gold in gold_records:
        idx = gold.get("idx")
        pred = by_idx.get(idx)
        if pred is None:
            continue
        slot = len(per_poem)
        pw = pred.get("ans_qa_words") or {}
        ps = pred.get("ans_qa_sents") or {}
        gold_words = gold.get("ans_qa_words") or {}
        gold_sents = gold.get("ans_qa_sents") or {}

        for word, ref in gold_words.items():
            word_pairs.append((str(pw.get(word, "")), str(ref)))
            word_slots.append((slot, str(word)))
        for sent, ref in gold_sents.items():
            sent_pairs.append((str(ps.get(sent, "")), str(ref)))
            sent_slots.append((slot, str(sent)))

        gold_letter = str(gold.get("choose_id", "")).strip().upper()
        pred_letter = str(pred.get("choose_id", "")).strip().upper()
        emo_item = 1.0 if (pred_letter and pred_letter == gold_letter) else 0.0

        l1a_ok, l1a_problems = check_l1a_task1(pred, gold)
        l1b_ok, l1b_problems = check_l1b_task1(pred, gold)

        per_poem.append(
            {
                "idx": idx,
                "gold": gold,
                "pred": pred,
                "emo_item": emo_item,
                "l1a": l1a_ok,
                "l1a_problems": l1a_problems,
                "l1b": l1b_ok,
                "l1b_problems": l1b_problems,
                "word_scores": [],
                "sent_scores": [],
            }
        )

    word_f1 = bertscore_f1_per_item(word_pairs, device=device, batch_size=batch_size)
    for (slot, _key), (pred_text, gold_text), f1 in zip(word_slots, word_pairs, word_f1):
        bleu = sentence_bleu_zh(pred_text, gold_text)
        per_poem[slot]["word_scores"].append((bleu + f1) / 2.0)

    sent_f1 = bertscore_f1_per_item(sent_pairs, device=device, batch_size=batch_size)
    for (slot, _key), (pred_text, gold_text), f1 in zip(sent_slots, sent_pairs, sent_f1):
        bleu = sentence_bleu_zh(pred_text, gold_text)
        per_poem[slot]["sent_scores"].append((bleu + f1) / 2.0)

    items: list[Task1ItemScore] = []
    for entry in per_poem:
        word_item = _mean(entry["word_scores"])
        sent_item = _mean(entry["sent_scores"])
        emo_item = entry["emo_item"]
        items.append(
            Task1ItemScore(
                idx=entry["idx"],
                word_item=word_item,
                sent_item=sent_item,
                emo_item=emo_item,
                poem_item=(word_item + sent_item + emo_item) / 3.0,
                l1a=entry["l1a"],
                l1b=entry["l1b"],
                l1a_problems=entry["l1a_problems"],
                l1b_problems=entry["l1b_problems"],
                word_scores=list(entry["word_scores"]),
                sent_scores=list(entry["sent_scores"]),
            )
        )
    return items


def score_task2_items(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
) -> list[Task2ItemScore]:
    """逐条（item）算 task2 的 item 级分数（flag 判对与否）。"""
    by_idx = {p.get("idx"): p for p in predictions}
    items: list[Task2ItemScore] = []
    for gold in gold_records:
        idx = gold.get("idx")
        pred = by_idx.get(idx)
        if pred is None:
            continue
        gflag = int(gold.get("flag", 0))
        pflag = pred.get("flag")
        pflag = int(pflag) if pflag in (0, 1) else -1
        l1a_ok, l1a_problems = check_l1a_task2(pred, gold)
        l1b_ok, l1b_problems = check_l1b_task2(pred, gold)
        items.append(
            Task2ItemScore(
                idx=idx,
                flag_item=1.0 if gflag == pflag else 0.0,
                l1a=l1a_ok,
                l1b=l1b_ok,
                l1a_problems=l1a_problems,
                l1b_problems=l1b_problems,
            )
        )
    return items


# ------------------------------------------------------------------ 聚合


def _pass_at(items: Iterable[Any], tau: float, l1_key: str, score_key: str) -> float:
    rows = list(items)
    if not rows:
        return 0.0
    hits = sum(1 for it in rows if getattr(it, l1_key) and getattr(it, score_key) >= tau)
    return round(hits / len(rows), 6)


def aggregate_task1_items(
    items: list[Task1ItemScore],
    taus: Sequence[float] = TAUS,
) -> dict[str, Any]:
    """task1 的汇总。

    **主效应量是连续指标**（``mean_poem_item`` / ``mean_word_item`` / ``mean_sent_item``，
    见 :data:`PRIMARY_EFFECT_SIZES`）；``success@τ`` 只是辅助——因为 ``emo_item ∈ {0,1}``
    占 ``poem_item`` 的 1/3 权重，分布双峰，τ≤0.55 时 ``success@τ`` 等于 ``emo_acc`` 的重编码。

    另给**问题级**成功率 ``word_success_at_0.4`` / ``sent_success_at_0.4``：
    分母是**词/句题目数**（p1dev 为 76/43），不是诗数——这才是对「词句质量」敏感的指标。
    """
    n = len(items)
    out: dict[str, Any] = {
        "n_items": n,
        "tau_primary": PRIMARY_TAU,
        "primary_effect_sizes": list(PRIMARY_EFFECT_SIZES),
        "format_success": round(sum(1 for it in items if it.l1a) / n, 6) if n else 0.0,
        "format_success_l1b": round(sum(1 for it in items if it.l1b) / n, 6) if n else 0.0,
        "mean_word_item": round(_mean([it.word_item for it in items]), 6),
        "mean_sent_item": round(_mean([it.sent_item for it in items]), 6),
        "mean_emo_item": round(_mean([it.emo_item for it in items]), 6),
        "mean_poem_item": round(_mean([it.poem_item for it in items]), 6),
    }

    # ---------------- 问题级成功率（分母 = 题目数）----------------
    word_scores = [s for it in items for s in it.word_scores]
    sent_scores = [s for it in items for s in it.sent_scores]
    out["n_word_questions"] = len(word_scores)
    out["n_sent_questions"] = len(sent_scores)
    out["word_success_at_0.4"] = (
        round(sum(1 for s in word_scores if s >= QUESTION_LEVEL_TAU) / len(word_scores), 6)
        if word_scores
        else 0.0
    )
    out["sent_success_at_0.4"] = (
        round(sum(1 for s in sent_scores if s >= QUESTION_LEVEL_TAU) / len(sent_scores), 6)
        if sent_scores
        else 0.0
    )
    out["emo_success"] = out["mean_emo_item"]

    for tau in taus:
        # 规范名是 success@τ（避免与 pass@k 的 best-of-k 混淆，B0N 正是 best-of-N 基线）；
        # pass_at_* 作为兼容别名保留，值相同。
        key = f"success_at_{tau}"
        out[key] = _pass_at(items, tau, "l1a", "poem_item")
        out[f"{key}_l1b"] = _pass_at(items, tau, "l1b", "poem_item")
        # 兼容别名（值相同），避免与既有报告/测试断裂
        out[f"pass_at_{tau}"] = out[key]
        out[f"pass_at_{tau}_l1b"] = out[f"{key}_l1b"]

    def _strict(l1_key: str) -> float:
        if not n:
            return 0.0
        hits = sum(
            1
            for it in items
            if getattr(it, l1_key)
            and it.word_item >= STRICT_WORD_MIN
            and it.sent_item >= STRICT_SENT_MIN
            and it.emo_item == 1.0
        )
        return round(hits / n, 6)

    out["strict_pass"] = _strict("l1a")
    out["strict_pass_l1b"] = _strict("l1b")
    return out


def aggregate_task2_items(items: list[Task2ItemScore]) -> dict[str, Any]:
    """task2 的成功率汇总。"""
    n = len(items)
    return {
        "n_items": n,
        "format_success": round(sum(1 for it in items if it.l1a) / n, 6) if n else 0.0,
        "format_success_l1b": round(sum(1 for it in items if it.l1b) / n, 6) if n else 0.0,
        "flag_accuracy": round(_mean([it.flag_item for it in items]), 6),
    }
