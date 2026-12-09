"""``selfcheck``：确定性自检（方案 §7.5 / §20.3 的 ER01–ER13）。

**不调模型、不查知识**：全部是规则判定，命中经验规则表里的格式/流程约束：

===========  ==========================================================
ER01/ER02    字词 15–40 字 / 诗句 20–60 字
ER03/ER05    情感只输出一个字母（A/B/C/D）
ER04         不得复述问题原文
ER06         释义非空、不是纯标点
ER08         禁止拒答词
ER09         不得以「1.」「（1）」「答：」等编号/标签开头
ER10         1–2 句连续中文，不用列表/分点/Markdown
ER12         无连续标点、结尾无悬空标点
ER13         键集合与问句集合完全一致（由 ``submit_answer`` 负责）
===========  ==========================================================

``kind="allusion"`` 是 task2 侧的变体：校验 ``answer`` 是否以「典故名：」开头、
是否只解释了句中实际出现的典故（§7.5 task2 专用表）。

返回 ``{ok, issues: [...], hints: [...]}``。
"""
from __future__ import annotations

import re
from typing import Any, Literal

__all__ = ["SELFCHECK_KINDS", "REFUSAL_WORDS", "selfcheck"]

#: ``selfcheck`` 支持的子句类型。
SELFCHECK_KINDS = ("word", "sent", "emotion", "allusion")

#: 拒答词（ER08）。
REFUSAL_WORDS: tuple[str, ...] = (
    "无法确定",
    "不能确定",
    "不确定",
    "未知",
    "不详",
    "无从得知",
    "无法判断",
    "无法回答",
    "不能回答",
    "没有答案",
    "以上都不是",
    "抱歉",
    "查不到",
)

#: 长度区间（ER01 / ER02）：``kind`` → (下限, 上限)；``None`` 表示不限。
LENGTH_BANDS: dict[str, tuple[int, int] | None] = {
    "word": (15, 40),
    "sent": (20, 60),
    "emotion": None,
    "allusion": None,
}

#: 编号 / 标签前缀（ER09）。
_PREFIX_RE = re.compile(
    r"^\s*(?:\d+[.、,，)）]|[（(]\d+[)）]|[一二三四五六七八九十]+[、.]"
    r"|答[:：]|答案[:：]|释义[:：]|解释[:：]|译文[:：]|词语\s*\d*[:：]|句子\s*\d*[:：])"
)

#: 连续标点（ER12）。
_CONSEC_PUNCT_RE = re.compile(r"[，。；、！？!?,.:：]{2,}")

#: 结尾悬空标点（ER12）。
_DANGLING_PUNCT_RE = re.compile(r"[，、；：,;:]$")

#: Markdown / 列表标记（ER10）。
_MARKDOWN_RE = re.compile(r"```|\*\*|^[-*•]\s|^\d+[.、]\s", re.MULTILINE)

#: 「典故名：」前缀（ER07）：名称 1–20 字 + 半角或全角冒号。
_ALLUSION_PREFIX_RE = re.compile(r"^[^：:]{1,20}[：:]")


def selfcheck(
    kind: Literal["word", "sent", "emotion", "allusion"],
    question: str,
    answer: str,
    *,
    ctx: Any = None,
) -> dict[str, Any]:
    """确定性自检：返回 ``{ok, issues, hints}``。"""
    issues: list[str] = []
    hints: list[str] = []

    def add(issue: str, hint: str) -> None:
        issues.append(issue)
        hints.append(hint)

    q = (question or "").strip()
    a = (answer or "").strip()
    kind = str(kind or "").strip()

    # ---- ER06：非空且非纯标点 ----
    if not a:
        add("释义为空", "必须给出具体释义，不能留空")
        return {"ok": False, "issues": issues, "hints": hints}
    if not re.search(r"[\w一-鿿]", a):
        add("释义只有标点", "释义必须包含实词")
        return {"ok": False, "issues": issues, "hints": hints}

    # ---- ER03 / ER05：情感只输出一个字母 ----
    if kind == "emotion":
        if len(a) != 1 or a.upper() not in ("A", "B", "C", "D"):
            add(
                f"情感答案不是单个选项字母：{a!r}",
                "情感题只输出 A/B/C/D 中的一个字母，不要写选项文本或解释",
            )
        return {"ok": not issues, "issues": issues, "hints": hints}

    # ---- ER08：拒答词 ----
    for word in REFUSAL_WORDS:
        if word in a:
            add(f"含拒答词「{word}」", "禁止拒答，请直接给出你的最佳解读")
            break

    # ---- ER04：不得复述问题原文 ----
    if q:
        if a == q:
            add("答案与问题原文完全相同", "必须给出释义，不能照抄问题")
        else:
            q_chars = set(q)
            overlap = len(q_chars & set(a)) / len(q_chars) if q_chars else 0.0
            if len(a) <= 1.2 * len(q) and overlap >= 0.8:
                add("疑似复述问题原文", "释义必须提供新的解释信息，不能换词重复问题")

    # ---- ER01 / ER02：长度区间 ----
    band = LENGTH_BANDS.get(kind)
    if band is not None:
        low, high = band
        if len(a) < low:
            add(f"释义过短（{len(a)} 字，要求 {low}–{high} 字）", f"把释义补到 {low}–{high} 字")
        elif len(a) > high:
            add(f"释义过长（{len(a)} 字，要求 {low}–{high} 字）", f"把释义压缩到 {low}–{high} 字")

    # ---- ER09：编号 / 标签前缀 ----
    if _PREFIX_RE.match(a):
        add("以编号或标签开头", "直接写释义正文，不要以「1.」「（1）」「答：」等开头")

    # ---- ER10：列表 / Markdown ----
    if _MARKDOWN_RE.search(a):
        add("含列表或 Markdown 标记", "写成 1–2 句连续中文，不要用列表、分点或 Markdown")

    # ---- ER12：标点 ----
    if _CONSEC_PUNCT_RE.search(a):
        add("含连续标点", "删掉重复的标点")
    if _DANGLING_PUNCT_RE.search(a):
        add("结尾有悬空标点", "结尾不要留逗号、顿号或冒号")

    # ---- task2：典故前缀（ER07）+ 只解释句中出现的典故 ----
    if kind == "allusion":
        if not _ALLUSION_PREFIX_RE.match(a):
            add(
                "answer 未以「典故名：」开头",
                "必须写成「典故名：释义」的形式，名称 1–20 字",
            )
        else:
            name = re.split(r"[：:]", a, maxsplit=1)[0].strip()
            question_text = q or ""
            if question_text and name and name not in question_text:
                add(
                    f"只解释了句中未出现的典故「{name}」",
                    "只解释问句里实际出现的典故",
                )

    return {"ok": not issues, "issues": issues, "hints": hints}
