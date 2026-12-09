"""段内校验的唯一真源（方案 §7.5 / §7.6 第 3–4 步 / §7.8）。

**为什么需要这个模块**

``tools/builtin/submit_answer.py``（工具侧：``accepted=false`` → violations 回灌）与
``agents/loop.py``（纯文本 JSON 兜底路径）原本各自带一份段内规则副本。副本一旦漂移，
同一条记录在两条路径上的判定就会不一致，而这两条路径恰好是「模型有没有调终端工具」
的分叉——漂移会直接变成成功率口径的偏差。方案禁止 ``tools/`` import ``agents/``，
因此把规则下沉到本模块，两边都只 import 它。

本模块只依赖标准库，不 import 任何 ``miniagent.*``，不会引入新的循环依赖。

**按角色限定段（关键）**

``submit_answer`` 的 arg schema 与 ``configs/schemas/*.json`` 四份文件都是「整条记录」
（``idx`` / ``ans_qa_words`` / ``ans_qa_sents`` / ``choose_id`` 全部必填），但 §7.8 的
拓扑是**每段独立提交**（solver_words / solver_sents / solver_emotion 各交自己那段）。
如果按整条记录做「键集合必须与题面一致」的强校验，solver_words 会因为没填句条与情感
而被反复判违规，直到 ``validator_exhausted``。因此：

- 角色拥有的那一段：键集合必须与题面完全一致 + 释义非空（缺键/多键都算违规）；
  题面问句**未知**（harness 没注入）时按 **fail-closed** 报违规，绝不静默放行错键；
- 其余段：**完全不校验**。schema 逼模型交出的占位值（空释义、幻觉字母）注定被 assembler 丢弃，
  判本角色违规只会把它一路送进 ``validator_exhausted``；
- 角色不在 :data:`ROLE_SECTIONS` 里（整条记录一次性提交的角色）：三段全部强校验。

.. note::
   ``tools/builtin/validate_output.py``（verifier 侧）与 ``selfcheck.py`` 各自还有一份
   「典故名：」正则副本，它们不在 submit / 兜底这条判定链上，本模块不接管。
"""
from __future__ import annotations

import re
from typing import Any

#: 情感选项字母。
LETTERS = ("A", "B", "C", "D")

#: 角色 → 该角色拥有的段（方案 §7.8 的拓扑）。
ROLE_SECTIONS: dict[str, str] = {
    "solver_words": "ans_qa_words",
    "solver_sents": "ans_qa_sents",
    "solver_emotion": "choose_id",
    "solver_task2": "flag",
}

#: 「典故名：」前缀（ER07）：名称 1–20 字 + 半角或全角冒号。
ALLUSION_PREFIX_RE = re.compile(r"^[^：:]{1,20}[：:]")

_FIELD_LABEL = {"ans_qa_words": "词条", "ans_qa_sents": "句条"}
_FIELD_QUESTION_KEY = {"ans_qa_words": "qa_words", "ans_qa_sents": "qa_sents"}


def _expected_keys(item: dict[str, Any], field: str) -> list[str] | None:
    """题面对应字段的问句列表；未知时返回 None（无法做键集合校验）。"""
    raw = item.get(_FIELD_QUESTION_KEY[field])
    if isinstance(raw, dict):
        return [str(k) for k in raw.keys()]
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]
    return None


def _check_mapping(
    mapping: dict[str, Any], expected: list[str], label: str
) -> list[str]:
    """键集合必须与问句集合**完全一致**，且释义非空。

    ``expected`` 必须是**已知**的问句列表（空列表 = 本题没有这类问句，此时任何键都算「多出」）。
    题面缺失（未知）由调用方 fail-closed 处理，**不在这里静默跳过**——静默跳过会让
    「模型交了错键」和「模型交对了」得到同一个 ``accepted=true``，且不留任何诊断痕迹。
    """
    violations: list[str] = []
    for key, value in mapping.items():
        if not str(value or "").strip():
            violations.append(f"{label}释义为空：{key}")
    got, want = set(mapping.keys()), set(expected)
    for missing in sorted(want - got):
        violations.append(f"缺少{label}：{missing}")
    for extra in sorted(got - want):
        violations.append(f"多出{label}（本题没有这个问句）：{extra}")
    return violations


def _validate_task1(
    record: dict[str, Any], *, role: str, item: dict[str, Any]
) -> list[str]:
    violations: list[str] = []
    section = ROLE_SECTIONS.get(role)
    owned = (
        {section}
        if section in ("ans_qa_words", "ans_qa_sents", "choose_id")
        else {"ans_qa_words", "ans_qa_sents", "choose_id"}
    )

    for field in ("ans_qa_words", "ans_qa_sents"):
        if field not in owned:
            # 非本段：内容由 assembler 丢弃，这里**完全不校验**（含类型与非空）。
            continue
        label = _FIELD_LABEL[field]
        value = record.get(field)
        if value is None:
            violations.append(f"本段必须提交 {field}（对象）。")
            continue
        if not isinstance(value, dict):
            violations.append(f"{field} 必须是对象（dict），实际是 {type(value).__name__}。")
            continue
        expected = _expected_keys(item, field)
        if expected is None:
            violations.append(
                f"题面缺少 {_FIELD_QUESTION_KEY[field]}，无法校验{label}键集合"
                "（harness 注入缺失；按 fail-closed 处理，避免静默放行错键）。"
            )
            continue
        violations.extend(_check_mapping(value, expected, label))

    if "choose_id" in owned:
        choose = record.get("choose_id")
        letter = str(choose or "").strip().upper()
        if letter not in LETTERS:
            violations.append(f"choose_id 非法：{choose!r}（必须是 A/B/C/D）")
    return violations


def _validate_task2(record: dict[str, Any]) -> list[str]:
    violations: list[str] = []
    flag = record.get("flag")
    answer = record.get("answer", "")

    if flag is None:
        violations.append("缺少 flag 字段（整数 0 或 1）。")
    elif isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
        violations.append(f"flag 非法：{flag!r}（必须是 0 或 1）")

    if answer is None:
        answer = ""
    if not isinstance(answer, str):
        violations.append(f"answer 必须是字符串，实际是 {type(answer).__name__}。")
        return violations
    if flag == 0 and answer != "":
        violations.append("flag=0 时 answer 必须为空串")
    if flag == 1 and not ALLUSION_PREFIX_RE.match(answer):
        violations.append("flag=1 时 answer 必须以「典故名：」开头（典故名 1–20 字 + 冒号）")
    return violations


def validate_segment(
    record: Any,
    *,
    role: str = "",
    item: dict[str, Any] | None = None,
    task_kind: str = "task1",
    check_idx: bool = False,
) -> list[str]:
    """段内 schema 级校验；返回 violations（空列表 = 通过）。

    Args:
        record: 候选答案对象（``submit_answer`` 的参数，或兜底路径解析出的 JSON）。
        role: 角色名，决定「本段必须提交哪个字段」。空串/未知角色 = 整条记录强校验。
        item: 题面（提供 ``idx`` / ``qa_words`` / ``qa_sents``）。
        task_kind: ``task1`` 或 ``task2``。
        check_idx: 是否核对 ``record.idx`` 与题面一致（兜底路径用；工具侧不核对）。
    """
    if not isinstance(record, dict):
        return ["答案必须是 JSON 对象（dict）。"]

    item = item if isinstance(item, dict) else {}
    violations: list[str] = []

    if check_idx and "idx" in item:
        if "idx" not in record:
            violations.append(f"缺少 idx 字段（应为 {item['idx']!r}）。")
        elif str(record["idx"]) != str(item["idx"]):
            violations.append(
                f"idx 与题目不一致：得到 {record['idx']!r}，应为 {item['idx']!r}。"
            )

    if task_kind == "task2" or role == "solver_task2":
        violations.extend(_validate_task2(record))
    else:
        violations.extend(_validate_task1(record, role=role, item=item))
    return violations
