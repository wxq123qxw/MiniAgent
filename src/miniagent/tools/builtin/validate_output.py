"""``validate_task1_output`` / ``validate_task2_output``：**仅 verifier 可见**（方案 §7.5）。

为什么不给 solver 看：避免模型自我打分（自评会自己给自己放水）。verifier 侧跑的是
「合并后的整体校验 + 跨段一致性」，与终端工具 ``submit_answer`` 的「该段自身 schema 级
校验」**职责不重叠**（§7.6）。

P1 校验器（``vendor/p1/src/common.py`` 的 ``validate_task1_record`` /
``validate_task2_record``）**直接 import，不复制**。

**为什么不走 ``miniagent.eval.p1_adapter``**：harness 契约的 ``gold_import_guard`` 要求
「agent 侧 import 图禁止出现 miniagent.eval」——``tools/`` 是 agent 侧。因此这里
**按文件位置安全加载** P1 的 ``common.py``：import 期间把它的模块级 ``mkdir``
重定向到临时目录（否则会在 ``vendor/p1/`` 下留下四个空目录，破坏「vendor 逐字节
未改」），加载后再校验模块确实来自 ``vendor/p1/src``。手法与
``miniagent.agents.loop._p1_common`` 完全一致。

P2 追加的规则：

- task1：键集合与问句集合**完全一致**（P1 只报「缺少」，P2 补「多出」）；情感字母
  必须对得上本题选项（ER14）。
- task2：``flag=0 ⇒ answer 为空串``；``flag=1 ⇒ answer`` 以「典故名：」开头（ER07）。

返回 ``{ok, violations, coverage}``。
"""
from __future__ import annotations

import contextlib
import importlib
import json
import re
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

from miniagent.tools.registry import PROJECT_ROOT
from miniagent.vendor_guard import vendor_import_guard

__all__ = [
    "validate_task1_output",
    "validate_task2_output",
    "ALLUSION_PREFIX_RE",
    "LETTERS",
    "p1_common",
]

#: P1 的源码目录（只读）。
_VENDOR_P1_SRC = PROJECT_ROOT / "vendor" / "p1" / "src"

_P1_MODULES: dict[str, ModuleType] = {}

#: 「典故名：」前缀（ER07）。
ALLUSION_PREFIX_RE = re.compile(r"^[^：:]{1,20}[：:]")

#: 情感选项字母。
LETTERS = ("A", "B", "C", "D")


def _load_json(raw: str, label: str) -> tuple[dict[str, Any] | None, list[str]]:
    """解析 JSON 文本；失败返回一条 violation。"""
    if raw is None or not str(raw).strip():
        return None, [f"{label} 为空"]
    try:
        obj = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return None, [f"{label} 不是合法 JSON：{type(exc).__name__}: {exc}"]
    if not isinstance(obj, dict):
        return None, [f"{label} 不是 JSON 对象"]
    return obj, []


@contextlib.contextmanager
def _redirect_vendor_mkdir() -> Iterator[None]:
    """import P1 ``common.py`` 期间把副作用关进笼子（mkdir 重定向 + 禁写 ``.pyc``）。

    实现已下沉到 :mod:`miniagent.vendor_guard`（四个加载点共用同一份护栏）；
    本函数只保留名字，避免改动调用点。
    """
    with vendor_import_guard():
        yield


def p1_common() -> ModuleType:
    """按文件位置安全加载 P1 的 ``common.py``（只读其校验器）。"""
    if "common" in _P1_MODULES:
        return _P1_MODULES["common"]

    src = str(_VENDOR_P1_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)

    cached = sys.modules.get("common")
    if cached is not None:
        file = getattr(cached, "__file__", None)
        if not file or Path(file).resolve().parent != _VENDOR_P1_SRC.resolve():
            # 同名模块来自别处（例如别的包也叫 common）——不能拿它当 P1 用。
            del sys.modules["common"]

    with _redirect_vendor_mkdir():
        module = importlib.import_module("common")

    _P1_MODULES["common"] = module
    return module


def _p1_validators():
    """取 P1 的两个校验器（import，不复制）。"""
    common = p1_common()
    return common.validate_task1_record, common.validate_task2_record


def _coverage_task1(item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    qa_words = [str(x) for x in (item.get("qa_words") or [])]
    qa_sents = [str(x) for x in (item.get("qa_sents") or [])]
    words = record.get("ans_qa_words") or {}
    sents = record.get("ans_qa_sents") or {}
    if not isinstance(words, dict):
        words = {}
    if not isinstance(sents, dict):
        sents = {}

    def answered(keys: list[str], mapping: dict[str, Any]) -> int:
        return sum(1 for key in keys if str(mapping.get(key, "") or "").strip())

    n_words = len(qa_words)
    n_sents = len(qa_sents)
    got_words = answered(qa_words, words)
    got_sents = answered(qa_sents, sents)
    return {
        "n_words": n_words,
        "n_answered_words": got_words,
        "word_coverage": round(got_words / n_words, 4) if n_words else None,
        "n_sents": n_sents,
        "n_answered_sents": got_sents,
        "sent_coverage": round(got_sents / n_sents, 4) if n_sents else None,
        "n_keys_words": len(words),
        "n_keys_sents": len(sents),
        "n_extra_words": len(set(words) - set(qa_words)),
        "n_extra_sents": len(set(sents) - set(qa_sents)),
    }


def validate_task1_output(item_json: str, record_json: str) -> dict[str, Any]:
    """校验一条 task1 记录（整体 + 跨段），返回 ``{ok, violations, coverage}``。"""
    item, violations = _load_json(item_json, "item_json")
    record, more = _load_json(record_json, "record_json")
    violations += more
    if item is None or record is None:
        return {"ok": False, "violations": violations, "coverage": {}}

    p1_task1, _ = _p1_validators()
    ok, problems = p1_task1(record, item)
    violations += list(problems)

    # ---- P2 追加：键集合必须完全一致 ----
    qa_words = {str(x) for x in (item.get("qa_words") or [])}
    qa_sents = {str(x) for x in (item.get("qa_sents") or [])}
    words = record.get("ans_qa_words")
    sents = record.get("ans_qa_sents")
    if isinstance(words, dict):
        for extra in sorted(set(words) - qa_words):
            violations.append(f"多出词条（本题没有这个问句）：{extra}")
    if isinstance(sents, dict):
        for extra in sorted(set(sents) - qa_sents):
            violations.append(f"多出句条（本题没有这个问句）：{extra}")

    # ---- P2 追加：情感字母要对得上本题选项（ER14） ----
    choose = record.get("choose_id")
    options = item.get("choose")
    if isinstance(options, dict) and options:
        letters = {str(k).strip().upper() for k in options}
        if str(choose or "").strip().upper() not in letters:
            violations.append(f"choose_id {choose!r} 不在本题选项 {sorted(letters)} 里")

    return {
        "ok": not violations,
        "violations": violations,
        "coverage": _coverage_task1(item, record),
    }


def validate_task2_output(item_json: str, record_json: str) -> dict[str, Any]:
    """校验一条 task2 记录（整体 + 跨段），返回 ``{ok, violations, coverage}``。"""
    item, violations = _load_json(item_json, "item_json")
    record, more = _load_json(record_json, "record_json")
    violations += more
    if item is None or record is None:
        return {"ok": False, "violations": violations, "coverage": {}}

    _, p1_task2 = _p1_validators()
    ok, problems = p1_task2(record, item)
    violations += list(problems)

    flag = record.get("flag")
    answer = record.get("answer")
    if flag == 0 and isinstance(answer, str) and answer != "":
        violations.append("flag=0 但 answer 非空")
    if flag == 1 and isinstance(answer, str) and not ALLUSION_PREFIX_RE.match(answer):
        violations.append("flag=1 但 answer 未以「典故名：」开头")

    coverage = {
        "n_items": 1,
        "flag": flag,
        "has_answer": bool(isinstance(answer, str) and answer.strip()),
        "answer_chars": len(answer) if isinstance(answer, str) else 0,
    }
    return {"ok": not violations, "violations": violations, "coverage": coverage}
