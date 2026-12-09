"""``submit_answer``：**终端工具**（方案 §7.5 / §20.4）。

职责边界（§7.6 的两层校验不重叠）：

- ``submit_answer`` 只做**该段自身的 schema 级校验**：键集合与本题 ``qa_words`` /
  ``qa_sents`` 完全一致、释义非空、情感字母合法、task2 的 ``flag`` 与 ``answer`` 一致性
  以及「典故名：」前缀规则；
- 合并后的**整体校验 / 跨段一致性**交给 Verifier（``validate_task1_output`` /
  ``validate_task2_output``）。

``accepted=false`` 时 ``violations`` 会作为 tool 消息内容回灌让模型继续修；
``accepted=true`` 时 AgentLoop 立即以 ``ok`` 终止（§7.6 step 3）。

**schema 来源**：四份 schema（task1/task2 × llm/strict）**原样**从
``configs/schemas/`` 加载并逐字节提供给模型；本模块不改写、不裁剪。
strict 形态下「问句→释义」映射是 ``[{key,value}]`` 数组，由两框架共用的归一化器
（``miniagent.tools.schema.normalize_key_value_pairs``）转回 dict 再校验。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from miniagent.segments import ALLUSION_PREFIX_RE, LETTERS, validate_segment
from miniagent.tools.registry import PROJECT_ROOT
from miniagent.tools.schema import normalize_key_value_pairs

__all__ = [
    "PROJECT_ROOT",
    "SCHEMA_DIR",
    "SUBMIT_ANSWER_SCHEMA_FILES",
    "ALLUSION_PREFIX_RE",
    "load_submit_answer_schema",
    "submit_answer_task1",
    "submit_answer_task2",
]

#: 终端工具的 schema 目录（唯一真源，§20.4）。
SCHEMA_DIR = PROJECT_ROOT / "configs" / "schemas"

#: 四份 schema 文件（键：``{task}.{形态}``）。
SUBMIT_ANSWER_SCHEMA_FILES: dict[str, str] = {
    "task1.llm": "submit_answer_task1.llm.json",
    "task1.strict": "submit_answer_task1.strict.json",
    "task2.llm": "submit_answer_task2.llm.json",
    "task2.strict": "submit_answer_task2.strict.json",
}

#: 「典故名：」前缀与情感字母：从 :mod:`miniagent.segments`（段内校验唯一真源）再导出，
#: 本模块不再自带副本，避免与 ``agents/`` 兜底路径的规则漂移。
__all__ += ["LETTERS", "validate_segment"]


# ------------------------------------------------------------------ schema 加载


def load_submit_answer_schema(task: str, strict: bool) -> dict[str, Any]:
    """**原样**加载 ``configs/schemas/submit_answer_{task}.{llm|strict}.json``。

    - ``strict=False`` → 返回的是 function 体（``name`` / ``description`` / ``parameters``），
      与 ``submit_answer_taskN.llm.json`` 的内容逐字节一致；
    - ``strict=True`` → 返回的是 ``{"type": "function", "function": {...}}`` 整块，
      与 ``submit_answer_taskN.strict.json`` 逐字节一致。
    """
    key = f"{task}.{'strict' if strict else 'llm'}"
    filename = SUBMIT_ANSWER_SCHEMA_FILES.get(key)
    if filename is None:
        raise KeyError(f"没有 {key} 对应的 schema 文件")
    raw = (SCHEMA_DIR / filename).read_text(encoding="utf-8")
    obj = json.loads(raw)
    if strict:
        return obj
    return obj


def submit_answer_strict_body(task: str) -> dict[str, Any]:
    """strict 形态的 function 体（``strict:true`` 那一份文件的 ``function`` 块）。"""
    obj = load_submit_answer_schema(task, strict=True)
    return obj["function"]


# ------------------------------------------------------------------ 参数模型


class SubmitAnswerTask1Args(BaseModel):
    """task1 终端工具的参数（与 ``submit_answer_task1.llm.json`` 的字段一致）。

    映射字段同时接受 dict（LLM-facing 形态）与 ``[{key,value}]`` 数组（strict 形态）。
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    idx: int = Field(description="题目编号")
    ans_qa_words: dict[str, str] | list[dict[str, str]] = Field(
        description="字词问句→释义；键必须与本题 qa_words 逐字一致"
    )
    ans_qa_sents: dict[str, str] | list[dict[str, str]] = Field(
        description="诗句问句→释义；键必须与本题 qa_sents 逐字一致"
    )
    choose_id: str = Field(description="情感选项字母")


class SubmitAnswerTask2Args(BaseModel):
    """task2 终端工具的参数（与 ``submit_answer_task2.llm.json`` 的字段一致）。"""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    idx: int = Field(description="题目编号")
    flag: int = Field(description="该句是否含典故")
    answer: str = Field(description="典故释义；flag=1 时以「典故名：」开头，flag=0 时为空串")


# ------------------------------------------------------------------ 校验


def _ctx_item(ctx: Any) -> dict[str, Any]:
    """从 ToolContext 取题面问句（模型无法自己提供，必须来自 harness）。"""
    return {
        "qa_words": list(getattr(ctx, "qa_words", []) or []),
        "qa_sents": list(getattr(ctx, "qa_sents", []) or []),
    }


def submit_answer_task1(
    idx: int,
    ans_qa_words: dict[str, str] | list[dict[str, str]],
    ans_qa_sents: dict[str, str] | list[dict[str, str]],
    choose_id: str,
    *,
    ctx: Any = None,
) -> dict[str, Any]:
    """task1 终端工具：段内 schema 级校验后返回 ``{accepted, violations}``。

    规则与 ``agents`` 的纯文本 JSON 兜底路径**共用**
    :func:`miniagent.segments.validate_segment`（唯一真源）；校验范围按 ``ctx.role``
    限定到本段（§7.8 每段独立提交），其余段只查类型与非空。
    """
    record = {
        "idx": idx,
        "ans_qa_words": normalize_key_value_pairs(ans_qa_words),
        "ans_qa_sents": normalize_key_value_pairs(ans_qa_sents),
        "choose_id": choose_id,
    }
    violations = validate_segment(
        record,
        role=str(getattr(ctx, "role", "") or ""),
        item=_ctx_item(ctx),
        task_kind="task1",
    )
    return {"accepted": not violations, "violations": violations}


def submit_answer_task2(
    idx: int,
    flag: int,
    answer: str,
    *,
    ctx: Any = None,
) -> dict[str, Any]:
    """task2 终端工具：段内 schema 级校验后返回 ``{accepted, violations}``。"""
    violations = validate_segment(
        {"idx": idx, "flag": flag, "answer": answer},
        role=str(getattr(ctx, "role", "") or "solver_task2"),
        task_kind="task2",
    )
    return {"accepted": not violations, "violations": violations}
