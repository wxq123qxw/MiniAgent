"""内置工具的注册入口（方案 §7.5 的工具清单）。

**权限 / 超时 / 幂等**全部对齐 ``configs/toolsets/*.json`` 的 ``tool_catalog`` ——
那里是唯一真源，本模块只是把它变成可执行的注册。

工具清单（主轨）：

======================  ==========  ============  ========  ==========================
工具                    permission  side_effects  幂等      说明
======================  ==========  ============  ========  ==========================
``poem_structure``      solver      none          是       纯规则结构分析
``notes_write``         solver      none          否       草稿本写入
``notes_read``          solver      none          是       草稿本读回（默认关闭）
``selfcheck``           solver      none          是       确定性自检
``emotion_check``       solver      none          是       情感选项校验
``submit_answer``       solver      none          否       **终端工具**（schema 级校验）
``budget_probe``        solver      none          是       预算快照（默认关闭）
``allusion_hints``      solver      read          是       task2 典故线索（prompt 模式默认）
``validate_task1_output``  verifier  none          是       仅 verifier 可见
``validate_task2_output``  verifier  none          是       仅 verifier 可见
``write_submission``    finalizer   write         否       沙箱内写文件（不进模型 tools）
``lexicon_lookup``      solver      read          是       **flagged 消融**（默认关闭）
``kb_search``           solver      read          是       **flagged 消融**（违反禁止 RAG）
``experience_search``   solver      read          是       **flagged 消融**（P3 钩子）
======================  ==========  ============  ========  ==========================

**可见性**由 toolset 决定（``openai_specs(role=...)``），本模块注册全部工具；
模型实际能看到的只有 toolset 里列出来的那几个。
"""
from __future__ import annotations

from typing import Any, Iterable

from miniagent.tools.registry import ToolRegistry

from .allusion_hints import allusion_hints
from .budget_probe import budget_probe
from .corpus_search import corpus_search
from .emotion_check import emotion_check
from .kb_search import experience_search, kb_search
from .lexicon_lookup import lexicon_lookup
from .lexicon_public import lexicon_public
from .memory_search import memory_search
from .notes import notes_read, notes_write
from .poem_structure import poem_structure
from .selfcheck import selfcheck
from .submit_answer import (
    SubmitAnswerTask1Args,
    SubmitAnswerTask2Args,
    load_submit_answer_schema,
    submit_answer_task1,
    submit_answer_task2,
    submit_answer_strict_body,
)
from .validate_output import validate_task1_output, validate_task2_output
from .write_submission import write_submission

__all__ = [
    "register_builtin_tools",
    "ALL_TOOL_NAMES",
    "TASK_TOOLS",
]

#: 本模块注册的全部工具名。
ALL_TOOL_NAMES: tuple[str, ...] = (
    "poem_structure",
    "notes_write",
    "notes_read",
    "selfcheck",
    "emotion_check",
    "submit_answer",
    "budget_probe",
    "allusion_hints",
    "validate_task1_output",
    "validate_task2_output",
    "write_submission",
    "lexicon_lookup",
    "kb_search",
    "experience_search",
    "corpus_search",
    "lexicon_public",
    "memory_search",
)

#: 每个 task 需要的终端工具实现与参数模型。
TASK_TOOLS: dict[str, Any] = {"task1": submit_answer_task1, "task2": submit_answer_task2}
TASK_ARG_MODELS: dict[str, Any] = {"task1": SubmitAnswerTask1Args, "task2": SubmitAnswerTask2Args}


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    task: str = "task1",
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
) -> ToolRegistry:
    """把内置工具注册进 ``registry``，返回同一个 registry。

    参数
    ----
    task:
        ``"task1"`` / ``"task2"`` —— 决定 ``submit_answer`` 用哪一份 schema
        （``configs/schemas/submit_answer_taskN.*.json``）。
    include / exclude:
        可选的工具名白名单 / 黑名单（默认全注册；可见性由 toolset 决定）。
    """
    key = str(task or "task1").strip().lower()
    if key not in TASK_TOOLS:
        raise ValueError(f"task 必须是 {sorted(TASK_TOOLS)} 之一：{task!r}")

    allowed = set(ALL_TOOL_NAMES) if include is None else {str(x) for x in include}
    if exclude:
        allowed -= {str(x) for x in exclude}

    def want(name: str) -> bool:
        return name in allowed

    if want("poem_structure"):
        registry.tool(
            name="poem_structure",
            desc="分析诗句结构：按标点分子句、统计字数、取末字韵脚、判相邻句等长对仗。纯规则，无外部知识。",
            timeout=10.0,
            idempotent=True,
            side_effects="none",
            permission="solver",
            example={"content": "独在异乡为异客，每逢佳节倍思亲。"},
        )(poem_structure)

    if want("notes_write"):
        registry.tool(
            name="notes_write",
            desc="把草稿写进草稿本（plan 计划 / draft 草稿 / issues 问题），不进对话历史。",
            timeout=10.0,
            idempotent=False,
            side_effects="none",
            permission="solver",
            example={"section": "draft", "content": "先拆子句，再逐句给释义"},
        )(notes_write)

    if want("notes_read"):
        registry.tool(
            name="notes_read",
            desc="读回草稿本某个分区的内容（plan / draft / issues）。",
            timeout=10.0,
            idempotent=True,
            side_effects="none",
            permission="solver",
            example={"section": "draft"},
        )(notes_read)

    if want("selfcheck"):
        registry.tool(
            name="selfcheck",
            desc="确定性自检：是否复述问题、含拒答词、长度越界、带编号标签、标点异常。kind=word/sent/emotion/allusion。",
            timeout=10.0,
            idempotent=True,
            side_effects="none",
            permission="solver",
            example={"kind": "word", "question": "佳节", "answer": "美好的节日，这里指重阳节。"},
        )(selfcheck)

    if want("emotion_check"):
        registry.tool(
            name="emotion_check",
            desc="校验情感选项：所选字母必须是 A/B/C/D 之一，且四个选项文本非空。",
            timeout=10.0,
            idempotent=True,
            side_effects="none",
            permission="solver",
            example={"options": {"A": "思乡", "B": "怀念", "C": "热闹", "D": "惜别"}, "answer_letter": "A"},
        )(emotion_check)

    if want("submit_answer"):
        # 终端工具的 schema **原样**来自 configs/schemas/（§20.4），不改写、不裁剪。
        llm_body = load_submit_answer_schema(key, strict=False)
        strict_body = submit_answer_strict_body(key)
        registry.tool(
            name="submit_answer",
            desc=str(llm_body.get("description") or ""),
            timeout=10.0,
            idempotent=False,
            side_effects="none",
            permission="solver",
            arg_model=TASK_ARG_MODELS[key],
            llm_schema=llm_body,
            strict_schema=strict_body,
        )(TASK_TOOLS[key])

    if want("budget_probe"):
        registry.tool(
            name="budget_probe",
            desc="查当前预算余量（剩余 LLM 调用 / 工具调用 / token / 费用 / 用时），用于自我节制。",
            timeout=10.0,
            idempotent=True,
            side_effects="none",
            permission="solver",
        )(budget_probe)

    if want("allusion_hints"):
        registry.tool(
            name="allusion_hints",
            desc="典故线索：prompt 模式是空操作（线索已内嵌进 prompt）；tool 模式查静态触发词表（消融臂）。",
            timeout=10.0,
            idempotent=True,
            side_effects="read",
            permission="solver",
            example={"mode": "tool", "term": "欲得周郎顾，时时误拂弦。"},
        )(allusion_hints)

    if want("validate_task1_output"):
        registry.tool(
            name="validate_task1_output",
            desc="校验一条 task1 提交记录（整体 + 跨段一致性）。仅 verifier 可见。",
            timeout=10.0,
            idempotent=True,
            side_effects="none",
            permission="verifier",
            example={"item_json": "{}", "record_json": "{}"},
        )(validate_task1_output)

    if want("validate_task2_output"):
        registry.tool(
            name="validate_task2_output",
            desc="校验一条 task2 提交记录（flag/answer 一致性 + 「典故名：」前缀）。仅 verifier 可见。",
            timeout=10.0,
            idempotent=True,
            side_effects="none",
            permission="verifier",
            example={"item_json": "{}", "record_json": "{}"},
        )(validate_task2_output)

    if want("write_submission"):
        registry.tool(
            name="write_submission",
            desc="把提交内容写进沙箱内的文件（路径必须在沙箱目录内）。仅 finalizer 使用，不进模型工具列表。",
            timeout=30.0,
            idempotent=False,
            side_effects="write",
            permission="finalizer",
            example={"path": "submit.json", "payload": "[]"},
        )(write_submission)

    if want("lexicon_lookup"):
        registry.tool(
            name="lexicon_lookup",
            desc="查训练集静态词典（字词→释义）。flagged 消融：fold 指定排除的折做交叉拟合，fold=-1 为全量（有泄漏）。",
            timeout=10.0,
            idempotent=True,
            side_effects="read",
            permission="solver",
            example={"word": "佳节", "fold": 0},
        )(lexicon_lookup)

    if want("kb_search"):
        registry.tool(
            name="kb_search",
            desc="BM25 检索训练集与 few-shot 语料。flagged 消融：违反官方禁止 RAG，不作为竞赛提交。",
            timeout=20.0,
            idempotent=True,
            side_effects="read",
            permission="solver",
            example={"query": "重阳 思乡", "top_k": 3},
        )(kb_search)

    if want("experience_search"):
        registry.tool(
            name="experience_search",
            desc="检索历史失败经验（JSONL）。flagged 消融（P3 钩子），不建向量库。",
            timeout=20.0,
            idempotent=True,
            side_effects="read",
            permission="solver",
            example={"query": "choose_id 非法", "top_k": 3},
        )(experience_search)

    # ---- 阶段 3b 的新臂专用工具（**只在对应臂的专属 toolset 里可见**）----
    if want("corpus_search"):
        registry.tool(
            name="corpus_search",
            desc=(
                "在公开诗歌语料里做 BM25 检索（语料只含诗题/作者/正文，不含任何答案）。"
                "flagged 消融：违反官方禁止 RAG，不作为竞赛提交。"
            ),
            timeout=20.0,
            idempotent=True,
            side_effects="read",
            permission="solver",
            example={"query": "重阳 思乡", "top_k": 3},
        )(corpus_search)

    if want("lexicon_public"):
        registry.tool(
            name="lexicon_public",
            desc=(
                "查通用公开文言词表（常用字词的通用释义）。词表是人工整理的通用词表，"
                "不含训练集/评测集派生内容，不含情感标签池。"
            ),
            timeout=10.0,
            idempotent=True,
            side_effects="read",
            permission="solver",
            example={"word": "之"},
        )(lexicon_public)

    if want("memory_search"):
        registry.tool(
            name="memory_search",
            desc=(
                "在经验记忆库里做近邻检索（记忆内容是流程/格式规则，不含诗歌内容知识）。"
                "flagged 消融：副轨专属；向量为 hashing 近似，非语义向量。"
            ),
            timeout=20.0,
            idempotent=True,
            side_effects="read",
            permission="solver",
            example={"query": "输出格式 长度带", "top_k": 3},
        )(memory_search)

    return registry
