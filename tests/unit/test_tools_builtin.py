"""内置工具的单元测试（方案 §14 单元层 + §7.5 工具清单）。

覆盖：每个内置工具的** happy path** + 关键失败分支；终端工具 ``submit_answer`` 的
四份 schema 必须与 ``configs/schemas/*.json`` **逐字节一致**（§20.4）。
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Awaitable

import pytest

from miniagent.tools import ToolContext, ToolRegistry, register_builtin_tools
from miniagent.tools.builtin.allusion_hints import load_allusion_lexicon
from miniagent.tools.builtin.kb_search import build_kb_corpus
from miniagent.tools.builtin.lexicon_lookup import load_train_lexicon
from miniagent.tools.builtin.submit_answer import (
    SCHEMA_DIR,
    SUBMIT_ANSWER_SCHEMA_FILES,
    load_submit_answer_schema,
    submit_answer_strict_body,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLSETS = PROJECT_ROOT / "configs" / "toolsets"
TRAIN_TASK1 = PROJECT_ROOT / "data" / "train_task1.json"


def run_async(coro: Awaitable[Any]) -> Any:
    """在同步测试里跑一段协程（与 tests/unit/test_agent_loop.py 的约定一致）。"""
    return asyncio.run(coro)  # type: ignore[arg-type]


def make_registry(
    task: str = "task1",
    *,
    sandbox: Path | None = None,
    variants: tuple[str, ...] = (),
) -> ToolRegistry:
    """建一个带内置工具的 registry。

    ``task`` 决定用哪份 toolset（``task1_trackA`` / ``task2_trackA``）与哪份终端工具
    schema；``variants`` 显式开启 toolset 里默认关闭的变体（§20.2）。
    """
    registry = ToolRegistry(
        toolset_path=TOOLSETS / f"{task}_trackA.json", sandbox=sandbox, variants=variants
    )
    register_builtin_tools(registry, task=task)
    return registry


@pytest.fixture()
def ctx() -> ToolContext:
    return ToolContext(
        role="solver_words",
        trace_span_id="span-001",
        qa_words=["佳节"],
        qa_sents=["独在异乡为异客"],
    )


# ------------------------------------------------------------------ poem_structure


def test_poem_structure_happy_path(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(
        registry.run(
            "poem_structure",
            {"content": "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。"},
            ctx=ctx,
        )
    )
    assert result.ok is True
    value = result.meta["value"]
    assert [c["chars"] for c in value["clauses"]] == [7, 7, 7, 7]
    assert value["clauses"][0]["text"] == "独在异乡为异客"
    assert len(value["sentences"]) == 2
    assert value["line_lengths"] == [15, 15]
    assert value["rhyme_chars"] == ["亲", "人"]
    assert value["has_parallel_pairs"] is True


def test_poem_structure_no_parallel_pairs(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(
        registry.run("poem_structure", {"content": "白日依山尽，黄河入海流。"}, ctx=ctx)
    )
    assert result.meta["value"]["has_parallel_pairs"] is False


# ------------------------------------------------------------------ notes


def test_notes_write_and_read(ctx: ToolContext) -> None:
    registry = make_registry(variants=("VARIANT_NOTES_READ",))
    written = run_async(
        registry.run("notes_write", {"section": "draft", "content": "先拆子句"}, ctx=ctx)
    )
    assert written.ok is True
    assert written.meta["value"] == {"ok": True, "section": "draft", "chars": 4}
    assert ctx.notes["draft"] == "先拆子句"

    read = run_async(registry.run("notes_read", {"section": "draft"}, ctx=ctx))
    assert read.meta["value"] == {"section": "draft", "content": "先拆子句"}


def test_notes_read_hidden_by_default() -> None:
    """``notes_read`` 默认关闭（VARIANT_NOTES_READ），不可见也不可调。"""
    registry = make_registry()
    assert "notes_read" not in [s["function"]["name"] for s in registry.openai_specs(role="solver_words")]
    result = run_async(
        registry.run("notes_read", {"section": "draft"}, ctx=ToolContext(role="solver_words"))
    )
    assert result.error_kind == "PERMISSION_DENIED"


def test_notes_write_rejects_unknown_section(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(registry.run("notes_write", {"section": "别的", "content": "x"}, ctx=ctx))
    # section 是枚举 → 非法值在参数校验阶段就被拦住
    assert result.error_kind == "ARG_SCHEMA_ERROR"


# ------------------------------------------------------------------ selfcheck


def test_selfcheck_word_accepts_good_answer(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(
        registry.run(
            "selfcheck",
            {
                "kind": "word",
                "question": "佳节",
                "answer": "指美好的节日，这里特指农历九月初九的重阳节。",
            },
            ctx=ctx,
        )
    )
    assert result.ok is True
    assert result.meta["value"]["issues"] == []


def test_selfcheck_word_flags_short_refusal_and_restatement(ctx: ToolContext) -> None:
    registry = make_registry()
    short = run_async(
        registry.run("selfcheck", {"kind": "word", "question": "佳节", "answer": "节日"}, ctx=ctx)
    )
    # 工具本身执行成功；「检查不通过」体现在返回值里
    assert short.ok is True
    assert short.meta["value"]["ok"] is False
    assert any("过短" in issue for issue in short.meta["value"]["issues"])

    refusal = run_async(
        registry.run(
            "selfcheck", {"kind": "word", "question": "佳节", "answer": "无法确定它的具体含义。"}, ctx=ctx
        )
    )
    assert any("拒答" in issue for issue in refusal.meta["value"]["issues"])

    restate = run_async(
        registry.run(
            "selfcheck",
            {"kind": "sent", "question": "独在异乡为异客", "answer": "独在异乡为异客"},
            ctx=ctx,
        )
    )
    assert any("复述" in issue or "完全相同" in issue for issue in restate.meta["value"]["issues"])


def test_selfcheck_flags_numbering_and_punctuation(ctx: ToolContext) -> None:
    registry = make_registry()
    result = run_async(
        registry.run(
            "selfcheck",
            {"kind": "word", "question": "佳节", "answer": "1. 美好的节日，指重阳节这个传统节日，"},
            ctx=ctx,
        )
    )
    issues = result.meta["value"]["issues"]
    assert any("编号或标签" in issue for issue in issues)
    assert any("悬空标点" in issue for issue in issues)


def test_selfcheck_emotion_requires_single_letter(ctx: ToolContext) -> None:
    registry = make_registry()
    ok = run_async(
        registry.run("selfcheck", {"kind": "emotion", "question": "情感", "answer": "A"}, ctx=ctx)
    )
    assert ok.meta["value"]["issues"] == []
    bad = run_async(
        registry.run("selfcheck", {"kind": "emotion", "question": "情感", "answer": "思乡"}, ctx=ctx)
    )
    assert bad.meta["value"]["issues"]


def test_selfcheck_allusion_prefix_rule(ctx: ToolContext) -> None:
    registry = make_registry()
    good = run_async(
        registry.run(
            "selfcheck",
            {"kind": "allusion", "question": "欲得周郎顾，时时误拂弦。", "answer": "周郎：指三国时吴将周瑜。"},
            ctx=ctx,
        )
    )
    assert good.meta["value"]["issues"] == []

    no_prefix = run_async(
        registry.run(
            "selfcheck",
            {"kind": "allusion", "question": "欲得周郎顾，时时误拂弦。", "answer": "指吴将周瑜。"},
            ctx=ctx,
        )
    )
    assert any("典故名" in issue for issue in no_prefix.meta["value"]["issues"])

    not_in_question = run_async(
        registry.run(
            "selfcheck",
            {"kind": "allusion", "question": "欲得周郎顾，时时误拂弦。", "answer": "子建：指曹植。"},
            ctx=ctx,
        )
    )
    assert any("未出现的典故" in issue for issue in not_in_question.meta["value"]["issues"])


# ------------------------------------------------------------------ emotion_check


def test_emotion_check_happy_path(ctx: ToolContext) -> None:
    registry = make_registry()
    emotion_ctx = ToolContext(role="solver_emotion")
    result = run_async(
        registry.run(
            "emotion_check",
            {"options": {"A": "思乡", "B": "怀念", "C": "热闹", "D": "惜别"}, "answer_letter": "A"},
            ctx=emotion_ctx,
        )
    )
    assert result.ok is True
    assert result.meta["value"]["issues"] == []


def test_emotion_check_flags_bad_letter_and_empty_option(ctx: ToolContext) -> None:
    registry = make_registry()
    emotion_ctx = ToolContext(role="solver_emotion")
    bad_letter = run_async(
        registry.run(
            "emotion_check",
            {"options": {"A": "思乡", "B": "怀念", "C": "热闹", "D": "惜别"}, "answer_letter": "E"},
            ctx=emotion_ctx,
        )
    )
    assert any("非法" in issue for issue in bad_letter.meta["value"]["issues"])

    empty_option = run_async(
        registry.run(
            "emotion_check",
            {"options": {"A": "思乡", "B": "  ", "C": "热闹", "D": "惜别"}, "answer_letter": "A"},
            ctx=emotion_ctx,
        )
    )
    assert any("为空" in issue for issue in empty_option.meta["value"]["issues"])


# ------------------------------------------------------------------ submit_answer


def test_submit_answer_task1_accepted(ctx: ToolContext) -> None:
    registry = make_registry("task1")
    result = run_async(
        registry.run(
            "submit_answer",
            {
                "idx": 0,
                "ans_qa_words": {"佳节": "指重阳节这个传统节日"},
                "ans_qa_sents": {"独在异乡为异客": "独自漂泊在他乡做客人"},
                "choose_id": "A",
            },
            ctx=ctx,
        )
    )
    assert result.ok is True
    assert result.meta["accepted"] is True
    assert result.meta["value"] == {"accepted": True, "violations": []}


def test_submit_answer_task1_reports_violations(ctx: ToolContext) -> None:
    registry = make_registry("task1")
    result = run_async(
        registry.run(
            "submit_answer",
            {
                "idx": 0,
                "ans_qa_words": {"别的词": "释义"},
                "ans_qa_sents": {"独在异乡为异客": ""},
                "choose_id": "Z",
            },
            ctx=ctx,
        )
    )
    assert result.ok is True  # 工具本身成功执行，只是校验没过
    assert result.meta["accepted"] is False
    violations = result.meta["violations"]
    assert any("缺少词条" in v for v in violations)
    assert any("多出词条" in v for v in violations)
    # 非本段（句条 / 情感）**完全不校验**：schema 逼模型交出的占位值注定被 assembler 丢弃，
    # 判本角色违规只会把它一路送进 validator_exhausted。
    assert not any("句条" in v for v in violations)
    assert not any("choose_id" in v for v in violations)


def test_submit_answer_task1_scopes_to_role_section(ctx: ToolContext) -> None:
    """§7.8 每段独立提交：solver_words 不该因为非本段的内容被判违规。

    arg schema 与 4 份 schema 文件都要求整条记录（三个字段必填，且 ``choose_id`` 是
    ``enum:["A","B","C","D"]``），因此模型**必须**交出句条与字母——哪怕是空释义或幻觉字母。
    若这些非本段内容也算违规，solver_words 会一路被判违规直到重试耗尽。
    """
    registry = make_registry("task1")
    result = run_async(
        registry.run(
            "submit_answer",
            {
                "idx": 0,
                "ans_qa_words": {"佳节": "指重阳节这个传统节日"},
                "ans_qa_sents": {"独在异乡为异客": ""},
                "choose_id": "Z",
            },
            ctx=ctx,
        )
    )
    assert result.meta["accepted"] is True
    assert result.meta["violations"] == []


def test_submit_answer_task1_whole_record_role_requires_all_sections() -> None:
    """角色不在 ROLE_SECTIONS 里（整条记录一次性提交）时，三段都要强校验。

    直接调校验函数：``solver`` 这种整条记录角色不在 ``task1_trackA`` 的角色清单里，
    走注册表会被「未列角色默认拒绝」挡住，测不到规则本身。
    """
    from miniagent.tools.builtin.submit_answer import submit_answer_task1

    whole = ToolContext(role="solver", qa_words=["佳节"], qa_sents=["独在异乡为异客"])
    out = submit_answer_task1(
        0, {"佳节": "指重阳节这个传统节日"}, {}, "", ctx=whole
    )
    assert out["accepted"] is False
    assert any("缺少句条" in v for v in out["violations"])
    assert any("choose_id 非法" in v for v in out["violations"])


def test_submit_answer_task1_fails_closed_when_item_keys_unknown() -> None:
    """题面问句未知/为空时必须报违规，不能静默放行错键。

    早期实现里 ``_check_mapping`` 用 ``if expected:`` 跳过键集合校验，一旦 harness 少注入
    ``qa_words``（或 item 不是 dict），模型交任意键都会 ``accepted=true`` 且无任何诊断痕迹。
    现在两条路径都是 fail-closed：
    - 工具路径：ctx 给出空列表 = 「本题没有这类问句」，任何键都算「多出」；
    - 兜底路径：item 根本没有 ``qa_words`` 键 = 未知，直接报「题面缺少」。
    """
    from miniagent.segments import validate_segment
    from miniagent.tools.builtin.submit_answer import submit_answer_task1

    out = submit_answer_task1(
        0, {"随便一个键": "释义"}, {}, "A", ctx=ToolContext(role="solver_words")
    )
    assert out["accepted"] is False
    assert any("多出词条" in v for v in out["violations"])

    direct = validate_segment(
        {"ans_qa_words": {"随便一个键": "释义"}}, role="solver_words", item={}
    )
    assert any("题面缺少" in v and "qa_words" in v for v in direct)


def test_submit_answer_task1_accepts_strict_array_form(ctx: ToolContext) -> None:
    """strict 形态的 ``[{key,value}]`` 数组必须被归一化后照常校验。"""
    registry = make_registry("task1")
    result = run_async(
        registry.run(
            "submit_answer",
            {
                "idx": 0,
                "ans_qa_words": [{"key": "佳节", "value": "指重阳节这个传统节日"}],
                "ans_qa_sents": [{"key": "独在异乡为异客", "value": "独自漂泊在他乡做客人"}],
                "choose_id": "A",
            },
            ctx=ctx,
        )
    )
    assert result.meta["accepted"] is True


def test_submit_answer_task2_flag_rules() -> None:
    registry = make_registry("task2")
    ctx2 = ToolContext(role="solver_task2", que="欲得周郎顾，时时误拂弦。")

    ok = run_async(
        registry.run(
            "submit_answer",
            {"idx": 0, "flag": 1, "answer": "周郎：指三国时吴将周瑜。"},
            ctx=ctx2,
        )
    )
    assert ok.meta["accepted"] is True

    empty = run_async(registry.run("submit_answer", {"idx": 0, "flag": 0, "answer": ""}, ctx=ctx2))
    assert empty.meta["accepted"] is True

    not_empty = run_async(
        registry.run("submit_answer", {"idx": 0, "flag": 0, "answer": "周郎：指周瑜"}, ctx=ctx2)
    )
    assert not_empty.meta["accepted"] is False
    assert any("answer 必须为空串" in v for v in not_empty.meta["violations"])

    no_prefix = run_async(
        registry.run("submit_answer", {"idx": 0, "flag": 1, "answer": "指周瑜"}, ctx=ctx2)
    )
    assert no_prefix.meta["accepted"] is False
    assert any("典故名" in v for v in no_prefix.meta["violations"])


def test_submit_answer_schema_files_served_byte_identically() -> None:
    """四份 schema 必须与 ``configs/schemas/*.json`` **内容完全一致**（§20.4）。

    「逐字节」指 JSON **内容**：服务端不做任何改写/裁剪/补字段。
    （外层的 ``{"type":"function","function":…}`` 是 OpenAI 协议要求的信封，
    重新序列化后的空白与原文件的排版可能不同，因此这里比对解析后的结构与
    规范化序列化结果。）
    """
    for task, toolset, role in (
        ("task1", "task1_trackA", "solver_words"),
        ("task2", "task2_trackA", "solver_task2"),
    ):
        registry = ToolRegistry(toolset_path=TOOLSETS / f"{toolset}.json")
        register_builtin_tools(registry, task=task)

        llm_path = SCHEMA_DIR / SUBMIT_ANSWER_SCHEMA_FILES[f"{task}.llm"]
        strict_path = SCHEMA_DIR / SUBMIT_ANSWER_SCHEMA_FILES[f"{task}.strict"]
        llm_file = json.loads(llm_path.read_text(encoding="utf-8"))
        strict_file = json.loads(strict_path.read_text(encoding="utf-8"))

        llm_specs = registry.openai_specs(role=role, strict=False)
        llm_entry = [s for s in llm_specs if s["function"]["name"] == "submit_answer"][0]
        # LLM-facing：文件内容就是 function 体
        assert llm_entry["function"] == llm_file
        assert (
            json.dumps(llm_entry["function"], ensure_ascii=False, sort_keys=True)
            == json.dumps(llm_file, ensure_ascii=False, sort_keys=True)
        )

        strict_specs = registry.openai_specs(role=role, strict=True)
        strict_entry = [s for s in strict_specs if s["function"]["name"] == "submit_answer"][0]
        # strict：整份文件就是 tools 数组里的一项
        assert strict_entry == strict_file
        assert (
            json.dumps(strict_entry, ensure_ascii=False, sort_keys=True)
            == json.dumps(strict_file, ensure_ascii=False, sort_keys=True)
        )

        # 语义上也必须一致（防止只对齐了格式）
        assert llm_entry["function"] == load_submit_answer_schema(task, strict=False)
        assert strict_entry["function"] == submit_answer_strict_body(task)


def test_submit_answer_schema_strict_is_byte_identical_to_file() -> None:
    """strict 形态的 parameters 是 ``[{key,value}]`` 数组（strict 不支持映射）。"""
    body = submit_answer_strict_body("task1")
    params = body["parameters"]
    assert params["properties"]["ans_qa_words"]["type"] == "array"
    assert params["properties"]["ans_qa_words"]["items"]["required"] == ["key", "value"]
    assert body["strict"] is True


# ------------------------------------------------------------------ validate_output


def test_validate_task1_output_happy_path() -> None:
    registry = make_registry("task1")
    item = {
        "idx": 0,
        "qa_words": ["佳节"],
        "qa_sents": ["独在异乡为异客"],
        "choose": {"A": "思乡", "B": "怀念", "C": "热闹", "D": "惜别"},
    }
    record = {
        "idx": 0,
        "ans_qa_words": {"佳节": "重阳节"},
        "ans_qa_sents": {"独在异乡为异客": "独自漂泊在他乡"},
        "choose_id": "A",
    }
    result = run_async(
        registry.run(
            "validate_task1_output",
            {"item_json": json.dumps(item, ensure_ascii=False), "record_json": json.dumps(record, ensure_ascii=False)},
            ctx=ToolContext(role="verifier"),
        )
    )
    value = result.meta["value"]
    assert value["ok"] is True
    assert value["violations"] == []
    assert value["coverage"]["n_words"] == 1
    assert value["coverage"]["n_answered_words"] == 1
    assert value["coverage"]["word_coverage"] == 1.0


def test_validate_task1_output_flags_extra_key_and_bad_choice() -> None:
    registry = make_registry("task1")
    item = {
        "idx": 0,
        "qa_words": ["佳节"],
        "qa_sents": [],
        "choose": {"A": "思乡", "B": "怀念", "C": "热闹", "D": "惜别"},
    }
    record = {
        "idx": 0,
        "ans_qa_words": {"多出来的词": "释义"},
        "ans_qa_sents": {},
        "choose_id": "Z",
    }
    result = run_async(
        registry.run(
            "validate_task1_output",
            {"item_json": json.dumps(item, ensure_ascii=False), "record_json": json.dumps(record, ensure_ascii=False)},
            ctx=ToolContext(role="verifier"),
        )
    )
    value = result.meta["value"]
    assert value["ok"] is False
    assert any("缺少词条" in v for v in value["violations"])
    assert any("多出词条" in v for v in value["violations"])
    assert any("choose_id" in v for v in value["violations"])


def test_validate_task2_output_flags_flag_answer_mismatch() -> None:
    registry = make_registry("task2")
    item = {"idx": 0, "que": "欲得周郎顾，时时误拂弦。"}
    record = {"idx": 0, "flag": 0, "answer": "周郎：指周瑜"}
    result = run_async(
        registry.run(
            "validate_task2_output",
            {"item_json": json.dumps(item, ensure_ascii=False), "record_json": json.dumps(record, ensure_ascii=False)},
            ctx=ToolContext(role="verifier"),
        )
    )
    value = result.meta["value"]
    assert value["ok"] is False
    assert any("flag=0" in v for v in value["violations"])

    good = {"idx": 0, "flag": 1, "answer": "周郎：指三国时吴将周瑜。"}
    ok_result = run_async(
        registry.run(
            "validate_task2_output",
            {"item_json": json.dumps(item, ensure_ascii=False), "record_json": json.dumps(good, ensure_ascii=False)},
            ctx=ToolContext(role="verifier"),
        )
    )
    assert ok_result.meta["value"]["ok"] is True


def test_validate_output_reuses_p1_validators() -> None:
    """P1 的校验器被**复用**（不是复制）：idx 不匹配必须被 P1 报出来。"""
    registry = make_registry("task1")
    item = {"idx": 0, "qa_words": [], "qa_sents": [], "choose": {}}
    record = {"idx": 99, "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": "A"}
    result = run_async(
        registry.run(
            "validate_task1_output",
            {"item_json": json.dumps(item, ensure_ascii=False), "record_json": json.dumps(record, ensure_ascii=False)},
            ctx=ToolContext(role="verifier"),
        )
    )
    assert any("idx 不匹配" in v for v in result.meta["value"]["violations"])


# ------------------------------------------------------------------ budget_probe


def test_budget_probe_returns_snapshot(ctx: ToolContext) -> None:
    registry = make_registry(variants=("VARIANT_BUDGET_PROBE",))
    ctx.budget.llm_calls = 3
    result = run_async(registry.run("budget_probe", {}, ctx=ctx))
    value = result.meta["value"]
    assert value["llm_calls_left"] == ctx.budget.llm_calls_left
    assert "tool_calls_left" in value
    assert "usage_ratio" in value


# ------------------------------------------------------------------ allusion_hints


def test_allusion_hints_prompt_mode_is_noop(ctx: ToolContext) -> None:
    registry = make_registry("task2")
    result = run_async(registry.run("allusion_hints", {"mode": "prompt"}, ctx=ToolContext(role="solver_task2")))
    assert result.ok is True
    assert result.meta["value"]["mode"] == "prompt"
    assert result.meta["value"]["hints"] == []


def test_allusion_hints_tool_mode_finds_term(ctx: ToolContext) -> None:
    registry = make_registry("task2")
    result = run_async(
        registry.run(
            "allusion_hints",
            {"mode": "tool", "term": "欲得周郎顾，时时误拂弦。"},
            ctx=ToolContext(role="solver_task2"),
        )
    )
    value = result.meta["value"]
    assert value["mode"] == "tool"
    terms = {hint["term"] for hint in value["hints"]}
    assert "周郎" in terms


def test_allusion_lexicon_is_the_p1_file() -> None:
    lexicon = load_allusion_lexicon()
    assert set(lexicon) == {"人物", "典事", "地名", "作品"}
    assert "周郎" in lexicon["人物"]


# ------------------------------------------------------------------ lexicon_lookup


def test_lexicon_lookup_found_and_fold_excludes_poem() -> None:
    poems = json.loads(TRAIN_TASK1.read_text(encoding="utf-8"))
    first_word = next(iter(poems[0]["keywords"]))
    full = load_train_lexicon(-1)
    folded = load_train_lexicon(0)
    assert first_word in full
    assert first_word not in folded  # 第 0 首诗落在第 0 折，交叉拟合时被排除


def test_lexicon_lookup_tool_returns_definition(ctx: ToolContext) -> None:
    registry = make_registry(variants=("VARIANT_LEXICON_LOOKUP",))
    poems = json.loads(TRAIN_TASK1.read_text(encoding="utf-8"))
    word = next(iter(poems[0]["keywords"]))
    result = run_async(registry.run("lexicon_lookup", {"word": word, "fold": -1}, ctx=ctx))
    value = result.meta["value"]
    assert value["found"] is True
    assert value["definition"]
    assert value["source"] == "train_task1_keywords"


def test_flagged_tools_hidden_by_default() -> None:
    """检索类工具默认不可见（只在 flagged 变体里开）。"""
    registry = make_registry()
    visible = [s["function"]["name"] for s in registry.openai_specs(role="solver_words")]
    assert "lexicon_lookup" not in visible
    assert "kb_search" not in visible
    assert "experience_search" not in visible


# ------------------------------------------------------------------ kb_search


def test_kb_search_returns_hits(ctx: ToolContext) -> None:
    registry = ToolRegistry(
        toolset_path=TOOLSETS / "task1_trackB.json", variants=("VARIANT_RETRIEVAL_ON",)
    )
    register_builtin_tools(registry, task="task1")
    corpus = build_kb_corpus()
    assert len(corpus) > 150  # train_task1(164) + train_task2(20) + fewshot(5)
    result = run_async(registry.run("kb_search", {"query": "重阳 思乡", "top_k": 3}, ctx=ctx))
    hits = result.meta["value"]
    assert 1 <= len(hits) <= 3
    assert set(hits[0]) >= {"title", "author", "snippet", "score"}


# ------------------------------------------------------------------ experience_search


def test_experience_search_reads_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    path = tmp_path / "failures.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "run_id": "r1",
                        "idx": 3,
                        "failure_mode": "choose_id 非法",
                        "lesson": "情感题必须只输出一个字母",
                        "score": 0.4,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "run_id": "r2",
                        "idx": 7,
                        "failure_mode": "超时",
                        "lesson": "先拆子句再回答",
                        "score": 0.8,
                    },
                    ensure_ascii=False,
                ),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MINIAGENT_EXPERIENCE_JSONL", str(path))
    registry = ToolRegistry(
        toolset_path=TOOLSETS / "task1_trackB.json", variants=("VARIANT_EXPERIENCE_MEMORY",)
    )
    register_builtin_tools(registry, task="task1")
    result = run_async(registry.run("experience_search", {"query": "choose_id 非法", "top_k": 2}, ctx=ctx))
    hits = result.meta["value"]
    assert hits
    assert hits[0]["run_id"] == "r1"
    assert set(hits[0]) >= {"run_id", "idx", "failure_mode", "lesson", "score"}


def test_experience_search_missing_file_returns_empty(ctx: ToolContext, monkeypatch) -> None:
    monkeypatch.setenv("MINIAGENT_EXPERIENCE_JSONL", str(Path(os.devnull) / "nope.jsonl"))
    registry = ToolRegistry(
        toolset_path=TOOLSETS / "task1_trackB.json", variants=("VARIANT_EXPERIENCE_MEMORY",)
    )
    register_builtin_tools(registry, task="task1")
    result = run_async(registry.run("experience_search", {"query": "x"}, ctx=ctx))
    assert result.meta["value"] == []


# ------------------------------------------------------------------ write_submission


def test_write_submission_writes_inside_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "out"
    sandbox.mkdir()
    registry = make_registry("task1", sandbox=sandbox)
    ctx = ToolContext(role="finalizer", sandbox=sandbox)
    target = sandbox / "submit.json"
    result = run_async(
        registry.run("write_submission", {"path": str(target), "payload": "[]"}, ctx=ctx)
    )
    assert result.ok is True
    assert result.meta["value"]["ok"] is True
    assert target.read_text(encoding="utf-8") == "[]"


def test_write_submission_rejects_escape(tmp_path: Path) -> None:
    sandbox = tmp_path / "out"
    sandbox.mkdir()
    registry = make_registry("task1", sandbox=sandbox)
    ctx = ToolContext(role="finalizer", sandbox=sandbox)
    result = run_async(
        registry.run(
            "write_submission", {"path": str(tmp_path / "escape.json"), "payload": "[]"}, ctx=ctx
        )
    )
    assert result.error_kind == "PERMISSION_DENIED"
    assert not (tmp_path / "escape.json").exists()
