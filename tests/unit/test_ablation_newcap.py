"""阶段 3b 的 7 个「**需要新能力**」的消融臂的专属单测。

覆盖五件事：

1. **每个臂的开关确实生效**（strict 形态 / 角色模型 / 新工具可见性），
   且 base 仍是 **A2 拓扑**（三个 solver 角色 / verifier 开 / 每段重试 2 次 / 强制收敛开）；
2. **副轨 B 专属**：这 7 个臂在 **主轨 A** 上必须被拒（``matrix_tracks`` 校验）；
3. **新工具只对对应臂可见**（既有 ``task1_trackB.json`` 等 toolset **一个字节都不能改**）；
4. **防泄漏**（本文件的核心）：
   - ``corpus_search`` 的语料**只含** ``title/author/content``（不含
     ``keywords/trans/emotion/qa_*/choose`` 任何一个字段的值）；
   - ``lexicon_public`` **不提供候选情感标签池**；
   - 三个新模块都**不 import** ``miniagent.eval``、**不读** ``artifacts/eval``；
5. **既有 15 个臂与 A2 / A3 / A1 / LG1 / LG2** 的 ``config_sha256`` **未变**
   （与阶段 3b 之前的提交 ``494f43c`` 逐项对照，见 ``EXPECTED_CONFIG_SHA256``）。

**全程离线**：假 LLM / 真注册表，不联网、不读金标。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from miniagent.agents.loop import AgentLoop
from miniagent.agents.roles import load_role_prompt
from miniagent.runners.ablations import (
    NEW_CAPABILITY_ABLATION_IDS,
    TOOLSET_OVERRIDES,
    TRACK_ONLY_OVERRIDES,
    ablation_role_models,
    ablation_toolset_id,
)
from miniagent.runners.run_agent import (
    CONFIGS_DIR,
    CLI_CONFIG_IDS,
    MiniAgentBackend,
    agent_resolved_config,
    build_registry,
    load_contract,
    matrix_framework,
    matrix_tracks,
    run_experiment,
    toolset_id_for,
    toolset_path_for,
)
from miniagent.tools.builtin import ALL_TOOL_NAMES
from miniagent.tools.builtin.corpus_search import (
    CORPUS_FIELDS,
    CORPUS_SOURCES,
    build_corpus,
)
from miniagent.tools.builtin.lexicon_public import PUBLIC_LEXICON, lexicon_public
from miniagent.tools.builtin.memory_search import RULES_PATH, build_memory_store

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLSETS_DIR = CONFIGS_DIR / "toolsets"

ITEM: dict[str, Any] = {
    "idx": 0,
    "title": "九月九日忆山东兄弟",
    "author": "王维",
    "content": "独在异乡为异客，每逢佳节倍思亲。",
    "qa_words": ["佳节"],
    "qa_sents": ["独在异乡为异客"],
    "choose": {"A": "思念", "B": "欢快", "C": "愤怒", "D": "恐惧"},
}

#: 阶段 3b 的 7 个臂（顺序固定，便于逐条定位失败）。
NEW_CAP_IDS: tuple[str, ...] = NEW_CAPABILITY_ABLATION_IDS

#: 「臂 → 该臂**专属**的新增工具」；``ABL_STRICT_TOOLS`` / 两个 LLM 角色臂没有新工具。
ARM_NEW_TOOL: dict[str, str] = {
    "ABL_RETRIEVAL_ON": "corpus_search",
    "ABL_LEXICON_LOOKUP": "lexicon_public",
    "ABL_ALLUSION_HINTS_TOOL": "allusion_hints",
    "ABL_EXPERIENCE_MEMORY": "memory_search",
}

#: 三个「新增能力」模块的源码路径（防泄漏断言的对象）。
NEW_TOOL_MODULES: tuple[str, ...] = (
    "src/miniagent/tools/builtin/corpus_search.py",
    "src/miniagent/tools/builtin/lexicon_public.py",
    "src/miniagent/tools/builtin/memory_search.py",
)

#: **既有配置**的 ``config_sha256`` 参照表（阶段 3b 之前的提交 ``494f43c`` 逐项算出）。
#:
#: 口径：``eval_set=eval_task1_testlike`` / ``split=dev`` / ``seed=20261101``；
#: 键是 ``"{config_id}|{track}"``；该表在阶段 3b 前后**逐字节相同**。
EXPECTED_CONFIG_SHA256: dict[str, str] = {
    "A1|A": "c11dfb7f4c01bc8e44477549ff87f476698290fbddd7769f331732d2798509eb",
    "A1|B": "29efbe720decd1fe26a8f863aa679489aae7b05d033b158056ae751cde353534",
    "A2|A": "d064237c4c6598bc763d872b44702fc4cca5efab735855a34f0c72db097c8393",
    "A2|B": "a48ce8eaf0b1aa89e4fb6e88279e9f0525e7c9a8db94b05fb3ca5d107e697aa3",
    "A3|A": "ab20a6a6c510fed143427f7d4c27812eb8abe239042c868a71a38c2488597dd9",
    "A3|B": "1c7e1eb775d47162179fd1feaf5f23bc9700a1dcc83b1d95cb04c511081d02e9",
    "ABL_FLASH|B": "f2a9f0174d90b4624fa141965ae15a21fb56338b9c5afd9300f832151248e1d3",
    "ABL_MAX_CALLS_20|A": "2c0446c59773d9eb74cf129acaa78c71284f9b3f5427eae9f3eaf140f9f6afec",
    "ABL_MAX_CALLS_20|B": "0752e6a455cc11dd0fa37b98f111c1f7ada15431c6ee71cf380c8cefe3ac0734",
    "ABL_MAX_CALLS_6|A": "9f1e4053a85304a8d92e395a5c8217eddbd250539d72f2b32f30dd4d1505bfe3",
    "ABL_MAX_CALLS_6|B": "f00731004bd16229adec6eec836d0d89eb8416ac22e787a3815d0cf2988ac1cb",
    "ABL_NO_CONTEXT_COMPRESSION|A": "34e3f6cd77828bc9b1b710567f42ac0f660f56d9aac226c9665e5b62cb7d5e66",
    "ABL_NO_CONTEXT_COMPRESSION|B": "fc701c56f588225eb777050d3dbbb445da879471fcc7ac975c69f904d8f3b50f",
    "ABL_NO_NOTES|A": "3dd39ab82296a2d2458d10d08efff7a3c4fe46167ef1a3bf3ce3ecdf75d55bef",
    "ABL_NO_NOTES|B": "40b90ad6d3b16d05cc6c2207fab094954cc5c4633a27e5eb4fed59b806a478d5",
    "ABL_NO_RETRY|A": "a1b45adb16bfc36bfff4a898ba018abd417000c755466e2ca400826baebc584d",
    "ABL_NO_RETRY|B": "1cb6f0dab9a3c2faf1680a595a1fa5f240256a31aef1c32a2bc6838b87f15bda",
    "ABL_NO_TOOL_ERROR_FEEDBACK|A": "2dc77412c64c007ac7c26826a0dace28c5f23779fbc53363c317310532298db6",
    "ABL_NO_TOOL_ERROR_FEEDBACK|B": "8c3f57ca7c9585e042f04b8e193b5bc0075bfe3e6c805625e6556eaf1a9d2ce2",
    "ABL_NO_VERIFIER|A": "b6fb2570a4fbc28f6b208fd028e13cb5fec239de42ffe59bdef2abfa2a5cb9d3",
    "ABL_NO_VERIFIER|B": "808036768bdcbfd7e76d256e93ed5b6cb76d68d08444b943e330ab29609eba9a",
    "ABL_SEED_FIXED_OFF|A": "c31dc2ff4da46d5efbbe60d2cc355890d977283c902c7486353d310211c8c8da",
    "ABL_SEED_FIXED_OFF|B": "a86bfb3e12fef56470036703cb4cb8502b22c3f558d7b88fa465d45c35b666c7",
    "ABL_TEMP_0|A": "8839cef4244f9111839c6cb3f54a3f32bb17c7a100897fce2ea3fe2694a0b0d4",
    "ABL_TEMP_0|B": "321a67a0d18cff46f81230e40d9bea41d2a24df1f0f5b0149891b88accd69d7f",
    "ABL_THINKING_HIGH|B": "46be4a0425666ef23def57193c7a9e2cecca3a5bc400e47daff4c706b89b0589",
    "ABL_THINKING_LOW|A": "c59deff8cdb42cf38869ecb04b5a4d88103d6bd53aff8aac97ebd4ad1dffd76f",
    "ABL_THINKING_LOW|B": "34e1352d2872c176ba5fa336a14ca584c5eee7bdad37ad2086b0f50d623706e8",
    "ABL_THINKING_MAX|A": "34aeedbcab4334605137b025188498ee407f51373cfa7f3c2ae2dc4d5d759593",
    "ABL_THINKING_MAX|B": "cd22f31c5953f387ec4a442969db67a272750f0ce91990c8ceb38afd4f20aa58",
    "ABL_TOOL_CHOICE_AUTO_FINAL|A": "27456793d6c119adcef8c2086a571bb7901ca93d912712b2d6748a47cfaf80e5",
    "ABL_TOOL_CHOICE_AUTO_FINAL|B": "754486b27bbe2197a916e28775e26d07cd940c5745fda3fd5cb859b4126b0d2f",
    "ABL_TOOL_CHOICE_REQUIRED|A": "e96cac10fe30d9fc30cb848fbee0bade8a6a7b2b4166832508a192ad55833b5d",
    "ABL_TOOL_CHOICE_REQUIRED|B": "593021c6e2b32feada41c3c5e7e248732a3e7e023ef775d5f137b443f15dc0fd",
    "LG1|A": "bf214d64831d0ee377165b5431f3ba68f87341b17480da99b7876210d3de488d",
    "LG1|B": "d6f09b5141d477da4d23e49d225b12b713adf0334e93374cf8392b302baef30b",
    "LG2|A": "e472fb20bc45ba49659f14b1a19f9bde6dfeea76bf058d9b4ed0523ce6fbd29f",
    "LG2|B": "7003c94ddb57ea5d165ef986f60cb2d079d2c303639bb5e55250fb381b1aa36c",
}


# ------------------------------------------------------------------ 假 LLM
class _FakeLLM:
    """离线假 LLM：solver 角色回 ``submit_answer``；planner / verifier 回 JSON 文本。"""

    def __init__(self) -> None:
        #: 每次调用打一个标签（``planner`` / ``verifier`` / solver 角色名）。
        self.calls: list[str] = []

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        from miniagent.types import LLMResponse, ToolCall, Usage

        system = str(messages[0].get("content") or "") if messages else ""
        if "角色 `planner`" in system:
            self.calls.append("planner")
            return LLMResponse(
                message={"role": "assistant", "content": '{"roles": ["solver_words", "solver_sents", "solver_emotion"]}'},
                content='{"roles": ["solver_words", "solver_sents", "solver_emotion"]}',
                reasoning=None,
                tool_calls=(),
                finish_reason="stop",
                usage=Usage(prompt_tokens=1, completion_tokens=1),
                latency_ms=1,
                model="fake",
            )
        if "角色 `verifier`" in system:
            self.calls.append("verifier")
            return LLMResponse(
                message={"role": "assistant", "content": '{"ok": true, "violations": []}'},
                content='{"ok": true, "violations": []}',
                reasoning=None,
                tool_calls=(),
                finish_reason="stop",
                usage=Usage(prompt_tokens=1, completion_tokens=1),
                latency_ms=1,
                model="fake",
            )
        role = "solver_words"
        for name in ("solver_words", "solver_sents", "solver_emotion"):
            if f"角色 `{name}`" in system:
                role = name
        self.calls.append(role)
        payload: dict[str, Any] = {"idx": 0}
        if role == "solver_words":
            payload["ans_qa_words"] = {"佳节": "释义。"}
        elif role == "solver_sents":
            payload["ans_qa_sents"] = {"独在异乡为异客": "译文。"}
        else:
            payload["choose_id"] = "A"
        raw = json.dumps(payload, ensure_ascii=False)
        call_id = f"call_{role}_{len(self.calls)}"
        return LLMResponse(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "submit_answer", "arguments": raw},
                    }
                ],
            },
            content=None,
            reasoning=None,
            tool_calls=(
                ToolCall(id=call_id, name="submit_answer", arguments_raw=raw, arguments=payload),
            ),
            finish_reason="tool_calls",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
            latency_ms=1,
            model="fake",
        )


def _backend(config_id: str, *, track: str = "B", llm: Any | None = None) -> MiniAgentBackend:
    contract = load_contract()
    registry = build_registry("task1", track, config_id)
    return MiniAgentBackend(
        task="task1",
        track=track,
        registry=registry,
        contract=contract,
        llm=llm,
        config_id=config_id,
    )


# ------------------------------------------------------------------ 1. 登记与副轨限制
def test_newcap_arms_registered_and_track_b_only() -> None:
    """7 个臂都在 CLI 里；framework 跟随 base；**轨只允许 B**。"""
    assert len(NEW_CAP_IDS) == 7
    for cid in NEW_CAP_IDS:
        assert cid in CLI_CONFIG_IDS, cid
        assert matrix_framework(cid) == "miniagent", cid
        assert matrix_tracks(cid) == ["B"], cid
        assert TRACK_ONLY_OVERRIDES.get(cid) == ["B"], cid


def test_newcap_arms_rejected_on_track_a(tmp_path: Path) -> None:
    """副轨专属：这 7 个臂在 **主轨 A** 上必须被拒（``matrix_tracks`` 校验）。"""
    for cid in NEW_CAP_IDS:
        with pytest.raises(ValueError) as excinfo:
            asyncio.run(
                run_experiment(
                    config_id=cid,
                    track="A",
                    eval_set="eval_task1_testlike",
                    split="dev",
                    seed=20261101,
                    concurrency=1,
                    out=tmp_path / cid,
                )
            )
        assert "不允许轨" in str(excinfo.value), cid


def test_newcap_arms_keep_a2_topology() -> None:
    """新臂只改**自己那一层**：拓扑仍是 A2（角色 / verifier / 重试 / 强制收敛）。"""
    base = _backend("A2")
    for cid in NEW_CAP_IDS:
        backend = _backend(cid)
        assert backend.roles == base.roles, cid
        assert backend._enable_verifier is True, cid
        assert backend._max_section_retries == 2, cid
        assert backend._force_convergence is True, cid
        assert backend._budget_kwargs["max_tool_calls"] == base._budget_kwargs["max_tool_calls"]
        assert backend._budget_kwargs["max_llm_calls"] == base._budget_kwargs["max_llm_calls"]


# ------------------------------------------------------------------ 2. strict 形态
def test_strict_tools_switch_is_on() -> None:
    """``ABL_STRICT_TOOLS``：tools 数组改用 strict 形态（默认关闭）。"""
    assert _backend("ABL_STRICT_TOOLS")._strict_tools is True
    assert _backend("A2")._strict_tools is False


def test_strict_tools_schema_shape_differs() -> None:
    """strict 形态：``submit_answer`` 用 strict 版（``strict:true`` + ``[{key,value}]`` 数组）。"""
    registry = build_registry("task1", "B", "ABL_STRICT_TOOLS")
    strict_specs = registry.openai_specs(role="solver_words", strict=True)
    normal_specs = registry.openai_specs(role="solver_words", strict=False)
    assert strict_specs != normal_specs

    def _submit(specs: list[dict[str, Any]]) -> dict[str, Any]:
        for spec in specs:
            if spec["function"].get("name") == "submit_answer":
                return spec["function"]
        raise AssertionError("tools 数组里没有 submit_answer")

    strict_body = _submit(strict_specs)
    assert strict_body.get("strict") is True
    props = strict_body["parameters"]["properties"]
    assert props["ans_qa_words"]["type"] == "array"
    assert props["ans_qa_words"]["items"]["properties"]["key"]["type"] == "string"
    # 工具**集合**没变（strict 只改 schema 形态）
    assert [s["function"]["name"] for s in strict_specs] == [
        s["function"]["name"] for s in normal_specs
    ]


def test_strict_record_is_normalised_to_dict() -> None:
    """strict 形态下模型给的是 ``[{key,value}]`` 数组 → 记录必须归一化回 dict。

    否则整条记录会被 Verifier 判成「不是对象」，一路重试到预算耗尽（本臂直接失效）。
    """
    from miniagent.types import ToolCall

    call = ToolCall(
        id="c1",
        name="submit_answer",
        arguments_raw="{}",
        arguments={
            "idx": 0,
            "ans_qa_words": [{"key": "佳节", "value": "释义。"}],
            "ans_qa_sents": [{"key": "独在异乡为异客", "value": "译文。"}],
            "choose_id": "A",
        },
    )
    record = AgentLoop._record_from_call(call)
    assert record is not None
    assert record["ans_qa_words"] == {"佳节": "释义。"}
    assert record["ans_qa_sents"] == {"独在异乡为异客": "译文。"}


def test_llm_facing_record_is_untouched() -> None:
    """LLM-facing 形态（既有全部 run）本来 dict → 记录**逐键不变**。"""
    from miniagent.types import ToolCall

    payload = {"idx": 0, "ans_qa_words": {"佳节": "释义。"}, "ans_qa_sents": {}, "choose_id": "A"}
    call = ToolCall(id="c1", name="submit_answer", arguments_raw="{}", arguments=dict(payload))
    record = AgentLoop._record_from_call(call)
    assert record == payload


# ------------------------------------------------------------------ 3. 角色模型
def test_role_models_are_flash_for_router_and_verifier() -> None:
    """``ABL_LLM_ROUTER`` / ``ABL_LLM_VERIFIER``：只把对应角色换成 ``deepseek-flash``。"""
    assert ablation_role_models("ABL_LLM_ROUTER") == {"planner": "deepseek-flash"}
    assert ablation_role_models("ABL_LLM_VERIFIER") == {"verifier": "deepseek-flash"}
    assert ablation_role_models("A2") == {}
    assert _backend("ABL_LLM_ROUTER")._role_models == {"planner": "deepseek-flash"}
    assert _backend("ABL_LLM_VERIFIER")._role_models == {"verifier": "deepseek-flash"}


def test_llm_router_and_verifier_switches_are_off_by_default() -> None:
    """默认（A2 / 既有臂）：规划与校验都走**确定性代码**，不调 LLM。"""
    base = _backend("A2")
    assert base._use_llm_router is False
    assert base._use_llm_verifier is False
    assert _backend("ABL_LLM_ROUTER")._use_llm_router is True
    assert _backend("ABL_LLM_ROUTER")._use_llm_verifier is False
    assert _backend("ABL_LLM_VERIFIER")._use_llm_verifier is True
    assert _backend("ABL_LLM_VERIFIER")._use_llm_router is False


def test_llm_router_actually_calls_the_llm() -> None:
    """``ABL_LLM_ROUTER``：planner 角色**真的**被 LLM 调用了（A2 不会）。"""
    llm = _FakeLLM()
    asyncio.run(
        _backend("ABL_LLM_ROUTER", llm=llm).run_item(dict(ITEM), seed=None, concurrency=1)
    )
    assert "planner" in llm.calls

    base_llm = _FakeLLM()
    asyncio.run(_backend("A2", llm=base_llm).run_item(dict(ITEM), seed=None, concurrency=1))
    assert "planner" not in base_llm.calls


def test_llm_verifier_actually_calls_the_llm() -> None:
    """``ABL_LLM_VERIFIER``：verifier 角色**真的**被 LLM 调用了（A2 不会）。"""
    llm = _FakeLLM()
    asyncio.run(
        _backend("ABL_LLM_VERIFIER", llm=llm).run_item(dict(ITEM), seed=None, concurrency=1)
    )
    assert "verifier" in llm.calls

    base_llm = _FakeLLM()
    asyncio.run(_backend("A2", llm=base_llm).run_item(dict(ITEM), seed=None, concurrency=1))
    assert "verifier" not in base_llm.calls


# ------------------------------------------------------------------ 4. 新工具的可见性
@pytest.mark.parametrize("config_id", sorted(ARM_NEW_TOOL))
def test_new_tool_visible_only_in_its_own_arm(config_id: str) -> None:
    """新增工具**只对对应臂可见**；其它臂与 base 一律看不到。"""
    tool = ARM_NEW_TOOL[config_id]
    base_names = {
        t.name for t in build_registry("task1", "B").visible_tools("solver_words")
    }
    assert tool not in base_names
    for other in NEW_CAP_IDS:
        names = {t.name for t in build_registry("task1", "B", other).visible_tools("solver_words")}
        if other == config_id:
            assert tool in names, other
        else:
            assert tool not in names, other


def test_base_toolsets_are_not_polluted() -> None:
    """既有 toolset 文件**一个字节都不能改**（哈希与契约登记值一致）。"""
    contract = load_contract()
    for toolset_id, expected in (contract.get("toolset_sha256") or {}).items():
        path = TOOLSETS_DIR / f"{toolset_id}.json"
        assert path.exists(), toolset_id
        blob = json.loads(path.read_text(encoding="utf-8"))
        from miniagent.runners.resolved_config import canonical_json, sha256_text

        assert sha256_text(canonical_json(blob)) == expected, toolset_id


def test_new_toolsets_are_registered_in_contract() -> None:
    """5 个专属 toolset 都在契约里登记（哈希冻结，可复现）。"""
    contract = load_contract()
    registered = contract.get("ablation_toolset_sha256") or {}
    assert set(TOOLSET_OVERRIDES.values()) == set(registered)
    for config_id, toolset_id in TOOLSET_OVERRIDES.items():
        assert ablation_toolset_id(config_id) == toolset_id
        assert toolset_id_for("task1", "B", config_id) == toolset_id
        assert toolset_path_for("task1", "B", config_id).exists()


# ------------------------------------------------------------------ 5. 防泄漏（核心）
def test_corpus_contains_only_title_author_content() -> None:
    """**防泄漏 1**：检索语料只由 ``title/author/content`` 三字段构成。

    ``keywords``（训练集参考释义）/ ``trans``（训练集参考译文）/ ``emotion`` /
    ``qa_words`` / ``qa_sents`` / ``choose``（评测集问句与候选标签）**一个都不能进语料**。
    """
    assert CORPUS_FIELDS == ("title", "author", "content")
    corpus = build_corpus()
    assert corpus, "语料不能为空"

    total = 0
    offset = 0
    for _name, path in CORPUS_SOURCES:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        total += len(raw)
        for index, poem in enumerate(raw):
            # 语料条数与源文件一一对应（不丢也不多）
            doc = corpus[offset + index]
            expected = " ".join(
                str(poem.get(field) or "") for field in CORPUS_FIELDS
            ).strip()
            assert doc["text"] == expected, (path.name, index)
            assert set(doc) == {"source", "title", "author", "text"}
            # 答案侧字段的值**一个都不许出现在语料文本里**。
            # （``qa_words`` / ``qa_sents`` 是**问句侧**、本身就是诗句原文，
            #   它们出现在正文里是必然的；「没被额外拼进语料」由上面的
            #   「text == title+author+content」逐字等式保证。）
            forbidden: list[str] = []
            keywords = poem.get("keywords")
            if isinstance(keywords, dict):
                forbidden.extend(str(v) for v in keywords.values())
            for field in ("trans", "emotion"):
                if poem.get(field):
                    forbidden.append(str(poem[field]))
            choose = poem.get("choose")
            if isinstance(choose, dict):
                forbidden.extend(str(v) for v in choose.values())
            for value in forbidden:
                if len(value) >= 4:
                    assert value not in doc["text"], (path.name, index)
        offset += len(raw)
    assert len(corpus) == total


def test_corpus_sources_are_public_data_files_only() -> None:
    """语料来源只有 ``data/{train,test}_task1.json``（不碰 artifacts/eval）。"""
    names = [path.name for _name, path in CORPUS_SOURCES]
    assert names == ["train_task1.json", "test_task1.json"]
    for _name, path in CORPUS_SOURCES:
        assert path.parent.name == "data"
        assert path.parent.parent == PROJECT_ROOT


def test_lexicon_public_has_no_emotion_label_pool() -> None:
    """**防泄漏 2**：词表**不提供候选情感标签池**。

    - 返回结构里没有「标签池」类字段；
    - 词表里每一条都是**释义**（不是裸标签）；
    - 内置工具清单里没有任何「标签池」工具。
    """
    out = lexicon_public("之")
    assert set(out) == {"word", "found", "definition", "source", "n_dict_words", "note"}
    assert not any(isinstance(v, (list, tuple)) for v in out.values())
    assert not any("label" in str(k).lower() or "option" in str(k).lower() for k in out)

    assert PUBLIC_LEXICON
    for word, definition in PUBLIC_LEXICON.items():
        assert isinstance(word, str) and word
        # 释义句（不是裸标签）：必须是「……。」这样的完整释义，
        # 排除「思念」「欢快」这类候选情感标签。
        assert len(definition) >= 5, word
        assert "。" in definition or "，" in definition, word
    assert "标签池" not in out["note"] or "不含" in out["note"]

    for name in ALL_TOOL_NAMES:
        lowered = name.lower()
        assert "label" not in lowered, name
        assert "label_pool" not in lowered, name
        assert "emotion_pool" not in lowered, name


def _code_string_constants(source: str) -> list[str]:
    """源码里的**字符串字面量**（排除模块/类/函数的 docstring）。"""
    import ast

    tree = ast.parse(source)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstrings.add(id(body[0].value))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
            out.append(node.value)
    return out


def test_new_modules_do_not_import_eval_and_ignore_artifacts_eval() -> None:
    """**防泄漏 3**：三个新模块都**不 import** ``miniagent.eval``、**不读** ``artifacts/eval``。

    （契约 ``locked_eval_policy.gold_import_guard``：agent 侧禁止出现 ``miniagent.eval``。）
    只看**代码里的字符串字面量**（docstring 里说明「不读 artifacts/eval」不算）。
    """
    for rel in NEW_TOOL_MODULES:
        source = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "miniagent.eval" not in source, rel
        assert "from miniagent.eval" not in source, rel
        for literal in _code_string_constants(source):
            assert "artifacts" not in literal, rel
            assert "task2_labels" not in literal, rel
            assert "task2_answer_refs" not in literal, rel


def test_memory_store_only_comes_from_experience_rules() -> None:
    """向量记忆库**只读** ``configs/experience_rules.json``（流程/格式规则）。"""
    assert RULES_PATH == PROJECT_ROOT / "configs" / "experience_rules.json"
    blob = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    statements = {
        str(rule.get("statement") or "").strip()
        for rule in (blob.get("rules") or [])
        if isinstance(rule, dict)
    }
    store = build_memory_store()
    assert store, "记忆库不能为空"
    for doc in store:
        assert doc["source"] == "experience_rules"
        assert doc["text"] in statements


# ------------------------------------------------------------------ 6. 既有配置未变
@pytest.mark.parametrize("key", sorted(EXPECTED_CONFIG_SHA256))
def test_existing_config_sha256_unchanged(key: str) -> None:
    """既有配置（5 个 base + 15 个臂）的 ``config_sha256`` 与阶段 3b 之前**逐字节相同**。"""
    config_id, track = key.split("|")
    contract = load_contract()
    registry = build_registry("task1", track, config_id)
    framework = matrix_framework(config_id)
    from miniagent.runners.run_agent import agent_long_term

    long_term = agent_long_term(config_id)
    backend = MiniAgentBackend(
        task="task1",
        track=track,
        registry=registry,
        contract=contract,
        config_id=config_id,
    )
    resolved = agent_resolved_config(
        config_id=config_id,
        framework=framework,
        track=track,
        task="task1",
        eval_set="eval_task1_testlike",
        split="dev",
        seed=20261101,
        contract=contract,
        registry=registry,
        backend=backend,
        long_term=long_term,
    )
    assert resolved["config_sha256"] == EXPECTED_CONFIG_SHA256[key], key


def test_compliance_notes_cover_all_newcap_arms() -> None:
    """7 个臂在产物里都要带**副轨合规标注**（违反禁止 RAG / 向量库 / 不作为竞赛提交）。"""
    from miniagent.runners.run_agent import COMPLIANCE_NOTES

    for cid in NEW_CAP_IDS:
        assert cid in COMPLIANCE_NOTES, cid
        assert "副轨" in COMPLIANCE_NOTES[cid], cid
    assert "禁止 RAG" in COMPLIANCE_NOTES["ABL_RETRIEVAL_ON"]
    assert "向量" in COMPLIANCE_NOTES["ABL_EXPERIENCE_MEMORY"]
    for cid in NEW_CAP_IDS:
        assert "不作为竞赛提交" in COMPLIANCE_NOTES[cid], cid
