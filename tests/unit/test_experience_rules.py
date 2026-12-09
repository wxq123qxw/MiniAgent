"""经验规则表的内容约束测试（方案 §20.3 `content_constraint` / §1.2 合规 / §5.5 泄漏）。

**为什么需要**：主轨禁止 RAG 与外部知识。规则表以文本形式整段注入 system prompt，
如果它包含诗歌内容知识（诗题、字词释义、情感标签、典故内容），就等价于内嵌了一张知识表——
既破坏合规性，也会制造评测泄漏（模型能从规则里直接读到答案）。

**怎么查**：递归取出 `configs/experience_rules.json` 里的全部字符串，逐个检查是否命中：
- P1 的 5 个 few-shot 诗题（`vendor/p1/src/build_dev_sets.py` 的 `FEWSHOT_TITLES`）
- `data/train_task1.json` 的任一 `keywords` 键（长度 ≥2，避免单字误报）、任一完整 `emotion` 串、
  任一完整 `trans` 串
- `vendor/p1/configs/allusion_lexicon.json` 的任一触发词

同时校验结构：version / frozen / frozen_at / content_constraint / injection / rule_count 与实际条数一致，
且每条规则都有 `id` / `kind` / `statement` / `enforced_by`。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RULES_PATH = PROJECT_ROOT / "configs" / "experience_rules.json"
TRAIN_TASK1 = PROJECT_ROOT / "data" / "train_task1.json"
LEXICON = PROJECT_ROOT / "vendor" / "p1" / "configs" / "allusion_lexicon.json"

FEWSHOT_TITLES = [
    "九月九日忆山东兄弟",
    "芙蓉楼送辛渐",
    "减字木兰花·竞渡",
    "竹里馆",
    "登鹳雀楼",
]


def _all_strings(obj: Any, out: list[str] | None = None) -> list[str]:
    out = [] if out is None else out
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                out.append(k)
            _all_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _all_strings(v, out)
    return out


@pytest.fixture(scope="module")
def rules() -> dict[str, Any]:
    assert RULES_PATH.exists(), f"缺少 {RULES_PATH}"
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def test_structure(rules: dict[str, Any]) -> None:
    for key in ("version", "frozen", "frozen_at", "content_constraint", "injection", "rules"):
        assert key in rules, f"规则表缺少必需字段 {key!r}"
    assert rules["frozen"] is True
    assert isinstance(rules["version"], str) and rules["version"]
    cc = rules["content_constraint"]
    assert cc["statement"] and cc["forbidden_content"] and cc["enforcement"]
    assert rules["injection"]["rule_count"] == len(rules["rules"]), "rule_count 与实际条数不一致"
    for r in rules["rules"]:
        for key in ("id", "kind", "statement", "enforced_by"):
            assert key in r, f"规则 {r.get('id')} 缺少 {key!r}"
        assert r["kind"] in ("process", "format"), f"规则 {r['id']} 的 kind 只能是 process/format"
        assert r["enforced_by"], f"规则 {r['id']} 没有 enforced_by"


def test_no_fewshot_titles(rules: dict[str, Any]) -> None:
    blob = "\n".join(_all_strings(rules))
    hits = [t for t in FEWSHOT_TITLES if t in blob]
    assert not hits, f"规则表里出现了 few-shot 诗题（会造成示例与评测重叠）：{hits}"


def test_no_train_knowledge(rules: dict[str, Any]) -> None:
    train = json.loads(TRAIN_TASK1.read_text(encoding="utf-8"))
    blob = "\n".join(_all_strings(rules))

    keyword_keys: set[str] = set()
    emotions: set[str] = set()
    transes: set[str] = set()
    for poem in train:
        for k in (poem.get("keywords") or {}):
            if len(k) >= 2:  # 单字关键词（如「和」「深」）误报率极高，不纳入
                keyword_keys.add(k)
        emo = (poem.get("emotion") or "").strip()
        if emo:
            emotions.add(emo)
        tr = (poem.get("trans") or "").strip()
        if tr:
            transes.add(tr)

    hits_kw = sorted(k for k in keyword_keys if k in blob)
    hits_emo = sorted(e for e in emotions if e in blob)
    hits_tr = sorted(t[:20] for t in transes if t in blob)
    assert not hits_kw, f"规则表里出现了训练集字词（等同内嵌知识表）：{hits_kw}"
    assert not hits_emo, f"规则表里出现了训练集情感串：{hits_emo}"
    assert not hits_tr, f"规则表里出现了训练集译文：{hits_tr}"


def test_no_allusion_terms(rules: dict[str, Any]) -> None:
    lex = json.loads(LEXICON.read_text(encoding="utf-8"))
    terms = {t for group in lex.values() if isinstance(group, list) for t in group if t}
    blob = "\n".join(_all_strings(rules))
    hits = sorted(t for t in terms if t in blob)
    assert not hits, f"规则表里出现了典故触发词：{hits}"


def test_rules_are_process_or_format_only(rules: dict[str, Any]) -> None:
    """规则文本只能是「题型与输出契约」层面的表述，不得出现具体诗作内容。"""
    forbidden_markers = ["诗题", "作者", "全唐诗", "唐诗", "宋词", "李白", "杜甫", "苏轼", "辛弃疾"]
    blob = "\n".join(_all_strings(rules["rules"]))
    hits = [m for m in forbidden_markers if m in blob]
    assert not hits, f"规则文本出现了内容性标记：{hits}"
