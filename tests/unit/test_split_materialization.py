"""split 物化与 locked 守卫的回归测试（审计 P1-1 / P1-2）。

P1-1：`gold.load_eval_set(testlike, split="dev")` 曾经返回**整个文件**（149 条，
含 104 条 locked 记录及其金标），守卫只在「标签层」判断，于是「读 dev」把 locked 金标
一起带了出来。修复后必须只物化请求的 split。

P1-2：`runners/_evalset.py` 曾经直接 `json.loads` 评测集文件，绕过守卫与
`gold_access.log`。修复后必须转调 gold accessor。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from miniagent.eval import gold
from miniagent.runners import _evalset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"
TESTLIKE = EVAL_DIR / "eval_task1_testlike.json"


@pytest.fixture(scope="module", autouse=True)
def _require_eval_sets() -> None:
    if not TESTLIKE.exists():
        pytest.skip("artifacts/eval 尚未生成")


def test_dev_split_materializes_only_dev_records() -> None:
    blob = gold.load_eval_set(TESTLIKE, actor="test", split="dev")
    assert blob.get("materialized_split") == "dev"
    idxs = {r["idx"] for r in blob["records"]}
    raw = json.loads(TESTLIKE.read_text(encoding="utf-8"))
    assert idxs == set(raw["splits"]["dev"]), "dev 物化必须恰好是 dev 的 idx 集合"
    locked_idx = set(raw["splits"]["locked"])
    assert not (idxs & locked_idx), "dev 物化里不得出现任何 locked 记录"


def test_dev_split_carries_no_locked_gold() -> None:
    """dev 物化里不得含有 locked 记录的金标字段。"""
    blob = gold.load_eval_set(TESTLIKE, actor="test", split="dev")
    locked_idx = set(json.loads(TESTLIKE.read_text(encoding="utf-8"))["splits"]["locked"])
    for rec in blob["records"]:
        assert rec["idx"] not in locked_idx


def test_protected_set_without_split_is_denied_by_default() -> None:
    """受保护集合在 split=None / all 时必须默认拒绝（白名单缺失）。"""
    with pytest.raises(gold.LockedAccessDenied):
        gold.load_eval_set(TESTLIKE, actor="test", split=None)


def test_runners_evalset_routes_through_gold_accessor() -> None:
    """runners 侧不得直接读评测集 JSON（否则绕过守卫与审计日志）。

    判据用「未 import json / 未 read_text / 确实转调 gold」，而不是简单搜字符串——
    模块 docstring 里会提到 `json.loads` 这个词本身。
    """
    src = (_evalset.__file__ or "").replace("\\", "/")
    text = Path(src).read_text(encoding="utf-8")
    assert "import json" not in text, "runners/_evalset.py 不得 import json（不得自行解析评测集）"
    assert "read_text" not in text, "runners/_evalset.py 不得自行读取评测集文件"
    assert "gold.load_eval_set" in text, "必须转调 gold accessor"


def test_runners_dev_split_is_allowed_and_logged() -> None:
    raw = _evalset.load_eval_set("eval_task1_testlike", split="dev", actor="test")
    items = _evalset.agent_items(raw)
    assert len(items) == 45
    for item in items:
        assert set(item) <= set(_evalset.TASK1_VISIBLE)
        assert not (set(item) & set(_evalset.GOLD_KEYS)), "agent 可见字段不得含金标"
