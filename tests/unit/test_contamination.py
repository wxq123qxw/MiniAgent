"""few-shot 污染检查（审计 P0-1）的单元测试。

核心断言：
1. **主评测集 `eval_task1_testlike` 必须零污染**——主结论不能建立在被污染的样本上。
2. `eval_task1_p1dev` 的污染必须**恰好**是已登记的那 2 条（idx 2、8），
   且它们的金标答案确实逐字出现在 few-shot 范例文件里（防止登记过期）。
3. 污染检查本身不能改任何评测集文件（p1dev 必须与 P1 逐字节一致）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from miniagent.eval import contamination as C

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"


@pytest.fixture(scope="module")
def report() -> dict:
    if not EVAL_DIR.exists():
        pytest.skip("artifacts/eval 尚未生成")
    return C.scan_fewshot_contamination()


def test_testlike_has_zero_contamination(report: dict) -> None:
    entry = report["eval_sets"].get("eval_task1_testlike")
    assert entry is not None, "缺少 eval_task1_testlike"
    assert entry["n_contaminated"] == 0, (
        f"主评测集被 few-shot 污染：{entry['contaminated']}——主结论不得建立在污染样本上"
    )


def test_p1dev_contamination_is_exactly_the_registered_two(report: dict) -> None:
    entry = report["eval_sets"].get("eval_task1_p1dev")
    assert entry is not None
    got = tuple(sorted(h["idx"] for h in entry["contaminated"]))
    assert got == tuple(sorted(C.EXPECTED_CONTAMINATED["eval_task1_p1dev"])), (
        f"p1dev 的 few-shot 污染与登记不一致：实测 {got}，登记 {C.EXPECTED_CONTAMINATED['eval_task1_p1dev']}。"
        "若 P1 的 dev 集发生变化，必须同步更新 EXPECTED_CONTAMINATED 与报告口径。"
    )


def test_registered_contamination_really_leaks_gold(report: dict) -> None:
    """登记的污染条目必须真的泄漏了金标（否则这条登记是过期的）。"""
    entry = report["eval_sets"]["eval_task1_p1dev"]
    for hit in entry["contaminated"]:
        assert hit["leaked_gold_words"] or hit["leaked_gold_sents"], (
            f"idx={hit['idx']}（{hit['title']}）与 few-shot 同题但没检出泄漏的金标字段，"
            "请复核 few-shot 文件是否变了"
        )


def test_scan_does_not_modify_eval_files() -> None:
    """扫描是只读的：p1dev 必须与 P1 的 dev_task1 逐字节一致（方案 §5.3）。"""
    p1 = json.loads(
        (PROJECT_ROOT / "vendor" / "p1" / "artifacts" / "dev_task1.json").read_text(encoding="utf-8")
    )
    ours = json.loads((EVAL_DIR / "eval_task1_p1dev.json").read_text(encoding="utf-8"))
    assert ours["records"] == p1["records"], "p1dev 记录必须与 P1 的 dev_task1 完全一致"
