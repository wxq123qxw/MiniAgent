"""框架对照契约检查的测试（方案 §8.2 的硬门禁）。

覆盖：调用次数相等 / prompt token ≤2% / item 集合不一致必须暴露 / 逐 item 差异不被平均掉。
"""
from __future__ import annotations

import json
from pathlib import Path

from lgbaseline.contract import (
    DEFAULT_TOKEN_TOLERANCE,
    check_contract,
    check_from_run_dirs,
)


def test_equal_calls_and_tokens_pass() -> None:
    report = check_contract(
        miniagent={"llm_calls": 7, "prompt_tokens": 5000, "completion_tokens": 300},
        langgraph={"llm_calls": 7, "prompt_tokens": 5050, "completion_tokens": 310},
    )
    assert report.calls_equal is True
    assert report.token_ratio <= DEFAULT_TOKEN_TOLERANCE
    assert report.passed is True


def test_call_count_mismatch_fails() -> None:
    report = check_contract(
        miniagent={"llm_calls": 7, "prompt_tokens": 5000},
        langgraph={"llm_calls": 8, "prompt_tokens": 5000},
    )
    assert report.calls_equal is False
    assert report.passed is False


def test_token_gap_beyond_tolerance_fails() -> None:
    report = check_contract(
        miniagent={"llm_calls": 7, "prompt_tokens": 5000},
        langgraph={"llm_calls": 7, "prompt_tokens": 6000},
    )
    assert report.token_ratio > DEFAULT_TOKEN_TOLERANCE
    assert report.passed is False


def _write_items(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "items.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )


def test_run_dirs_aggregate_and_expose_per_item_mismatch(tmp_path: Path) -> None:
    a = tmp_path / "miniagent"
    b = tmp_path / "lg2"
    _write_items(
        a,
        [
            {"idx": 0, "llm_calls": 7, "prompt_tokens": 5000},
            {"idx": 1, "llm_calls": 7, "prompt_tokens": 5000},
        ],
    )
    _write_items(
        b,
        [
            {"idx": 0, "llm_calls": 7, "prompt_tokens": 5000},
            # idx=1 的调用次数不同：必须被点名，不能被总量平均掉
            {"idx": 1, "llm_calls": 9, "prompt_tokens": 5000},
        ],
    )
    report = check_from_run_dirs(a, b)
    assert report.miniagent.n_items == 2
    assert any("idx=1" in m for m in report.mismatched_items)
    assert report.passed is False


def test_run_dirs_flag_item_set_mismatch(tmp_path: Path) -> None:
    a = tmp_path / "miniagent"
    b = tmp_path / "lg2"
    _write_items(a, [{"idx": 0, "llm_calls": 1, "prompt_tokens": 10}])
    _write_items(b, [{"idx": 5, "llm_calls": 1, "prompt_tokens": 10}])
    report = check_from_run_dirs(a, b)
    assert report.miniagent.n_items == 0
    assert any("item 集合不一致" in m for m in report.mismatched_items)
    assert report.passed is False
    assert report.notes  # 「没有共同 item」必须留痕


def test_run_dirs_expose_per_item_token_mismatch(tmp_path: Path) -> None:
    """逐 item 的 prompt token 差异必须被点名——**不能被总量平均掉**。

    S3 verifier 的 P1：两侧总量相同（1000+9000）但逐 item 互换，早期实现只比 `llm_calls`，
    于是报 PASS、门禁形同虚设。
    """
    a = tmp_path / "miniagent"
    b = tmp_path / "lg2"
    _write_items(
        a,
        [
            {"idx": 0, "llm_calls": 7, "prompt_tokens": 1000},
            {"idx": 1, "llm_calls": 7, "prompt_tokens": 9000},
        ],
    )
    _write_items(
        b,
        [
            {"idx": 0, "llm_calls": 7, "prompt_tokens": 9000},
            {"idx": 1, "llm_calls": 7, "prompt_tokens": 1000},
        ],
    )
    report = check_from_run_dirs(a, b)
    assert any("idx=0" in m and "prompt_tokens" in m for m in report.mismatched_items)
    assert any("idx=1" in m and "prompt_tokens" in m for m in report.mismatched_items)
    assert report.passed is False


def test_report_is_json_serializable() -> None:
    report = check_contract(
        miniagent={"llm_calls": 1, "prompt_tokens": 10},
        langgraph={"llm_calls": 1, "prompt_tokens": 10},
    )
    blob = json.dumps(report.as_dict(), ensure_ascii=False)
    assert '"passed": true' in blob
