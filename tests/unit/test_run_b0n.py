"""B0N 聚合逻辑的单元测试（纯函数，不联网）。

覆盖：多数投票（平票取最早）、按校验器择优（完整 > 非空键多 > 最早）、
task2 的 flag 投票与 answer 选取、item 元信息的合并口径。
"""
from __future__ import annotations

from miniagent.runners.run_b0n import (
    _merge_meta,
    _pick_mapping,
    _vote,
    aggregate_task1,
    aggregate_task2,
)


def test_vote_picks_majority_and_breaks_ties_by_first_occurrence() -> None:
    assert _vote(["A", "B", "A"]) == "A"
    assert _vote(["B", "A", "A", "B"]) == "B"  # 平票 → 最早出现者
    assert _vote([]) is None


def test_pick_mapping_prefers_complete_then_more_nonempty_then_earliest() -> None:
    expected = ["词1", "词2"]
    candidates = [
        {"ans_qa_words": {"词1": "释", "词2": ""}},          # 不完整
        {"ans_qa_words": {"词1": "释", "词2": "释"}},        # 完整
        {"ans_qa_words": {"词1": "释", "词2": "释"}},        # 同样完整但更晚
    ]
    picked = _pick_mapping(candidates, "ans_qa_words", expected)
    assert picked == {"词1": "释", "词2": "释"}

    # 都不完整时取非空键最多者
    candidates2 = [
        {"ans_qa_words": {"词1": "", "词2": ""}},
        {"ans_qa_words": {"词1": "释", "词2": ""}},
    ]
    assert _pick_mapping(candidates2, "ans_qa_words", expected) == {"词1": "释", "词2": ""}


def test_aggregate_task1_keeps_only_expected_keys() -> None:
    item = {"idx": 7, "qa_words": ["词1"], "qa_sents": ["句1"]}
    candidates = [
        {"ans_qa_words": {"词1": "释", "多余": "x"}, "ans_qa_sents": {"句1": "译"}, "choose_id": "A"},
        {"ans_qa_words": {"词1": "释2"}, "ans_qa_sents": {"句1": "译2"}, "choose_id": "B"},
        {"ans_qa_words": {"词1": "释3"}, "ans_qa_sents": {"句1": "译3"}, "choose_id": "A"},
    ]
    rec = aggregate_task1(candidates, item)
    assert rec["idx"] == 7
    assert set(rec["ans_qa_words"]) == {"词1"}  # 多余键被丢掉
    assert set(rec["ans_qa_sents"]) == {"句1"}
    assert rec["choose_id"] == "A"  # 2:1 多数


def test_aggregate_task2_votes_flag_and_takes_answer_from_matching_candidate() -> None:
    item = {"idx": 3}
    candidates = [
        {"flag": 1, "answer": "周郎：指周瑜"},
        {"flag": 0, "answer": ""},
        {"flag": 1, "answer": "周郎：指三国时吴将周瑜"},
    ]
    rec = aggregate_task2(candidates, item)
    assert rec["flag"] == 1
    assert rec["answer"] == "周郎：指周瑜"  # 取第一个 flag=1 且非空的


def test_aggregate_task2_flag_zero_forces_empty_answer() -> None:
    rec = aggregate_task2([{"flag": 0, "answer": "不该有"}, {"flag": 0, "answer": ""}], {"idx": 1})
    assert rec["flag"] == 0
    assert rec["answer"] == ""


def test_merge_meta_sums_usage_and_collects_failures() -> None:
    accs = [
        {"llm_calls": 1, "prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.0,
         "latency_ms": 500, "retries": 0, "truncated_calls": 0, "parse_ok": True,
         "finish_reason": "stop", "failures": [{"level": "main"}]},
        {"llm_calls": 1, "prompt_tokens": 120, "completion_tokens": 12, "cost_usd": 0.0,
         "latency_ms": 600, "retries": 1, "truncated_calls": 1, "parse_ok": False,
         "finish_reason": "length", "failures": []},
    ]
    meta = _merge_meta(accs, {"choose_id": "A", "ans_qa_words": {}, "ans_qa_sents": {}}, "task1")
    assert meta["llm_calls"] == 2
    assert meta["prompt_tokens"] == 220
    assert meta["retries"] == 1
    assert meta["truncated_calls"] == 1
    assert meta["parse_ok"] is True          # 任一成功即算
    assert meta["finish_reason"] == "length"  # 取最后一次
    assert meta["termination"] == "ok"
    assert meta["degraded"] is False
    assert len(meta["failures"]) == 1
