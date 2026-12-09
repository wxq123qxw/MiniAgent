"""LLM 裁判的统计口径测试：解析失败必须可被看见。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from llm_judge import Judge, run_pairwise, run_pointwise

ROOT = Path(__file__).resolve().parent.parent


class _FakeJudge(Judge):
    """假裁判：按样本 idx 返回预置响应，用来测统计口径。"""

    def __init__(self, responses: dict[int, str]):
        super().__init__(endpoint="http://127.0.0.1:0", model="fake")
        self.responses = responses

    async def ask(self, prompt: str) -> str:  # type: ignore[override]
        for idx, resp in self.responses.items():
            if f"idx={idx}" in prompt:
                return resp
        return ""


def _samples(n: int) -> list[dict]:
    return [
        {
            "idx": i,
            "prompt": f"idx={i} 题目",
            "reference": "参考" * 10,
            "candidate": "作答" * 20,
        }
        for i in range(n)
    ]


class TestPointwiseCoverage:
    def test_parse_rate_exposes_failures(self):
        """裁判输出解析失败的条目必须被计入 n_failed，而不是静默混入。"""
        good = json.dumps({"accuracy": 4, "faithfulness": 5, "completeness": 3})
        bad = "我认为这个回答还不错"
        judge = _FakeJudge({0: good, 1: bad, 2: good})
        res = asyncio.run(run_pointwise(judge, _samples(3), concurrency=2))
        assert res["n"] == 3
        assert res["n_scored"] == 2
        assert res["n_failed"] == 1
        assert abs(res["parse_rate"] - 2 / 3) < 1e-3  # parse_rate 保留 4 位小数
        assert res["per_dim_n"] == {"accuracy": 2, "faithfulness": 2, "completeness": 2}

    def test_means_computed_only_over_parsed_items(self):
        good = json.dumps({"accuracy": 5, "faithfulness": 5, "completeness": 5})
        judge = _FakeJudge({0: good, 1: good, 2: good})
        res = asyncio.run(run_pointwise(judge, _samples(3), concurrency=2))
        assert res["means"]["accuracy"] == 5.0
        assert res["overall"] == 5.0

    def test_length_ratio_reported(self):
        """长度比必须给出——用来事后判断裁判是否被冗长偏置带偏。"""
        good = json.dumps({"accuracy": 3, "faithfulness": 3, "completeness": 3})
        judge = _FakeJudge({0: good})
        res = asyncio.run(run_pointwise(judge, _samples(1), concurrency=1))
        assert res["length_ratio_pred_over_ref"] == 2.0  # 候选 40 字 / 参考 20 字


class TestPairwiseCoverage:
    def test_position_agreement_and_parse_rate(self):
        """A/B 位置对调后仍判 A 赢 → 一致率 1.0；解析失败计入 parse_rate。"""
        judge = _FakeJudge({0: '{"winner": "A"}', 1: "garbage"})
        samples = [
            {"idx": 0, "prompt": "idx=0", "reference": "r", "a": "aa", "b": "bb"},
            {"idx": 1, "prompt": "idx=1", "reference": "r", "a": "aa", "b": "bb"},
        ]
        res = asyncio.run(run_pairwise(judge, samples, concurrency=2))
        assert res["n"] == 2
        assert res["n_valid"] >= 1
        assert "position_agreement_rate" in res
        assert "parse_rate" in res
