"""评分器的金标/预测对齐守卫测试。

背景：2026-11-02 发现一个会污染最终分数的隐患——官方测试集的 task1 **没有
`ans_*` 金标**（参考答案由主办方私有持有），task2 的验证集金标只有 20 条且
idx 为 0–19。若直接拿验证集金标去配测试集预测，idx 0–19 会「配上」但
**根本不是同一批数据**，产出一个看起来正常、实则毫无意义的分数。

对策：
1. `score.py --split test` 明确把 task1 标为不可评，task2 改用 125 条人工标注；
2. 每个指标产物都带 `coverage`（预测数 / 金标数 / 实际配对数），错配立刻可见。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from score import score_task1, score_task2, summarize

ROOT = Path(__file__).resolve().parent.parent


class TestCoverageSelfReport:
    def test_task1_coverage_reports_matching(self):
        gold = json.loads((ROOT / "artifacts" / "dev_task1.json").read_text(encoding="utf-8"))["records"]
        preds = [
            {
                "idx": r["idx"],
                "ans_qa_words": r["ans_qa_words"],
                "ans_qa_sents": r["ans_qa_sents"],
                "choose_id": r["choose_id"],
            }
            for r in gold
        ]
        out = score_task1(preds, gold, with_bert=False, with_sensitivity=False)
        cov = out["coverage"]
        assert cov["n_predictions"] == cov["n_gold_records"] == cov["n_matched_records"]

    def test_task1_coverage_exposes_mismatch(self):
        """预测与金标对不上时，coverage 必须把比例暴露出来。"""
        gold = json.loads((ROOT / "artifacts" / "dev_task1.json").read_text(encoding="utf-8"))["records"]
        preds = [
            {"idx": i, "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": "A"}
            for i in range(327)  # 327 条测试集预测
        ]
        out = score_task1(preds, gold, with_bert=False, with_sensitivity=False)
        cov = out["coverage"]
        assert cov["n_predictions"] == 327
        assert cov["n_gold_records"] == 31
        assert cov["n_matched_records"] == 31
        assert cov["n_matched_records"] != cov["n_predictions"]


class TestSummarizeUnavailableTask1:
    def test_task1_unavailable_is_not_silently_zero(self):
        payload = {
            "task1": {"available": False, "reason": "测试集无 ans_* 金标"},
            "task2": {"Task2_score": 0.75, "flag_acc": 0.85, "answer_bertscore": 0.65},
        }
        s = summarize(payload)
        assert s["Task1_score"] is None
        assert s["Score_2task"] is None
        assert "无 ans_* 金标" in s["Task1_unavailable_reason"]
        assert s["Task2_score"] == 0.75


class TestSplitTestMode:
    def test_split_test_marks_task1_unavailable_and_scores_task2_on_125(self):
        """用测试集形态的预测跑 --split test：task1 不可评，task2 用 125 条标注。"""
        test_items = json.loads((ROOT / "data" / "test_task2.json").read_text(encoding="utf-8"))
        labels = json.loads(
            (ROOT / "artifacts" / "task2_labels.json").read_text(encoding="utf-8")
        )["records"]
        # 造一份「全部预测为 0」的测试集预测
        preds = {
            "task1": [
                {"idx": i, "ans_qa_words": {}, "ans_qa_sents": {}, "choose_id": ""}
                for i in range(327)
            ],
            "task2": [{"idx": it["idx"], "flag": 0, "answer": ""} for it in test_items],
        }
        tmp_pred = ROOT / "_pull" / "_align_test_pred.json"
        tmp_pred.parent.mkdir(parents=True, exist_ok=True)
        tmp_pred.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
        try:
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "src" / "score.py"),
                    "--pred", str(tmp_pred),
                    "--split", "test",
                    "--out", str(ROOT / "_pull" / "_align_test_metrics.json"),
                    "--no-bert", "--no-sensitivity", "--force",
                ],
                capture_output=True, text=True, encoding="utf-8",
                cwd=str(ROOT), timeout=300,
            )
            assert res.returncode == 0, res.stderr[-2000:]
            m = json.loads((ROOT / "_pull" / "_align_test_metrics.json").read_text(encoding="utf-8"))
            assert m["task1"]["available"] is False
            assert m["task1"]["n_predictions"] == 327
            # task2 必须用 125 条标注（不是 20 条 dev）
            assert m["task2"]["coverage"]["n_gold_records"] == 125
            assert m["task2"]["coverage"]["n_matched_records"] == 125
            assert m["task2"]["coverage"]["n_predictions"] == 125
            assert "125 条人工标注" in m["task2"]["gold_source"]
        finally:
            for p in (tmp_pred, ROOT / "_pull" / "_align_test_metrics.json"):
                if p.exists():
                    p.unlink()
