"""评分器测试：聚合公式回归、完美预测控制、提交结构。"""
import json
from pathlib import Path

import pytest

from common import ARTIFACTS_DIR, DATA_DIR, ROOT, load_data
from make_submission import build_task1, build_task2
from score import (
    PUBLISHED_ROWS,
    assert_published_aggregation,
    compute_bleu,
    score_task1,
    summarize,
    taskB_score,
    total_score,
)


class TestAggregation:
    def test_published_rows_reproduce(self):
        results = assert_published_aggregation()
        assert len(results) == 2

    def test_taskB_formula(self):
        assert abs(taskB_score(0.230, 0.241, 0.873, 0.911) - 0.5638) < 1e-3
        assert abs(taskB_score(0.306, 0.275, 0.880, 0.867) - 0.5820) < 1e-3

    def test_total_formula(self):
        assert abs(total_score(0.771, 0.5638) - 0.6674) < 1e-3

    def test_regression_raises_on_bad_row(self):
        from score import PUBLISHED_ROWS as rows

        broken = dict(rows[0])
        broken["taskB"] = 0.9
        import score as score_mod

        original = score_mod.PUBLISHED_ROWS
        score_mod.PUBLISHED_ROWS = [broken]
        try:
            with pytest.raises(AssertionError):
                score_mod.assert_published_aggregation()
        finally:
            score_mod.PUBLISHED_ROWS = original


class TestBleu:
    def test_identical_corpus_is_one(self):
        # BLEU-4 需要语料里有四字组，句子太短时语料级 BLEU 合法地为 0，
        # 这里用与真实释义相当的短句长度
        got = compute_bleu(["烟笼寒水月笼沙", "夜泊秦淮近酒家"], ["烟笼寒水月笼沙", "夜泊秦淮近酒家"])
        assert got["score"] == 1.0
        assert got["signature"] and "tok:zh" in got["signature"]

    def test_empty(self):
        got = compute_bleu([], [])
        assert got["score"] == 0.0


class TestScoring:
    def test_perfect_prediction_scores_one(self):
        payload = json.loads(
            (ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8")
        )
        records = payload["records"]
        preds = [
            {
                "idx": r["idx"],
                "ans_qa_words": r["ans_qa_words"],
                "ans_qa_sents": r["ans_qa_sents"],
                "choose_id": r["choose_id"],
            }
            for r in records
        ]
        got = score_task1(preds, records, with_bert=False, with_sensitivity=False)
        assert got["bleu_words"] == 1.0
        assert got["bleu_sents"] == 1.0
        assert got["emo_acc"] == 1.0
        # 没有 BERTScore 时 word/sent 分只能是 BLEU 的一半
        assert abs(got["word_score"] - 0.5) < 1e-6

    def test_empty_prediction_scores_zero(self):
        payload = json.loads(
            (ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8")
        )
        records = payload["records"]
        preds = [
            {
                "idx": r["idx"],
                "ans_qa_words": {k: "" for k in r["ans_qa_words"]},
                "ans_qa_sents": {k: "" for k in r["ans_qa_sents"]},
                "choose_id": "",
            }
            for r in records
        ]
        got = score_task1(preds, records, with_bert=False, with_sensitivity=False)
        assert got["bleu_words"] == 0.0
        assert got["emo_acc"] == 0.0

    def test_summary_joins_two_tasks(self):
        payload = {
            "task1": {"Task1_score": 0.7, "word_score": 0.6, "sent_score": 0.6, "emo_acc": 0.9},
            "task2": {"Task2_score": 0.6, "flag_acc": 0.8, "answer_bertscore": 0.4},
        }
        s = summarize(payload)
        assert s["Task1_score"] == 0.7
        assert abs(s["Score_2task"] - 0.65) < 1e-9


class TestBertScoreCompat:
    """bert_score<=0.3.12 在 transformers v5 下处理空串预测会抛 AttributeError。

    模型对某个词条/诗句漏答时必然产生空预测，这条路径必须能跑通，
    否则真实推理结果一旦有漏答，整个评测就崩在打分阶段。
    """

    def test_patch_is_idempotent(self):
        from score import patch_bertscore_compat

        first = patch_bertscore_compat()
        second = patch_bertscore_compat()
        assert first in {"patched-empty-branch", "already-patched"}
        assert second == "already-patched"

    def test_empty_prediction_does_not_crash(self):
        pytest.importorskip("bert_score")
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained("bert-base-chinese")
        except Exception as exc:  # 模型不可用时跳过，不阻塞主流程
            pytest.skip(f"bert-base-chinese 不可用，跳过：{exc}")
        if hasattr(tok, "build_inputs_with_special_tokens"):
            pytest.skip("transformers v4：该 API 存在，补丁分支不触发")

        from score import compute_bertscore

        got = compute_bertscore(
            ["", "春风又绿江南岸"], ["春风又绿江南岸", "春风又绿江南岸"], device="cpu"
        )
        assert got["n"] == 2
        assert 0.0 <= got["f1"] <= 1.0


class TestPerfectControlArtifact:
    """完美预测控制组必须覆盖验证集的全部键。

    历史缺陷：dev_task1.json 重建后 perfect_predictions.json 未同步，缺失键被
    评分器补成空串，控制组悄悄失真而无人察觉。
    """

    def test_perfect_predictions_cover_all_gold_keys(self):
        gold = json.loads(
            (ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8")
        )["records"]
        pred_path = ARTIFACTS_DIR / "tests" / "perfect_predictions.json"
        if not pred_path.exists():
            pytest.skip("完美预测控制组尚未生成")
        preds = {
            p["idx"]: p
            for p in json.loads(pred_path.read_text(encoding="utf-8"))["task1"]
        }
        missing = 0
        for g in gold:
            p = preds.get(g["idx"], {})
            missing += len(set(g["ans_qa_words"]) - set(p.get("ans_qa_words") or {}))
            missing += len(set(g["ans_qa_sents"]) - set(p.get("ans_qa_sents") or {}))
        assert missing == 0


class TestSubmission:
    def test_task1_structure(self):
        items = load_data("test_task1.json")
        preds = []
        for it in items[:3]:
            preds.append(
                {
                    "idx": it["idx"],
                    "ans_qa_words": {w: "释义" for w in it["qa_words"]},
                    "ans_qa_sents": {s: "译文" for s in it["qa_sents"]},
                    "choose_id": "A",
                }
            )
        got = build_task1(preds, items)
        assert len(got) == len(items)
        assert list(got[0].keys()) == ["idx", "ans_qa_words", "ans_qa_sents", "choose_id"]
        assert set(got[0]["ans_qa_words"]) == set(items[0]["qa_words"])

    def test_task2_flag_zero_clears_answer(self):
        items = load_data("test_task2.json")[:2]
        preds = [{"idx": items[0]["idx"], "flag": 0, "answer": "不该出现的释义"}]
        got = build_task2(preds, items)
        assert got[0]["answer"] == ""
        assert got[0]["flag"] == 0

    def test_task2_invalid_flag_becomes_zero(self):
        items = load_data("test_task2.json")[:1]
        got = build_task2([{"idx": items[0]["idx"], "flag": 7, "answer": "x"}], items)
        assert got[0]["flag"] == 0
