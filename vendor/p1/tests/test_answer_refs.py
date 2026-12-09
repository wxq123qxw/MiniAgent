"""参考答案代理（--answer-refs）的口径回归测试。

背景（2026-11-02）：官方 `test_task2.json` 只有诗句，参考答案由主办方私有持有。
我们为 125 条测试集人工标注了 `flag` 与 `reason`（一句话注解），**没有参考答案正文**。
于是官方 Task2 公式 `(flag_acc + answer_BERTScore) / 2` 在测试集上退化成
`Task2 = flag_acc / 2`（answer_BERTScore = 0，因为无可比对条目）——
这个数**不是模型能力分，而是尺子缺了一段**。

`tools/build_task2_refs.py` 把人工 `reason` 抽成参考答案代理，
`score.py --answer-refs` 用它补上答案相似度。这里钉死四条口径：

1. 不传代理时，答案相似度必须为 0 **且必须给出不可评原因**（不能静默）；
2. 传代理时，只有「金标 flag=1 且预测 flag=1」的条目才进入答案比对；
3. 代理来源必须写进产物，便于读者判断这是代理而不是官方答案；
4. 代理不得影响 flag_acc（flag 仍只由人工标注的 flag 决定）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from score import score_task2

ROOT = Path(__file__).resolve().parents[1]

GOLD = [
    {"idx": 0, "flag": 1, "reason": "陈后主《玉树后庭花》，亡国之音"},
    {"idx": 1, "flag": 1, "reason": "“青冢”用霍去病墓在茂陵"},
    {"idx": 2, "flag": 0},
    {"idx": 3, "flag": 1, "reason": "用李广难封典故"},
]
PREDS = [
    {"idx": 0, "flag": 1, "answer": "后庭花：即《玉树后庭花》，陈后主所作，被称亡国之音。"},
    {"idx": 1, "flag": 0, "answer": ""},          # flag 判错 → 不进答案比对
    {"idx": 2, "flag": 1, "answer": "误报"},       # 金标 flag=0 → 不进答案比对
    {"idx": 3, "flag": 1, "answer": "李广：汉代名将，匈奴称其为飞将军。"},
]


class TestAnswerRefs:
    def test_without_refs_answer_is_unavailable_with_reason(self):
        """不传代理时：答案相似度为 0，且必须写明不可评原因。"""
        out = score_task2(PREDS, GOLD, with_bert=False)
        assert out["answer_bertscore"] == 0.0
        assert out["counts"]["answers_compared"] == 0
        assert "answer_unavailable_reason" in out, "缺参考答案时必须显式说明原因"

    def test_with_refs_only_double_positive_entries_are_compared(self):
        """只有金标 flag=1 且预测 flag=1 的条目进入答案比对。"""
        out = score_task2(
            PREDS, GOLD, with_bert=False, answer_refs={"0": "亡国之音", "3": "飞将军"}
        )
        assert out["counts"]["answers_compared"] == 2
        assert out["counts"]["n_ref_from_annotation_proxy"] == 2

    def test_refs_do_not_change_flag_accuracy(self):
        """参考答案代理不得影响 flag_acc。"""
        a = score_task2(PREDS, GOLD, with_bert=False)
        b = score_task2(PREDS, GOLD, with_bert=False, answer_refs={"0": "x", "3": "y"})
        assert a["flag_acc"] == b["flag_acc"] == 0.5  # idx0 对、idx3 对、idx1 错、idx2 错

    def test_gold_answer_takes_priority_over_proxy(self):
        """金标自带 answer 时优先用金标，代理只在金标缺失时兜底。"""
        gold = [{"idx": 0, "flag": 1, "answer": "官方参考答案正文"}]
        preds = [{"idx": 0, "flag": 1, "answer": "候选答案"}]
        out = score_task2(
            preds, gold, with_bert=False, answer_refs={"0": "代理注解"}
        )
        assert out["counts"]["n_ref_from_annotation_proxy"] == 0


class TestAnswerRefsArtifact:
    def test_refs_artifact_shape(self):
        """代理文件结构固定：refs 映射 + counts + uncertain 名单。"""
        p = ROOT / "artifacts" / "task2_answer_refs.json"
        if not p.exists():
            pytest.skip("尚未生成 task2_answer_refs.json")
        blob = json.loads(p.read_text(encoding="utf-8"))
        assert "refs" in blob and "counts" in blob
        assert blob["counts"]["n_refs"] == len(blob["refs"])
        assert all(isinstance(v, str) and v.strip() for v in blob["refs"].values())
        # 代理只覆盖 flag=1 且非 uncertain 的条目
        labels = json.loads(
            (ROOT / "artifacts" / "task2_labels.json").read_text(encoding="utf-8")
        )
        recs = labels["records"]
        for rec in recs:
            idx = str(rec["idx"])
            if int(rec.get("flag", 0)) == 1 and not rec.get("uncertain"):
                assert idx in blob["refs"], f"idx={idx} 应有参考答案代理"
