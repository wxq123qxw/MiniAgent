"""跨机一致性回归测试：指标实现不能依赖「这台机器装了什么库」。

背景（2026-11-02 一次真实跨机不一致）：完美预测控制组在本地与 GPU 实例上
跑出的 `perfect_metrics.json` 有 146 个字段，其中 8 个不一致。其中 6 个是预期的
（`pred_file` 路径、`transformers` 版本指纹），但有 2 个是真差异：

    task1.detail.rouge_words.rougeL   本地 1.0  |  服务器 0.0
    task1.detail.rouge_sents.rougeL   本地 1.0  |  服务器 0.0

根因：`rouge_l()` 优先用 `rouge_score` 库，而该库的默认分词器只保留 `a-z0-9`，
**纯中文会被整段清空** → target 与 prediction 都是空串 → LCS = 0 → F1 = 0。
本地环境恰好没装这个库，走内置的 jieba+LCS 实现得 1.0；服务器装了，得 0.0。

这类缺陷比「分数算错」更隐蔽：官方口径三项指标全对，坏掉的是扩展指标，
而且**只在装了该库的机器上坏**。所以这里把「实现里不出现按机器分支的指标来源」
钉死。
"""
from __future__ import annotations

import builtins
import sys

import pytest

import common


class TestRougeLDeterminism:
    ZH = "旧说犀牛有神异，角中有白纹如线，直通两头"

    def test_identical_chinese_scores_one(self):
        """完全相同的中文文本，ROUGE-L 必须是 1.0。"""
        assert common.rouge_l(self.ZH, self.ZH) == pytest.approx(1.0, abs=1e-9)

    def test_result_independent_of_rouge_score_availability(self):
        """无论 rouge_score 装没装，结果必须一样。"""
        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "rouge_score" or name.startswith("rouge_score."):
                raise ImportError("模拟未安装 rouge_score")
            return real_import(name, *args, **kwargs)

        baseline = common.rouge_l(self.ZH, self.ZH)
        builtins.__import__ = blocked
        sys.modules.pop("rouge_score", None)
        try:
            assert common.rouge_l(self.ZH, self.ZH) == pytest.approx(baseline, abs=1e-9)
        finally:
            builtins.__import__ = real_import

    def test_no_rouge_score_dependency_in_source(self):
        """实现里不得再出现按机器分支的 rouge_score 调用。"""
        src = common.__file__
        with open(src, encoding="utf-8") as f:
            body = f.read()
        assert "rouge_scorer" not in body, (
            "rouge_l 不应再走 rouge_score：其默认分词器不支持中文，会造成跨机不一致"
        )

    def test_partial_overlap_between_zero_and_one(self):
        half = "旧说犀牛有神异"
        v = common.rouge_l(half, self.ZH)
        assert 0.0 < v < 1.0, f"部分重合应落在 (0,1)，实际 {v}"

    def test_disjoint_scores_zero(self):
        # 注意：不能用含相同虚词的两句话，jieba 切分后仍可能共享 token（如「的」），
        # LCS > 0 就不是 0 了。这里用完全不同的字面量。
        assert common.rouge_l("甲乙丙丁", "戊己庚辛") == 0.0
