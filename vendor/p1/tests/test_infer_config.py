"""推理配置的口径回归测试。

背景（2026-11-02 一次真实事故）：`infer.py` 的查表组件原来是
`--no-lookup`（argparse `store_false`），**默认值是开启**。于是 S0 零样本基线
也带着查表跑——模型一条都没答对，词条分全靠训练集词典兜底，拿到
`word_score=0.9719` 的假高分，而 `emo_acc=0.0`、`sent_score=0.0`。
若不是逐项核对，这个假分数会被当成「基线复现成功」。

这里把三条口径钉死，防止以后再被悄悄改回去。
"""
from __future__ import annotations

import pytest

import infer


class TestInferConfig:
    def test_lookup_is_off_by_default(self):
        """查表必须默认关闭：官方基线是纯零样本。"""
        assert infer.build_parser().parse_args([]).use_lookup is False, (
            "查表默认开启会让零样本基线拿到虚高词条分"
        )

    def test_lookup_requires_explicit_opt_in(self):
        args = infer.build_parser().parse_args(["--use-lookup"])
        assert args.use_lookup is True

    def test_max_tokens_matches_official_baseline(self):
        """官方 run.py 用 max_new_tokens=520，口径要一致。"""
        assert infer.build_parser().parse_args([]).max_tokens == 520

    def test_fresh_flag_exists(self):
        """需要重跑时应能显式清掉旧分片。"""
        assert infer.build_parser().parse_args(["--fresh"]).fresh is True
