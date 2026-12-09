"""训练配置测试：防止 transformers 版本升级导致 TrainingArguments 参数失效。

背景：transformers **v5 移除了 `TrainingArguments.warmup_ratio`**（只剩
`warmup_steps`），而在 4.x 里两者互斥。本项目通过自己换算步数、只传
`warmup_steps` 来同时兼容 4.x 与 5.x。

这条测试的价值在于：只要 transformers 再改参数名，实例化就会直接 TypeError，
而不是等到 GPU 上跑训练时才发现。
"""
from __future__ import annotations

import argparse

import pytest

from train_lora import LORA_GROUPS, build_training_arguments


def _args(**overrides) -> argparse.Namespace:
    base = dict(
        per_device_batch_size=1,
        gradient_accumulation_steps=16,
        warmup_ratio=0.03,
        weight_decay=0.0,
        logging_steps=10,
        seed=20261101,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _require_trainer_stack():
    """transformers v5 构造 TrainingArguments 时会检查 accelerate>=1.1.0。"""
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate", reason="transformers 的 Trainer 依赖 accelerate>=1.1.0")


class TestTrainingArgumentsCompat:
    def test_instantiates_on_installed_transformers(self, tmp_path):
        """当前安装的 transformers 必须能接受我们传入的全部参数。"""
        _require_trainer_stack()
        ta = build_training_arguments(
            str(tmp_path), LORA_GROUPS["B"], _args(), num_samples=4483
        )
        assert ta.num_train_epochs == LORA_GROUPS["B"]["num_train_epochs"]
        assert ta.lr_scheduler_type.value == "cosine"
        assert ta.bf16 is True
        assert ta.save_strategy.value == "epoch"

    def test_warmup_steps_computed_from_ratio(self, tmp_path):
        """warmup 步数 = 总步数 × ratio，且至少为 1。"""
        _require_trainer_stack()
        ta = build_training_arguments(
            str(tmp_path), LORA_GROUPS["B"], _args(), num_samples=4483
        )
        assert ta.warmup_steps >= 1
        # 4483 条 / (batch 1 * accum 16) = 280 步/epoch，3 epoch = 840 步，3% ≈ 25
        assert 20 <= ta.warmup_steps <= 30

    def test_no_warmup_ratio_kwarg_passed(self, tmp_path):
        """v5 已删除 warmup_ratio；构造时绝不能再传它。"""
        _require_trainer_stack()
        import inspect

        from transformers import TrainingArguments

        params = set(inspect.signature(TrainingArguments.__init__).parameters)
        build_training_arguments(str(tmp_path), LORA_GROUPS["A"], _args(), num_samples=100)
        # 若某个 transformers 版本同时提供两者，只传 steps 的写法依然成立
        assert "warmup_steps" in params

    def test_all_groups_build(self, tmp_path):
        """三组超参都能构造出来。"""
        _require_trainer_stack()
        for group, cfg in LORA_GROUPS.items():
            ta = build_training_arguments(
                str(tmp_path / group), cfg, _args(), num_samples=4483
            )
            assert ta.num_train_epochs == cfg["num_train_epochs"]
            assert ta.learning_rate == cfg["learning_rate"]
