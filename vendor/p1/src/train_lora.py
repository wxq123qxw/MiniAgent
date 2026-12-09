"""LoRA 监督微调脚本。

三个关键实现点：
1. **标签掩码**：只监督 assistant 段。用 apply_chat_template 分别渲染
   “到用户消息为止”和“完整对话”，把前者的 token 位置置 -100。
2. **显存预算**：Qwen2.5-7B 以 bf16 加载约 15.2GB，LoRA 只训练低秩旁路，
   在 24GB 的 4090 上可以不引入 4-bit 量化直接训练（QLoRA 留作 OOM 时的备选）。
3. **逐 epoch 快照**：每个 epoch 存一份 adapter，中断后从最近快照恢复，
   也便于按 epoch 做早停选择。
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from common import (
    ARTIFACTS_DIR,
    CONFIG_DIR,
    LOG,
    RUN_DIR,
    read_jsonl,
    write_json,
)

#: 三组超参。组 C 来自同数据集公开获胜方案的实际配置，作为经验锚点。
LORA_GROUPS: dict[str, dict[str, Any]] = {
    "A": {
        "r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "learning_rate": 1e-4, "num_train_epochs": 2, "max_len": 1024,
    },
    "B": {
        "r": 32, "lora_alpha": 64, "lora_dropout": 0.05,
        "learning_rate": 1e-4, "num_train_epochs": 3, "max_len": 1024,
    },
    "C": {
        "r": 64, "lora_alpha": 128, "lora_dropout": 0.05,
        "learning_rate": 2e-4, "num_train_epochs": 3, "max_len": 1024,
    },
}

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_dataset(tokenizer, samples: list[dict[str, Any]], max_len: int):
    """把 messages 样本转成带标签掩码的 token 序列。"""
    from datasets import Dataset

    features = {"input_ids": [], "labels": [], "attention_mask": []}
    dropped = 0
    for sample in samples:
        messages = sample["messages"]
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(messages, tokenize=False)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(
            full_text, add_special_tokens=False, truncation=True, max_length=max_len
        )["input_ids"]
        if len(full_ids) <= len(prompt_ids):
            dropped += 1
            continue
        labels = list(full_ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = -100
        features["input_ids"].append(full_ids)
        features["labels"].append(labels)
        features["attention_mask"].append([1] * len(full_ids))
    LOG.info("数据集: %d 条, 丢弃超长 %d 条", len(features["input_ids"]), dropped)
    lengths = [len(x) for x in features["input_ids"]]
    if lengths:
        LOG.info(
            "序列长度: 均值 %.0f, 中位 %d, 最长 %d, 超长占比 %.1f%%",
            sum(lengths) / len(lengths),
            sorted(lengths)[len(lengths) // 2],
            max(lengths),
            100 * sum(1 for x in lengths if x >= max_len) / len(lengths),
        )
    return Dataset.from_dict(features)


def build_training_arguments(
    out_dir: str,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    num_samples: int,
):
    """构造 TrainingArguments。

    warmup 的跨版本处理：transformers **v5 移除了 `TrainingArguments.warmup_ratio`**
    （只剩 `warmup_steps`），而在 4.x 里 `warmup_ratio` 与 `warmup_steps` 互斥
    （同时传会直接报错）。因此这里统一自己把比例换算成步数、只传 `warmup_steps`
    ——该参数在 4.x 与 5.x 中都存在，是唯一的兼容写法。

    步数算法与 HF Trainer 内部一致：`len(dataloader) // gradient_accumulation_steps`。
    """
    from transformers import TrainingArguments

    len_dataloader = math.ceil(num_samples / max(1, args.per_device_batch_size))
    steps_per_epoch = max(1, len_dataloader // max(1, args.gradient_accumulation_steps))
    total_steps = max(1, steps_per_epoch * cfg["num_train_epochs"])
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    LOG.info(
        "调度器: 样本 %d, 每 epoch %d 步, 总步数 %d, warmup %d 步 (%.1f%%)",
        num_samples,
        steps_per_epoch,
        total_steps,
        warmup_steps,
        100 * warmup_steps / total_steps,
    )

    return TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=getattr(args, "max_steps", -1),
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        save_total_limit=cfg["num_train_epochs"],
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA 微调")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--data", default=str(ARTIFACTS_DIR / "sft_train.jsonl"))
    ap.add_argument("--group", default="B", choices=sorted(LORA_GROUPS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--output-dir", default=str(RUN_DIR))
    ap.add_argument("--per-device-batch-size", type=int, default=1)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=16)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--merge", action="store_true", help="训练后合并权重并导出完整模型")
    ap.add_argument("--merge-only", default=None, help="跳过训练，直接合并指定 adapter 目录")
    ap.add_argument("--dry-run", action="store_true", help="只构建数据集并打印统计")
    ap.add_argument(
        "--max-len",
        type=int,
        default=0,
        help="覆盖该组的 max_len（0 表示用组内默认）；显存不足时下调重试",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="限制优化步数（-1 为不限制）；用于正式训练前的冒烟测试",
    )
    args = ap.parse_args()

    from transformers import AutoTokenizer, Trainer, set_seed

    set_seed(args.seed)
    cfg = LORA_GROUPS[args.group]
    max_len = args.max_len if args.max_len > 0 else cfg["max_len"]
    if max_len != cfg["max_len"]:
        LOG.info("max_len 由组内默认 %d 改为 %d", cfg["max_len"], max_len)
    tag = args.out or f"lora_{args.group}"
    out_dir = Path(args.output_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.merge_only:
        _merge(args.base_model, args.merge_only, out_dir / "merged")
        return

    samples = read_jsonl(Path(args.data))
    LOG.info("载入样本 %d 条", len(samples))
    ds = build_dataset(tokenizer, samples, max_len)
    if args.dry_run:
        LOG.info("dry-run 结束，未启动训练")
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=cfg["r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    LOG.info(
        "可训练参数 %.2fM / %.2fM (%.4f%%)",
        trainable / 1e6, total / 1e6, 100 * trainable / total,
    )

    targs = build_training_arguments(str(out_dir), cfg, args, len(ds))

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
    )
    result = trainer.train()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "group": args.group,
        "config": cfg,
        "target_modules": TARGET_MODULES,
        "samples": len(ds),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_ratio": round(trainable / total, 6),
        "metrics": result.metrics,
        "adapter_dir": str(adapter_dir),
        "base_model": args.base_model,
    }
    write_json(out_dir / "summary.json", summary, force=True)
    LOG.info("训练完成，adapter 已保存到 %s", adapter_dir)

    if args.merge:
        _merge(args.base_model, str(adapter_dir), out_dir / "merged")


def _merge(base_model: str, adapter_dir: str, out_path: Path) -> None:
    """把 LoRA 旁路合并进基座权重，导出普通 HF 模型供 vLLM 直接加载。"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    LOG.info("合并 %s -> %s", adapter_dir, out_path)
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    merged = PeftModel.from_pretrained(base, adapter_dir)
    merged = merged.merge_and_unload()
    out_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_path), safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model, trust_remote_code=True).save_pretrained(
        str(out_path)
    )
    LOG.info("合并完成: %s", out_path)


if __name__ == "__main__":
    main()
