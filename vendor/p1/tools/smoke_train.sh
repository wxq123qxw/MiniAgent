#!/usr/bin/env bash
# S3 冒烟测试：只跑几步，验证「加载模型 + LoRA + 前反向 + 显存」这条链是通的。
# 正式训练要 2–4 小时，不能让它在第 1 步就失败。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
BASE="${BASE_MODEL:-$ROOT/models/Qwen2.5-7B-Instruct}"
STEPS="${1:-6}"

cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/env.sh" >/dev/null 2>&1 || true
export PATH="$ROOT/env/bin:$PATH"
export PYTHONPATH="$ROOT/src"
export PYTHONIOENCODING=utf-8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# 训练必须独占显存
pkill -f "vllm serve" 2>/dev/null || true
sleep 10

echo "=== 冒烟测试：$STEPS 步（基座 $BASE）==="
nvidia-smi --query-gpu=memory.used --format=csv,noheader

python src/train_lora.py \
    --base-model "$BASE" \
    --group A \
    --out smoke_A \
    --max-steps "$STEPS" \
    2>&1 | tail -40

echo "=== 退出码 $? ==="
nvidia-smi --query-gpu=memory.used --format=csv,noheader
