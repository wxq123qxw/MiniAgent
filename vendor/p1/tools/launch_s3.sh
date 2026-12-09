#!/usr/bin/env bash
# 解包最新上传的 poetry-eval.tar.gz 并启动 S3 三组 LoRA 训练（后台）。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"

find /mnt/data -maxdepth 2 -name 'poetry-eval.tar.gz' -exec tar -xzf {} -C /mnt/data \;
chmod +x "$ROOT"/tools/*.sh 2>/dev/null || true

cd "$ROOT"
export BASE_MODEL="$ROOT/models/Qwen2.5-7B-Instruct"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

bash tools/run_stage.sh s3
