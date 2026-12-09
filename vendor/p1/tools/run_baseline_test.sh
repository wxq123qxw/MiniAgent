#!/usr/bin/env bash
# 测试集零样本基线（轨道 B 对照组）。
#
# 用途：S4/S5 交付的是微调后的模型，报告里需要一条**同口径的零样本基线**，
# 否则「微调在测试集上到底赢了多少」没有答案。
#
# 与 S0 的零样本基线不同：那是验证集（31 首，用于口径校验）；
# 这里是官方测试集（327 + 125 条），用于轨道 B 的横向对比。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/env.sh" >/dev/null 2>&1 || true
export PATH="$ROOT/env/bin:$PATH"
export PYTHONPATH="$ROOT/src"
export PYTHONIOENCODING=utf-8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT="$ROOT/vllm_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TAG="final_zero_shot"
BASE="$ROOT/models/Qwen2.5-7B-Instruct"

echo "=== 切服务到基座模型 ==="
bash tools/start_vllm.sh "$BASE" "$ROOT/logs/vllm_base_test.log"
bash tools/wait_vllm.sh "$ROOT/logs/vllm_base_test.log" 480

echo "=== 全量推理（测试集 327 + 125），tag=$TAG ==="
python src/infer.py --tag "$TAG" --mode strict --split test --endpoint http://127.0.0.1:8000 --fresh

echo "=== 评测（--split test + 参考答案代理） ==="
python src/score.py --pred "preds/$TAG/predictions.json" --out "reports/metrics_$TAG.json" \
    --split test --answer-refs artifacts/task2_answer_refs.json --force

echo "=== 完成 ==="
ls -l "reports/metrics_$TAG.json"
