#!/usr/bin/env bash
# S4/S5 收尾流水线：起最优组的合并权重 → 全量推理（测试集）→ 评测 → 生成提交文件。
#
# 用法：bash tools/run_final.sh <lora组> [lookup]
#   lora组: A | B | C
#   lookup: 空（默认，关查表）| lookup（开查表）
#
# 注意：测试集 task1 **没有金标**，本地无法给 task1 打分；
#      task2 用我们的人工标注（轨道 B）评分。task1 的结论性分数来自验证集（轨道 A）。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
GROUP="${1:-A}"
LOOKUP="${2:-}"
MERGED="$ROOT/runs/lora_$GROUP/merged"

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

if [ ! -d "$MERGED" ]; then
    echo "找不到合并权重: $MERGED" >&2
    exit 1
fi

TAG="final_${GROUP}"
[ -n "$LOOKUP" ] && TAG="${TAG}_lookup"

echo "=== 切服务到 $MERGED ==="
bash tools/start_vllm.sh "$MERGED" "$ROOT/logs/vllm_final_${GROUP}.log"
bash tools/wait_vllm.sh "$ROOT/logs/vllm_final_${GROUP}.log" 480

echo "=== 全量推理（测试集 327 + 125），tag=$TAG ==="
if [ -n "$LOOKUP" ]; then
    python src/infer.py --tag "$TAG" --mode strict --split test --endpoint http://127.0.0.1:8000 --use-lookup --fresh
else
    python src/infer.py --tag "$TAG" --mode strict --split test --endpoint http://127.0.0.1:8000 --fresh
fi

echo "=== 评测（--split test：task1 无金标标记不可评；task2 用 125 条人工标注） ==="
# --answer-refs：官方测试集 task2 的参考答案私有持有，人工标注只有 flag + reason。
# 用人工 reason 作参考答案代理，答案相似度才有可解释值（口径见 score.py 与技术报告）。
python src/score.py --pred "preds/$TAG/predictions.json" --out "reports/metrics_$TAG.json" \
    --split test --answer-refs artifacts/task2_answer_refs.json --force

echo "=== 生成提交文件 ==="
python src/make_submission.py --pred "preds/$TAG/predictions.json" --out "submit_$TAG.json" --force

echo "=== 完成：$TAG ==="
ls -l "submit_$TAG.json" "reports/metrics_$TAG.json"
