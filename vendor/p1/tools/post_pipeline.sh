#!/usr/bin/env bash
# 流水线之后的一致性收尾：
#   1. 解包含修复的新代码包（rouge_l 修复 + score.py --answer-refs）
#   2. 用统一评分器重算 A/B/C（验证集）与两版 final（测试集）
#   3. 重跑完美控制组，与本地基准做跨机逐字段核对
#   4. 跑测试集零样本基线（轨道 B 的对照组）
set -uo pipefail

ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
TAR="$ROOT/../poetry-eval.tar.gz"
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

echo "########## 1. 解包新代码 ##########"
tar -xzf "$TAR" -C "$(dirname "$ROOT")"
echo "score.py 含 --answer-refs：$(grep -c 'answer-refs' "$ROOT/src/score.py")"
echo "common.py 含 rouge_scorer（应为 0）：$(grep -c 'rouge_scorer' "$ROOT/src/common.py")"

echo "########## 2. 统一重算（同一把尺子） ##########"
for g in A B C; do
    python src/score.py --pred "preds/lora_$g/predictions.json" \
        --out "reports/metrics_lora_$g.json" --split dev --force | tail -2
done
for tag in final_A final_A_lookup; do
    python src/score.py --pred "preds/$tag/predictions.json" \
        --out "reports/metrics_$tag.json" --split test \
        --answer-refs artifacts/task2_answer_refs.json --force | tail -2
done

echo "########## 3. 完美控制组（跨机核对） ##########"
bash tools/run_control.sh | tail -10
sha256sum "$ROOT/artifacts/tests/perfect_metrics.json"

echo "########## 4. 测试集零样本基线（轨道 B 对照） ##########"
bash tools/run_baseline_test.sh | tail -6

echo "########## 产物清单 ##########"
ls -l "$ROOT"/submit_*.json "$ROOT"/reports/metrics_*.json "$ROOT"/reports/judge_*.json 2>/dev/null
echo "完成时间：$(date)"
