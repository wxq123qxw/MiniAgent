#!/usr/bin/env bash
# LLM 裁判辅助评测（不计入官方口径总分）。
#
# 用法：bash tools/run_judge.sh <lora组> [裁判模型路径]
#
# 裁判模型必须与被测模型（Qwen2.5）**不同家族**，否则存在自我增强偏置。
# 默认用 Yi-1.5-9B-Chat（01.AI，与阿里 Qwen 不同家族，中文能力强）。
#
# 裁判在**验证集**上跑（唯一有金标的地方）：
#   pointwise：零样本 vs 微调，各自对照金标打 1–5 分（准确性/忠实性/完整度）
#   pairwise ：零样本(A) vs 微调(B) 互换位置各评一次 → 胜率 + 位置一致率
# 位置一致率是裁判自身可靠性的体检指标：低于 0.7 说明裁判判别力不足，
# 此时 pointwise 分数只能当参考，不能当结论。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
GROUP="${1:-A}"
JUDGE_MODEL="${2:-$ROOT/models/Yi-1.5-9B-Chat}"
PORT="${JUDGE_PORT:-8100}"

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

PRED_FINAL="$ROOT/preds/lora_$GROUP/predictions.json"
PRED_ZERO="$ROOT/preds/zero_shot/predictions.json"

for f in "$PRED_FINAL" "$PRED_ZERO"; do
    if [ ! -f "$f" ]; then
        echo "缺少预测文件: $f" >&2
        exit 1
    fi
done

echo "=== 起裁判服务（$JUDGE_MODEL，端口 $PORT）==="
# 裁判模型不是 Qwen，显存需求不同：9B bf16 ≈ 18GB，util 给到 0.92
pkill -f "vllm serve" 2>/dev/null || true
sleep 4
echo "等待显存释放..."
for i in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "${used:-99999}" -lt 2000 ]; then
        echo "显存已释放（${used} MiB）"
        break
    fi
    sleep 3
done
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
setsid nohup "$ROOT/env/bin/vllm" serve "$JUDGE_MODEL" \
    --served-model-name judge \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.92 \
    --dtype bfloat16 \
    --port "$PORT" \
    --enforce-eager \
    > "$ROOT/logs/vllm_judge.log" 2>&1 < /dev/null &
sleep 150
if ! curl -s -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "裁判服务未就绪，日志：" >&2
    tail -25 "$ROOT/logs/vllm_judge.log" >&2
    exit 1
fi
echo "裁判服务就绪"

ENDPOINT="http://127.0.0.1:$PORT"

echo "=== pointwise：微调组 $GROUP ==="
python src/llm_judge.py --endpoint "$ENDPOINT" --model judge \
    --pred "$PRED_FINAL" --mode pointwise --concurrency 8 \
    --out "$ROOT/reports/judge_pointwise_lora_$GROUP.json" --force

echo "=== pointwise：零样本基线 ==="
python src/llm_judge.py --endpoint "$ENDPOINT" --model judge \
    --pred "$PRED_ZERO" --mode pointwise --concurrency 8 \
    --out "$ROOT/reports/judge_pointwise_zero_shot.json" --force

echo "=== pairwise：零样本(A) vs 微调(B)，含位置一致率 ==="
python src/llm_judge.py --endpoint "$ENDPOINT" --model judge \
    --pred "$PRED_ZERO" --pred-b "$PRED_FINAL" --mode pairwise --concurrency 8 \
    --out "$ROOT/reports/judge_pairwise_zero_vs_lora_$GROUP.json" --force

echo "=== 裁判结果汇总 ==="
python - "$ROOT/reports" "$GROUP" <<'PY'
import json, sys
from pathlib import Path
rep, group = Path(sys.argv[1]), sys.argv[2]
for name in [f"judge_pointwise_lora_{group}.json",
             "judge_pointwise_zero_shot.json",
             f"judge_pairwise_zero_vs_lora_{group}.json"]:
    p = rep / name
    if not p.exists():
        print(f"  {name}: 缺失")
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("mode") == "pointwise":
        print(f"  {name}: n={m['n']} overall={m['overall']} "
              f"means={m['means']} 长度比={m['length_ratio_pred_over_ref']}")
    else:
        print(f"  {name}: n_valid={m['n_valid']} score_a={m['score_a']} "
              f"位置一致率={m['position_agreement_rate']}")
PY

echo "=== 停止裁判服务 ==="
pkill -f "vllm serve" 2>/dev/null || true
echo "完成"
