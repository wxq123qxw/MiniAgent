#!/usr/bin/env bash
# S3 收尾脚本：统一评分口径 → 控制组对齐 → 四组显著性 → 启动完整收尾流水线。
#
# 用法（在 GPU 实例上）：
#     bash tools/finish_s3.sh            # 前置步骤同步跑，流水线后台启动
#     bash tools/finish_s3.sh --wait     # 流水线也同步等（用于调试）
#
# 前置条件：
#   1. /mnt/data/poetry-eval.tar.gz 已上传（含新版 src/score.py，带 coverage 与 --split）
#   2. S3 三组训练与评测均已完成（reports/metrics_lora_{A,B,C}.json 存在）
#
# 为什么要有「统一重算」这一步：
#   A/B/C 三组最初是用**旧版 score.py**评的（没有 coverage / --split 字段），
#   而测试集评分要用新版。两者计算逻辑相同、summary 数值一致，但产物结构不同。
#   为了让全部产物同源（同一把尺子），解包后用新版把三组验证集分数重算一遍。
set -uo pipefail

ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
TAR="$ROOT/../poetry-eval.tar.gz"
WAIT=0
[ "${1:-}" = "--wait" ] && WAIT=1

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

echo "########## 第 0 步：前置检查 ##########"
missing=0
for g in A B C; do
    [ -f "$ROOT/reports/metrics_lora_$g.json" ] || { echo "缺少 metrics_lora_$g.json" >&2; missing=1; }
done
[ -f "$TAR" ] || { echo "找不到代码包 $TAR" >&2; exit 1; }
[ "$missing" -eq 0 ] || { echo "S3 未全部完成，先不收尾" >&2; exit 1; }

echo "########## 第 1 步：解包新代码（保留 logs/preds/runs/env/models） ##########"
tar -xzf "$TAR" -C "$(dirname "$ROOT")"
echo "src/score.py 大小：$(stat -c%s "$ROOT/src/score.py")（新版应为 23414）"

echo "########## 第 2 步：用新评分器统一重算 A/B/C 的验证集分数 ##########"
for g in A B C; do
    echo "--- 组 $g ---"
    python src/score.py --pred "preds/lora_$g/predictions.json" \
        --out "reports/metrics_lora_$g.json" --split dev --force | tail -3
done

echo "########## 第 3 步：重跑完美预测控制组（与新 score.py 对齐） ##########"
bash tools/run_control.sh | tail -12 || { echo "控制组失败，先别往下走" >&2; exit 1; }
echo "控制组基准哈希（本地应为 a1cf7ec9…）："
sha256sum "$ROOT/artifacts/tests/perfect_metrics.json" 2>/dev/null || true

echo "########## 第 4 步：四组配对 bootstrap（含 C） ##########"
python tools/bootstrap_select.py --n 1000 --json reports/bootstrap_select.json | tail -30

echo "########## 第 5 步：完整收尾流水线（选型 → S4 两版 → S5 提交 → 裁判 → 汇总） ##########"
LOG="$ROOT/logs/run_final_all.log"
if [ "$WAIT" = "1" ]; then
    bash tools/run_final_all.sh 2>&1 | tee "$LOG"
else
    setsid nohup bash tools/run_final_all.sh > "$LOG" 2>&1 < /dev/null &
    echo "已在后台启动，日志：$LOG"
fi

echo "########## 产物清单 ##########"
ls -l "$ROOT"/submit_*.json "$ROOT"/reports/metrics_*.json "$ROOT"/reports/judge_*.json 2>/dev/null
echo "完成时间：$(date)"
