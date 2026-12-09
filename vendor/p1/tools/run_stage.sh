#!/usr/bin/env bash
# 后台跑 run_all.sh 的某个阶段，结果写日志（SSH 断线不影响）。
# 用法：bash tools/run_stage.sh <stage> [等待秒数]
#   stage: env | data | s0 | s2 | s3 | s4 | s5 | all
set -uo pipefail

ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
STAGE="${1:-s0}"
WAIT="${2:-0}"
LOG="$ROOT/logs/stage_${STAGE}.log"

cd "$ROOT"
# 必须 source env.sh：它把 $ROOT/env/bin 加进 PATH，否则脚本里调用
# `python` 会报 "python: command not found"。
# shellcheck disable=SC1091
source "$ROOT/env.sh" >/dev/null 2>&1 || true
export PATH="$ROOT/env/bin:$PATH"
export PYTHONPATH="$ROOT/src"
export PYTHONIOENCODING=utf-8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT="$ROOT/vllm_cache"

mkdir -p "$ROOT/logs"

if [ "$WAIT" -gt 0 ]; then
    # 前台等模式：直接跑，日志同时落盘
    bash run_all.sh "$STAGE" 2>&1 | tee "$LOG"
    exit "${PIPESTATUS[0]}"
fi

setsid nohup bash run_all.sh "$STAGE" > "$LOG" 2>&1 < /dev/null &
echo "stage=$STAGE pid=$! log=$LOG"
