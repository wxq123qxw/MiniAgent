#!/usr/bin/env bash
# 轮询等待 vLLM 就绪，并检查关键配置是否生效。
# 用法：bash tools/wait_vllm.sh [日志路径] [超时秒数]
set -uo pipefail

LOG="${1:-/mnt/data/poetry-eval/logs/vllm.log}"
TIMEOUT="${2:-420}"
URL="${VLLM_URL:-http://127.0.0.1:8000/health}"

elapsed=0
ok=0
while [ "$elapsed" -lt "$TIMEOUT" ]; do
    if curl -s -m 3 "$URL" >/dev/null 2>&1; then
        ok=1
        break
    fi
    sleep 5
    elapsed=$((elapsed + 5))
done

echo "=== 服务就绪: $([ $ok -eq 1 ] && echo YES || echo NO)（等待 ${elapsed}s）==="
echo "=== FlashInfer 采样器行数（必须为 0）==="
grep -c 'Using FlashInfer for top-p' "$LOG" 2>/dev/null || echo 0
echo "=== FlashInfer / 采样器 / 后端 关键行 ==="
grep -n -iE 'flashinfer|sampler|top-p|attention backend|Application startup' "$LOG" 2>/dev/null | head -10
echo "=== 日志尾部 ==="
tail -6 "$LOG" 2>/dev/null
exit $((1 - ok))
