#!/usr/bin/env bash
# 启动 / 重启 vLLM 服务。
#
# 用法：bash tools/start_vllm.sh [模型路径] [日志路径]
#
# 关键点：
# 1. `setsid` 让进程脱离当前 SSH 会话。否则后台进程继承 SSH 通道的 stdout，
#    `ssh host "cmd &"` 会一直挂到服务退出才返回（表现为命令卡住、无回显）。
# 2. `VLLM_USE_FLASHINFER_SAMPLER=0`：本实例没有 CUDA Toolkit，FlashInfer 的
#    top-p/top-k 采样器需要 JIT 编译 kernel（要 nvcc），一发真实请求就崩。
#    启动时那句 "FlashInfer kernels are disabled" 只管 attention，拦不住采样器。
# 3. `VLLM_CACHE_ROOT` 指到数据盘：torch.compile 缓存默认写 /root/.cache（系统盘）。
# 4. `--enforce-eager`：关掉 torch.compile / CUDAGraph，绕开 Triton JIT 对 nvcc 的依赖。
# 5. 绝对路径调用 vllm：新终端没 source env.sh 时 PATH 里没有 venv。
set -euo pipefail

ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
MODEL="${1:-$ROOT/models/Qwen2.5-7B-Instruct}"
LOG="${2:-$ROOT/logs/vllm.log}"
PORT="${VLLM_PORT:-8000}"

export VLLM_CACHE_ROOT="$ROOT/vllm_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTHONIOENCODING=utf-8

mkdir -p "$ROOT/logs" "$VLLM_CACHE_ROOT"

pkill -f "vllm serve" 2>/dev/null || true
sleep 4

# 等显存真正释放出来再起新服务。vLLM 退出后显存回收要几秒，
# 抢着起服务会直接 OOM。
echo "等待显存释放..."
for i in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "${used:-99999}" -lt 2000 ]; then
        echo "显存已释放（${used} MiB），用时 $((i * 3)) 秒"
        break
    fi
    sleep 3
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader

cd "$ROOT"
setsid nohup "$ROOT/env/bin/vllm" serve "$MODEL" \
  --served-model-name poetry \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16 \
  --port "$PORT" \
  --enforce-eager \
  > "$LOG" 2>&1 < /dev/null &

echo "vLLM 启动中，日志: $LOG"
sleep 2
pgrep -af "vllm serve" | head -3 || echo "警告：进程没起来，看 $LOG"
