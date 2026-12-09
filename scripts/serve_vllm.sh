#!/usr/bin/env bash
# P2 主轨推理服务：vLLM 0.35.0（OpenAI 兼容 + 工具调用）
#
# 与方案 §10 step 10 的差异（都是环境适配，不改设计）：
# 1. vLLM 0.35 的 `--help` 改成**分组格式**，默认不列具体参数，必须用 `--help=<flag>` 逐个确认；
#    因此本脚本先逐个校验参数存在性，缺失即失败退出，而不是启动后静默忽略。
# 2. 不再设置 `VLLM_ATTENTION_BACKEND=FLASH_ATTN`：外部 `flash-attn` 包未安装，
#    且 vLLM 0.35 自带 FlashAttention 实现，硬设 backend 反而可能指到不存在的后端。
#    保留 `VLLM_USE_FLASHINFER_SAMPLER=0`（无 nvcc 时 FlashInfer 采样器会在首个真实请求崩，P1 踩坑）。
# 3. `--enforce-eager` 仅在参数存在时加入（0.35 把它并入 CompilationConfig 的可能）。
set -euo pipefail

P2_ROOT=/mnt/data/p2
MODEL="$P2_ROOT/models/Qwen2.5-7B-Instruct"
LOG="$P2_ROOT/logs/vllm.log"
VLLM="$P2_ROOT/env_serve/bin/vllm"
mkdir -p "$P2_ROOT/logs" "$P2_ROOT/vllm_cache"
log() { echo "[serve $(date -u +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 参数存在性校验
REQUIRED=(--served-model-name --max-model-len --gpu-memory-utilization --dtype --port
          --enable-auto-tool-choice --tool-call-parser)
OPTIONAL=(--enforce-eager)
for f in "${REQUIRED[@]}"; do
  if ! "$VLLM" serve --help="$f" >/dev/null 2>&1; then
    log "FATAL: vLLM 0.35 不支持参数 $f"
    exit 1
  fi
done
log "必需参数全部可用：${REQUIRED[*]}"
EXTRA=()
for f in "${OPTIONAL[@]}"; do
  if "$VLLM" serve --help="$f" >/dev/null 2>&1; then
    EXTRA+=("$f")
    log "可选参数可用：$f"
  else
    log "可选参数不可用（跳过）：$f"
  fi
done

# ---------------------------------------------------------------- 停旧实例
if pgrep -f "vllm serve" >/dev/null 2>&1; then
  log "停止已有 vllm serve"
  pkill -f "vllm serve" || true
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)
    [ "${used:-9999}" -lt 2000 ] && break
    sleep 2
  done
fi

export VLLM_CACHE_ROOT="$P2_ROOT/vllm_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

log "启动 vllm serve -> $LOG"
setsid nohup "$VLLM" serve "$MODEL" \
  --served-model-name qwen2.5-7b \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16 \
  --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  "${EXTRA[@]}" \
  > "$LOG" 2>&1 &
log "pid=$!"

log "等待服务就绪（最多 600 s）"
for _ in $(seq 1 300); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    log "服务就绪"
    break
  fi
  sleep 2
done

if ! curl -fsS --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  log "服务未就绪，日志尾部："
  tail -n 60 "$LOG" || true
  exit 1
fi
curl -fsS http://127.0.0.1:8000/v1/models | head -c 400; echo

# ---------------------------------------------------------------- 冒烟：必须发带 tools 的真实请求
log "带 tools 的真实请求冒烟（P1 踩坑：健康检查通过但首个真实请求崩溃）"
RESP=$(curl -fsS --max-time 180 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-7b","messages":[{"role":"user","content":"北京今天天气如何？用工具查。"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"查询某地天气","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","max_tokens":128,"temperature":0.2}')
echo "$RESP" | head -c 900; echo
if echo "$RESP" | grep -q 'tool_calls'; then
  log "OK: 返回了 tool_calls"
else
  log "FATAL: 未返回 tool_calls（检查 --enable-auto-tool-choice / --tool-call-parser hermes 与 chat template）"
  tail -n 30 "$LOG" || true
  exit 1
fi

log "FlashInfer 采样器检查（应为 0）：$(grep -c 'Using FlashInfer for top-p' "$LOG" || true)"
log "显存：$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -n 1)"
log "SERVE_VLLM_DONE"
