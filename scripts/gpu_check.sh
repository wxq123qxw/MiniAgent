#!/usr/bin/env bash
# P2 主轨服务前置检查：vLLM 参数可用性 / 依赖 / 模型完整性
set -uo pipefail
P2_ROOT=/mnt/data/p2
PY="$P2_ROOT/env_serve/bin/python"
VLLM="$P2_ROOT/env_serve/bin/vllm"

echo "=== vllm version ==="
"$VLLM" --version 2>&1 | tail -n 1

echo "=== serve flags we depend on ==="
HELP="$("$VLLM" serve --help 2>&1)"
for f in --enable-auto-tool-choice --tool-call-parser --max-model-len --gpu-memory-utilization \
         --dtype --served-model-name --enforce-eager --port --tool-strict-level \
         --exclude-tools-when-tool-choice-none --max-num-seqs; do
  if printf '%s' "$HELP" | grep -q -- "$f"; then
    echo "  OK      $f"
  else
    echo "  MISSING $f"
  fi
done

echo "=== deps ==="
"$PY" - <<'PYEOF'
import importlib.util as u
for m in ("flash_attn", "flashinfer", "vllm", "torch", "xgrammar", "outlines_core"):
    print(f"  {m}: {bool(u.find_spec(m))}")
PYEOF

echo "=== model dir ==="
MD="$P2_ROOT/models/Qwen2.5-7B-Instruct"
if [ -d "$MD" ]; then
  du -sh "$MD" | awk '{print "  size: " $1}'
  echo "  config.json: $([ -f "$MD/config.json" ] && echo yes || echo NO)"
  echo "  safetensors: $(ls "$MD"/*.safetensors 2>/dev/null | wc -l)"
  echo "  tokenizer: $([ -f "$MD/tokenizer.json" ] && echo yes || echo NO)"
else
  echo "  MISSING $MD"
fi

echo "=== disk / gpu ==="
df -h /mnt/data | tail -n 1
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
echo "=== fetch log tail ==="
tail -n 3 "$P2_ROOT/logs/fetch.log" 2>/dev/null || true
echo "GPU_CHECK_DONE"
