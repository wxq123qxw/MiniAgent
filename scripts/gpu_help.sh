#!/usr/bin/env bash
# 导出 vllm serve --help 的关键片段，供核对参数名（vLLM 0.35.0）
set -uo pipefail
VLLM=/mnt/data/p2/env_serve/bin/vllm
"$VLLM" serve --help > /tmp/vllm_help.txt 2>&1
echo "LINES=$(wc -l < /tmp/vllm_help.txt)"
echo "--- head 40 ---"
head -n 40 /tmp/vllm_help.txt
echo "--- lines mentioning tool ---"
grep -n -i 'tool' /tmp/vllm_help.txt | head -n 20
echo "--- lines mentioning model-len / gpu-memory / served-model / enforce-eager ---"
grep -n -E 'model.len|gpu.memory|served.model|enforce.eager|max.num.seqs' /tmp/vllm_help.txt | head -n 20
echo "GPU_HELP_DONE"
