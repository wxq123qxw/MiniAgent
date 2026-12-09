#!/usr/bin/env bash
# P2 主轨模型下载：步骤 7-9（Qwen2.5-7B-Instruct + bert-base-chinese，可选备选模型）
# huggingface.co 在该实例不可达，必须走 hf-mirror.com。
set -euo pipefail

P2_ROOT=/mnt/data/p2
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME="$P2_ROOT/hf_cache"

# huggingface_hub v1.x 提供 `hf`；老版本只有 `huggingface-cli`
if [ -x "$P2_ROOT/env_serve/bin/hf" ]; then
  HF="$P2_ROOT/env_serve/bin/hf"
elif [ -x "$P2_ROOT/env_serve/bin/huggingface-cli" ]; then
  HF="$P2_ROOT/env_serve/bin/huggingface-cli"
else
  HF="$P2_ROOT/env_serve/bin/python -m huggingface_hub.commands.huggingface_cli"
fi
log() { echo "[fetch $(date -u +%H:%M:%S)] $*"; }
log "使用下载器：$HF"

if [ ! -f "$P2_ROOT/models/Qwen2.5-7B-Instruct/config.json" ]; then
  log "下载 Qwen2.5-7B-Instruct（≈15.2 GB）"
  $HF download Qwen/Qwen2.5-7B-Instruct --local-dir "$P2_ROOT/models/Qwen2.5-7B-Instruct"
else
  log "Qwen2.5-7B-Instruct 已存在，跳过"
fi

log "下载 bert-base-chinese（进 HF 缓存，不能用 --local-dir，bert_score 按仓库名解析）"
$HF download bert-base-chinese || log "bert-base-chinese 下载失败（评测阶段会再试）"

# 可选备选：仅在需要时由人工取消注释
# $HF download Qwen/Qwen3-8B --local-dir "$P2_ROOT/models/Qwen3-8B"
# $HF download 01-ai/Yi-1.5-9B-Chat --local-dir "$P2_ROOT/models/Yi-1.5-9B-Chat"
# $HF download BAAI/bge-small-zh-v1.5 --local-dir "$P2_ROOT/models/bge-small-zh-v1.5"

log "模型目录：$(du -sh "$P2_ROOT/models/Qwen2.5-7B-Instruct" | cut -f1)"
log "HF 缓存：$(ls "$P2_ROOT/hf_cache/hub" 2>/dev/null | tr '\n' ' ')"
log "磁盘：$(df -h /mnt/data | tail -n 1)"
log "FETCH_MODEL_DONE"
