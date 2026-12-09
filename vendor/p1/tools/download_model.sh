#!/usr/bin/env bash
# 下载一个 HuggingFace 模型到数据盘（离线可用）。
# 用法：bash tools/download_model.sh <repo_id> <local_dir>
set -uo pipefail
REPO="${1:?用法: download_model.sh <repo_id> <local_dir>}"
DEST="${2:?用法: download_model.sh <repo_id> <local_dir>}"
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export HF_HOME="$ROOT/hf_cache"

mkdir -p "$DEST" "$HF_HOME"

echo "=== 下载 $REPO -> $DEST ==="
echo "    HF_ENDPOINT=$HF_ENDPOINT  HF_HOME=$HF_HOME"

# shellcheck disable=SC1091
source "$ROOT/env.sh" >/dev/null 2>&1 || true
export PATH="$ROOT/env/bin:$PATH"

# env.sh 默认开启离线模式（避免缺模型时联网挂起），但**下载时必须关掉**，
# 否则 huggingface_hub 会直接抛 OfflineModeIsEnabled。
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

python - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo, dest = sys.argv[1], sys.argv[2]
path = snapshot_download(
    repo,
    local_dir=dest,
    max_workers=4,
    ignore_patterns=["*.pth", "*.gguf", "*.onnx", "original/*"],
)
print("下载完成:", path)
PY

echo "=== 校验 ==="
ls -la "$DEST" | head -20
du -sh "$DEST"
