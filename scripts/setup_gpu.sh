#!/usr/bin/env bash
# P2 主轨服务重建：步骤 1-6（数据盘 / fstab / 系统依赖 / uv / 服务 venv / vLLM）
# 可重入：每一步都有存在性判断，重复执行不会破坏已有状态。
set -euo pipefail

P2_ROOT=/mnt/data/p2
log() { echo "[setup $(date -u +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 1 数据盘
if ! mountpoint -q /mnt/data; then
  if blkid /dev/vdb >/dev/null 2>&1; then
    log "vdb 已有文件系统：$(blkid /dev/vdb)"
  else
    log "vdb 无文件系统签名，执行 mkfs.ext4"
    mkfs.ext4 -F -m 1 /dev/vdb
  fi
  mkdir -p /mnt/data
  mount /dev/vdb /mnt/data
fi
log "挂载结果：$(df -h /mnt/data | tail -n 1)"

# ---------------------------------------------------------------- 2 fstab
UUID="$(blkid -s UUID -o value /dev/vdb)"
if [ -n "$UUID" ] && ! grep -q "$UUID" /etc/fstab; then
  echo "UUID=$UUID /mnt/data ext4 defaults,nofail 0 2" >> /etc/fstab
  log "fstab 追加 UUID=$UUID"
fi
mount -a || true
log "fstab 校验：$(grep -c "$UUID" /etc/fstab || true) 条匹配"

# ---------------------------------------------------------------- 3 系统依赖
if ! dpkg -s python3-dev >/dev/null 2>&1 || ! dpkg -s ninja-build >/dev/null 2>&1; then
  log "安装 python3-venv / python3-dev / ninja-build"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-dev ninja-build
fi
log "python3-dev 头文件：$(python3-config --includes 2>/dev/null | head -n 1 || echo MISSING)"

# ---------------------------------------------------------------- 4 uv
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  if curl -fsSL --max-time 60 https://astral.sh/uv/install.sh -o /tmp/uv_install.sh; then
    log "astral.sh 可达，安装 uv"
    sh /tmp/uv_install.sh
  else
    log "astral.sh 不可达，走兜底 apt+pip"
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip
    python3 -m pip install --break-system-packages uv
  fi
  export PATH="$HOME/.local/bin:$PATH"
fi
log "uv：$(uv --version)"

# ---------------------------------------------------------------- 5 目录 + 服务 venv
mkdir -p "$P2_ROOT"/{models,logs,runs,hf_cache,pip_cache,vllm_cache}
if [ ! -x "$P2_ROOT/env_serve/bin/python" ]; then
  log "创建 env_serve"
  uv venv --python /usr/bin/python3 --system-site-packages --seed "$P2_ROOT/env_serve"
fi
log "env_serve：$("$P2_ROOT/env_serve/bin/python" -V)"

# ---------------------------------------------------------------- 6 vLLM
if ! "$P2_ROOT/env_serve/bin/python" -c "import vllm" >/dev/null 2>&1; then
  log "安装 vllm（torch 会被降到 2.9.x，属预期）"
  VIRTUAL_ENV="$P2_ROOT/env_serve" uv pip install vllm
fi
log "vllm：$("$P2_ROOT/env_serve/bin/vllm" --version 2>&1 | tail -n 1)"
log "torch：$("$P2_ROOT/env_serve/bin/python" -c 'import torch;print(torch.__version__, "cuda_ok=" + str(torch.cuda.is_available()))')"
log "磁盘：$(df -h /mnt/data | tail -n 1)"
log "SETUP_GPU_DONE"
