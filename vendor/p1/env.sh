# 统一环境变量。新开终端后执行：source /mnt/data/poetry-eval/env.sh
#
# POETRY_ROOT 取本文件所在目录，因此本文件必须放在工程根目录里。
export POETRY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

# HF / pip 缓存指向数据盘，避免占用系统盘（系统盘只剩 43G，缓存约 15GB）
export HF_HOME="$POETRY_ROOT/hf_cache"
export PIP_CACHE_DIR="$POETRY_ROOT/pip_cache"

# 把 venv 放到 PATH 最前，等价于 source venv/bin/activate
export PATH="$POETRY_ROOT/env/bin:$PATH"

# 离线模式：模型已在第 4 节预下载到 $HF_HOME。
# 不开这个的话，transformers/bert_score 在加载不到时会去连 huggingface.co，
# 而直连在这类实例上会**长时间挂起**（不是报错，是卡住）。
# 需要临时联网时用单条命令覆盖：HF_HUB_OFFLINE=0 python -c "..."
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" 2>/dev/null || true

if [ -d "$POETRY_ROOT/env/bin" ]; then
  echo "[env] POETRY_ROOT=$POETRY_ROOT"
  echo "[env] HF_HOME=$HF_HOME"
  echo "[env] PIP_CACHE_DIR=$PIP_CACHE_DIR"
  echo "[env] python -> $(command -v python || echo '未激活(还没建 venv)')"
else
  echo "[env] POETRY_ROOT=$POETRY_ROOT（venv 尚未创建，见手册第 2 节）"
fi
