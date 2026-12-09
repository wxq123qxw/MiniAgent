#!/usr/bin/env bash
# S0 结项条件之二：完美预测控制组（纯 CPU，不占 GPU）。
# 全指标应为 1.0——证明评分器本身没问题。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/env.sh" >/dev/null 2>&1 || true
export PATH="$ROOT/env/bin:$PATH"
export PYTHONPATH="$ROOT/src"
export PYTHONIOENCODING=utf-8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python artifacts/tests/_control_perfect.py --bert 2>&1 | tail -30
