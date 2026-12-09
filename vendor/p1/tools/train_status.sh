#!/usr/bin/env bash
# 训练/流水线状态一览。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
LOG="${1:-$ROOT/logs/stage_s3.log}"

# venv 里的 python 必须在 PATH 上，否则脚本里的 python 调用会失败
# shellcheck disable=SC1091
source "$ROOT/env.sh" >/dev/null 2>&1 || true
export PATH="$ROOT/env/bin:$PATH"

echo "=== 阶段标记 ==="
grep -E '^\x1b\[1;34m== ' "$LOG" 2>/dev/null | tail -6 || true
grep -aE '== S[0-9]|== 完成' "$LOG" 2>/dev/null | tail -8 || true

echo "=== 最近进度 ==="
tail -c 4000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -aE '[0-9]+/[0-9]+ \[' | tail -3 || true

echo "=== loss 记录 ==="
# tqdm 的 postfix 里带 {'loss': x, 'grad_norm': y, 'learning_rate': z}
tr '\r' '\n' < "$LOG" 2>/dev/null \
  | grep -aoE "\{'loss': [0-9.]+, 'grad_norm': [0-9.e+-]+, 'learning_rate': [0-9.e+-]+\}" \
  | tail -6 || true
grep -aoE "'train_loss': '[0-9.]+'" "$LOG" 2>/dev/null | tail -2 || true

echo "=== 指标产物 ==="
ls -1 "$ROOT/reports"/metrics_*.json 2>/dev/null || echo "  尚无"
for f in "$ROOT"/reports/metrics_lora_*.json "$ROOT"/reports/metrics_zero_shot.json; do
    [ -f "$f" ] || continue
    python - "$f" <<'PY'
import json, sys
p = sys.argv[1]
try:
    m = json.load(open(p, encoding="utf-8"))
except Exception as exc:
    print(f"  {p}: 解析失败 {exc}")
    raise SystemExit
s = m.get("summary", {})
t1 = m.get("task1", {})
print(f"  {p.split('/')[-1]}: Task1={s.get('Task1_score')} Task2={s.get('Task2_score')} "
      f"2task={s.get('Score_2task')} | bleu_w={t1.get('bleu_words')} sim_w={t1.get('sim_words')} "
      f"emo={t1.get('emo_acc')}")
PY
done

echo "=== GPU / 磁盘 ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
df -h "$ROOT" | tail -1

echo "=== 运行中的关键进程 ==="
pgrep -af "train_lora.py|vllm serve|infer.py" | head -4 || echo "  无"
