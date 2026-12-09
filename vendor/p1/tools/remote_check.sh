#!/usr/bin/env bash
# 服务器环境自检：依赖版本、显存、磁盘、训练可行性关键项。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/env.sh" >/dev/null 2>&1 || true
export PATH="$ROOT/env/bin:$PATH"

echo "=== 依赖版本 ==="
python - <<'PY'
import importlib
for name in ("torch", "transformers", "peft", "trl", "datasets", "accelerate",
             "vllm", "bert_score", "sacrebleu", "numpy"):
    try:
        mod = importlib.import_module(name)
        print(f"  {name:14s} {getattr(mod, '__version__', '?')}")
    except Exception as exc:
        print(f"  {name:14s} <不可用: {exc}>")
PY

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap --format=csv,noheader

echo "=== 磁盘 ==="
df -h "$ROOT" | tail -1
du -sh "$ROOT"/* 2>/dev/null | sort -h | tail -8

echo "=== 关键文件 ==="
for f in \
    artifacts/sft_train.jsonl \
    artifacts/dev_task1.json \
    artifacts/dev_task2.json \
    artifacts/split.json \
    configs/fewshot_task1.json \
    models/Qwen2.5-7B-Instruct/config.json \
    models/bert-base-chinese/config.json \
    ; do
    if [ -e "$ROOT/$f" ]; then
        printf "  OK   %s\n" "$f"
    else
        printf "  缺失 %s\n" "$f"
    fi
done

echo "=== vLLM 服务 ==="
if curl -s -m 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "  运行中"
    curl -s http://127.0.0.1:8000/v1/models | head -c 200
    echo
else
    echo "  未运行"
fi
