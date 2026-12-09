#!/usr/bin/env bash
# 构建上传到 GPU 实例的代码包。
#
# 用法：bash tools/build_release.sh [输出路径]
#
# 关键约束：
#   - **排除 logs/ preds/ runs/ env/ models/**：这些是 GPU 实例上的运行时产物
#     （训练日志、推理预测、权重、模型缓存）。解包覆盖正在写入的日志会让证据链断掉。
#   - 包含 src/ tools/ tests/ configs/ artifacts/ data/ docs/ reports/：
#     代码与可复现资产必须与本地一致，否则跨机哈希对不上。
#   - 包内路径统一以 `poetry-eval/` 为前缀，与历史包保持一致。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/_upload/poetry-eval.tar.gz}"
mkdir -p "$(dirname "$OUT")"

cd "$(dirname "$ROOT")"
tar -czf "$OUT" \
    --exclude='poetry-eval/logs' \
    --exclude='poetry-eval/preds' \
    --exclude='poetry-eval/runs' \
    --exclude='poetry-eval/env' \
    --exclude='poetry-eval/models' \
    --exclude='poetry-eval/vllm_cache' \
    --exclude='poetry-eval/_upload' \
    --exclude='poetry-eval/.pytest_cache' \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    poetry-eval

echo "已生成：$OUT"
ls -l "$OUT"
sha256sum "$OUT"
echo "包内文件数：$(tar -tzf "$OUT" | grep -vc '/$')"
