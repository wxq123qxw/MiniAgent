#!/usr/bin/env bash
# 端到端流水线。每一段都可以单独执行，出错即停。
#
#   bash run_all.sh <阶段>
#
# 阶段：env | data | s0 | s2 | s3 | s4 | s5 | all
#
# 环境变量：
#   POETRY_ROOT   工程根目录（默认取脚本所在目录）
#   BASE_MODEL    基座模型路径（阶段 s3 需要）
#   VLLM_MODEL    合并后的模型路径（阶段 s2/s4 需要）
#   ENDPOINT      vLLM 服务地址（默认 http://127.0.0.1:8000）

set -euo pipefail

ROOT="${POETRY_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export PYTHONIOENCODING=utf-8
export TOKENIZERS_PARALLELISM=false
# 显存碎片治理：冒烟测试时 PyTorch 分配器在 24GB 卡上只剩 1.8MB 就报 OOM 警告
# （靠重试侥幸通过）。expandable_segments 能显著降低碎片，实测可省数 GB。
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# 国内拉权重建议：export HF_ENDPOINT=https://hf-mirror.com
# hf-mirror 不支持 xet 存储后端，需要：export HF_HUB_DISABLE_XET=1
#
# 离线模式：模型在第 4 节已预下载到 $HF_HOME。开启后，任何缺失的模型会**立即报错**
# 而不是去联网慢慢等——后者在共享 IP 实例上表现为「卡住不动」，很难判断。
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

cd "$ROOT"
STAGE="${1:-all}"
ENDPOINT="${ENDPOINT:-http://127.0.0.1:8000}"
BASE_MODEL="${BASE_MODEL:-}"
VLLM_MODEL="${VLLM_MODEL:-$ROOT/models/qwen2.5-7b-poetry-best}"

log() { printf '\n\033[1;34m== %s ==\033[0m\n' "$*"; }

run_env() {
  log "S0-a 环境探针"
  python src/env_probe.py
}

run_data() {
  log "S1-a 诗句与译文对齐"
  python src/align_sentences.py --force
  log "S1-b Task2 人工标注与负样本策展"
  python src/curate_task2.py --force
  log "S1-c 验证集与 few-shot 范例"
  python src/build_dev_sets.py --force
  log "S1-d 监督微调数据合成"
  python src/build_sft_data.py --force
  log "S1-e 数据质量审计"
  python -m pytest tests -q
}

run_s0() {
  log "S0 零样本基线复现（官方提示词）"
  # --fresh：清空旧分片。基线必须每次干净重跑，否则上一轮失败留下的
  # 空分片会被续跑机制直接复用，拿到与上一轮一模一样的假分数。
  python src/infer.py --tag zero_shot --mode baseline --split dev --endpoint "$ENDPOINT" --fresh
  python src/score.py --pred preds/zero_shot/predictions.json --out reports/metrics_zero_shot.json --force
}

run_s2() {
  log "S2 提示工程基线（few-shot + 查表）"
  python src/infer.py --tag fewshot --mode fewshot --split test --endpoint "$ENDPOINT" --use-lookup --fresh
  python src/infer.py --tag fewshot_dev --mode fewshot --split dev --endpoint "$ENDPOINT" --use-lookup --fresh
  python src/score.py --pred preds/fewshot_dev/predictions.json --out reports/metrics_fewshot_dev.json --force
  # 对照组：同样 few-shot，但关掉查表组件。两者分数并列呈现，
  # 用来量化「查表」这一个组件的贡献，避免只报高的一版。
  log "S2 对照组（few-shot，关查表）"
  python src/infer.py --tag fewshot_nolookup_dev --mode fewshot --split dev --endpoint "$ENDPOINT" --fresh
  python src/score.py --pred preds/fewshot_nolookup_dev/predictions.json \
    --out reports/metrics_fewshot_nolookup_dev.json --force
}

run_s3() {
  : "${BASE_MODEL:?阶段 s3 需要设置 BASE_MODEL}"
  log "S3 LoRA 微调（三组超参）"
  for g in A B C; do
    # 训练必须独占显存：先把占用 GPU 的 vLLM 停掉
    pkill -f "vllm serve" 2>/dev/null || true
    sleep 10

    log "S3-$g 训练（基座: $BASE_MODEL）"
    # OOM 退路：若该组因显存不足失败，降一档 max_len 重试一次。
    if ! python src/train_lora.py --base-model "$BASE_MODEL" --group "$g" --merge; then
        log "S3-$g 首次训练失败，降 max_len 到 768 重试"
        python src/train_lora.py --base-model "$BASE_MODEL" --group "$g" --merge --max-len 768 \
          || { log "S3-$g 重试仍失败，跳过该组"; continue; }
    fi

    # **关键**：推理必须用该组训练后的合并权重起服务，
    # 否则 vLLM 还在服务基座模型，等于拿基座模型去评测微调结果。
    log "S3-$g 切换服务到合并权重"
    bash tools/start_vllm.sh "$ROOT/runs/lora_$g/merged" "$ROOT/logs/vllm_$g.log"
    bash tools/wait_vllm.sh "$ROOT/logs/vllm_$g.log" 480

    log "S3-$g 验证集推理与评测"
    python src/infer.py --tag "lora_$g" --mode strict --split dev --endpoint "$ENDPOINT" --fresh
    python src/score.py --pred "preds/lora_$g/predictions.json" \
      --out "reports/metrics_lora_$g.json" --force
  done
  # 训练阶段结束后停掉服务，避免占着显存
  pkill -f "vllm serve" 2>/dev/null || true
}

run_s4() {
  log "S4 全量评测与消融"
  python src/infer.py --tag final --mode strict --split test --endpoint "$ENDPOINT"
  python src/score.py --pred preds/final/predictions.json --out reports/metrics_final.json --force
}

run_s5() {
  log "S5 生成提交文件"
  python src/make_submission.py --pred preds/final/predictions.json --out submit.json --force
  python -m pytest tests -q
}

case "$STAGE" in
  # 用 `;` 而不是 `&&` 串联：bash 的 `set -e` 对 `&&` 列表中**非末位**命令的失败
  # 是豁免的，用 `&&` 会让某个阶段失败后脚本照样往下走、照样打印「完成」，
  # 以 0 退出——流水线失败被伪装成成功。改用 `;` 后任一阶段失败立即中断。
  env) run_env ;;
  data) run_data ;;
  s0) run_env; run_data; run_s0 ;;
  s2) run_s2 ;;
  s3) run_s3 ;;
  s4) run_s4 ;;
  s5) run_s5 ;;
  all) run_env; run_data; run_s0; run_s2; run_s3; run_s4; run_s5 ;;
  *) echo "未知阶段: $STAGE（可用: env data s0 s2 s3 s4 s5 all）" >&2; exit 1 ;;
esac

log "完成：$STAGE"
