#!/usr/bin/env bash
# 最终收尾编排：选型 → S4 全量推理（关/开查表两版）→ S5 提交 → LLM 裁判 → 汇总。
#
# 用法：bash tools/run_final_all.sh
#
# 主交付口径（2026-11-02 决策）：
#   **关查表纯模型版**为主交付；开查表版作为消融对照并列呈现。
#   LLM 裁判是辅助维度，分数**不进入官方口径总分**。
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
export VLLM_CACHE_ROOT="$ROOT/vllm_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "########## 第 1 步：选最优组（验证集 Score_2task + 配对 bootstrap 显著性） ##########"
# 选型规则：主排序键为验证集 Score_2task；只有当最优组相对某组的优势在配对 bootstrap 下
# 显著（95% CI 不跨 0）时才认为它真的更好，否则视为平局并取更简单的配置（奥卡姆剃刀）。
# 详见 tools/select_best.py 顶部说明与技术报告第七节。
BEST=$(python tools/select_best.py --root "$ROOT" | tail -1)
if [ -z "$BEST" ]; then
    echo "选型失败" >&2
    exit 1
fi
echo "==> 选定最优组: $BEST"

echo "########## 第 2 步：S4 主交付（关查表，纯模型版） ##########"
bash tools/run_final.sh "$BEST" || exit 1

echo "########## 第 3 步：S4 消融对照（开查表） ##########"
bash tools/run_final.sh "$BEST" lookup || echo "（开查表版失败，不影响主交付）"

echo "########## 第 4 步：LLM 裁判（辅助维度，不计入官方口径） ##########"
bash tools/run_judge.sh "$BEST" || echo "（裁判失败，不影响主交付）"

echo "########## 第 5 步：汇总 ##########"
python - "$ROOT" "$BEST" <<'PY'
import json, sys
from pathlib import Path
root, best = Path(sys.argv[1]), sys.argv[2]
rep = root / "reports"

def load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None

print("\n=== 验证集（轨道 A，有金标）版本纵向对比 ===")
rows = []
for tag, label in [
    ("zero_shot", "零样本基线（官方提示词）"),
    (f"lora_{best}", f"LoRA {best}（本项目主模型）"),
]:
    m = load(rep / f"metrics_{tag}.json")
    if not m:
        continue
    s = m.get("summary", {})
    rows.append((label, s))
    print(f"  {label}")
    print(f"    Task1={s.get('Task1_score')} (word={s.get('word_score')} sent={s.get('sent_score')} emo={s.get('emo_acc')})")
    print(f"    Task2={s.get('Task2_score')} (flag={s.get('flag_acc')} ansBS={s.get('answer_bertscore')})")
    print(f"    Score_2task={s.get('Score_2task')}")

print("\n=== 测试集（轨道 B）task2 人工标注 ===")
for tag, label in [(f"final_{best}", "主交付（关查表）"),
                   (f"final_{best}_lookup", "消融（开查表）")]:
    m = load(rep / f"metrics_{tag}.json")
    if not m:
        continue
    t2 = m.get("task2", {})
    cov = t2.get("coverage", {})
    print(f"  {label}: flag_acc={t2.get('flag_acc')} answer_BS={t2.get('answer_bertscore')} "
          f"Task2={t2.get('Task2_score')} | 金标 {cov.get('n_gold_records')} 条")
    t1 = m.get("task1", {})
    if t1.get("available") is False:
        print(f"    task1: {t1.get('reason', '')[:60]}…")

print("\n=== LLM 裁判（辅助维度） ===")
for name in [f"judge_pointwise_lora_{best}.json", "judge_pointwise_zero_shot.json",
             f"judge_pairwise_zero_vs_lora_{best}.json"]:
    m = load(rep / name)
    if not m:
        print(f"  {name}: 缺失")
        continue
    if m.get("mode") == "pointwise":
        print(f"  {name}: n={m['n']} overall={m['overall']} {m['means']} 长度比={m['length_ratio_pred_over_ref']}")
    else:
        print(f"  {name}: n_valid={m['n_valid']} 零样本胜率={m['score_a']} 位置一致率={m['position_agreement_rate']}")

print("\n=== 提交文件 ===")
for f in sorted(root.glob("submit_*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    print(f"  {f.name}: task1={len(d.get('task1', []))} task2={len(d.get('task2', []))} "
          f"({f.stat().st_size/1024:.0f} KB)")
PY

echo "########## 全部完成 ##########"
