#!/usr/bin/env bash
# 自检：所有 shell 脚本语法、关键文件存在性。
set -uo pipefail
ROOT="${POETRY_ROOT:-/mnt/data/poetry-eval}"
cd "$ROOT" || exit 1

echo "=== shell 脚本语法 ==="
fail=0
for f in tools/*.sh run_all.sh; do
    [ -f "$f" ] || continue
    if bash -n "$f" 2>/dev/null; then
        printf "  OK   %s\n" "$f"
    else
        printf "  FAIL %s\n" "$f"
        bash -n "$f" 2>&1 | head -5
        fail=1
    fi
done

echo "=== 关键文件 ==="
for f in src/score.py src/infer.py src/train_lora.py src/llm_judge.py \
         src/prompt_lib.py src/make_submission.py \
         artifacts/sft_train.jsonl artifacts/dev_task1.json artifacts/dev_task2.json \
         artifacts/task2_labels.json configs/fewshot_task1.json \
         tools/run_final.sh tools/run_final_all.sh tools/run_judge.sh; do
    if [ -e "$f" ]; then printf "  OK   %s\n" "$f"; else printf "  缺失 %s\n" "$f"; fail=1; fi
done

echo "=== score.py 是否为新版（应有 --split 与 coverage） ==="
if grep -q '"--split"' src/score.py && grep -q 'n_matched_records' src/score.py; then
    echo "  OK   已是新版"
else
    echo "  旧版！需要重新解包 poetry-eval.tar.gz"
    fail=1
fi

echo "=== 提交文件（若已产出） ==="
ls -1 submit*.json 2>/dev/null || echo "  尚无"

exit $fail
