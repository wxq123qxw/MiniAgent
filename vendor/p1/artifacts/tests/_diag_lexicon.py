"""诊断：典故词表在 125 条正样本上的漏检情况，以及训练词表的可查询键。"""
import json
import sys
from pathlib import Path

ROOT = Path(r"E:\A\poetry-eval")
sys.path.insert(0, str(ROOT / "src"))

from common import DATA_DIR, load_data  # noqa: E402
from curate_task2 import TEST_TASK2_LABELS  # noqa: E402
from prompt_lib import lexicon_hits  # noqa: E402

test2 = load_data("test_task2.json")
train1 = load_data("train_task1.json")

missed = []
for item in test2:
    idx = int(item["idx"])
    flag, unc, reason = TEST_TASK2_LABELS[idx]
    if flag != 1:
        continue
    if not lexicon_hits(item["que"]):
        missed.append((idx, item["que"], reason))

print(f"含典故正样本 {sum(1 for i in test2 if TEST_TASK2_LABELS[int(i['idx'])][0]==1)} 条")
print(f"词表漏检 {len(missed)} 条：")
for idx, que, reason in missed:
    print(f"  [{idx:3d}] {que}   <- {reason}")

keys = sorted({k for p in train1 for k in (p.get("keywords") or {})})
print(f"\n训练词表键数 {len(keys)}")
print("前 40 个:", "、".join(keys[:40]))
print("含'泊'的键:", [k for k in keys if "泊" in k])
