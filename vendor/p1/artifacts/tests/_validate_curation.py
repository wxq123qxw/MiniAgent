"""校验人工策展的负样本是否确实来自 train_task1，以及 125 条标注是否对得上。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common import DATA_DIR, split_content_clauses  # noqa: E402
from curate_task2 import CURATED_NEGATIVES, TEST_TASK2_LABELS  # noqa: E402

train = json.loads((DATA_DIR / "train_task1.json").read_text(encoding="utf-8"))
test2 = json.loads((DATA_DIR / "test_task2.json").read_text(encoding="utf-8"))

corpus = {}
for poem in train:
    for clause in split_content_clauses(poem.get("content", "")):
        corpus.setdefault(clause, []).append(poem.get("title", ""))

valid, invalid = [], []
seen = set()
for line in CURATED_NEGATIVES:
    if line in seen:
        invalid.append((line, "重复"))
        continue
    seen.add(line)
    if line in corpus:
        valid.append((line, corpus[line][0]))
    else:
        invalid.append((line, "不在 train_task1 的分句中"))

print(f"策展负样本 {len(CURATED_NEGATIVES)} 条")
print(f"  命中 train_task1 分句: {len(valid)}")
print(f"  未命中(需替换): {len(invalid)}")
if invalid:
    print("\n--- 未命中的条目 ---")
    for line, why in invalid:
        print(f"  [{why}] {line}")

print("\n--- 标注对账 ---")
print(f"test_task2 条目数 {len(test2)}，标注条数 {len(TEST_TASK2_LABELS)}")
missing = [it["idx"] for it in test2 if it["idx"] not in TEST_TASK2_LABELS]
extra = [i for i in TEST_TASK2_LABELS if i not in {it["idx"] for it in test2}]
print(f"缺标注 idx: {missing}")
print(f"多余标注 idx: {extra}")
pos = sum(1 for v in TEST_TASK2_LABELS.values() if v[0] == 1)
unc = sum(1 for v in TEST_TASK2_LABELS.values() if v[1])
print(f"含典故 {pos}，不含 {len(TEST_TASK2_LABELS) - pos}，边界 {unc}")

print("\n--- 候选池规模 ---")
cands = []
for poem in train:
    for clause in split_content_clauses(poem.get("content", "")):
        if 5 <= len(clause) <= 14:
            cands.append(clause)
print(f"5-14 字候选分句 {len(cands)} 条，去重 {len(set(cands))} 条")
