import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
fs = json.loads((ROOT / "configs" / "fewshot_task1.json").read_text(encoding="utf-8"))
u = fs[0]["user"]
print("few-shot 条数:", len(fs))
print("含 idx 字段:", '"idx"' in u)
print("含占位符 词语1:", '"词语1"' in u)
print("``` 出现次数:", u.count("```"))
print("--- 前 420 字符 ---")
print(u[:420])
print("--- assistant 示例 ---")
print(fs[0]["assistant"][:260])

rows = [
    json.loads(l)
    for l in (ROOT / "artifacts" / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
print()
print("SFT 条数:", len(rows))
import collections

print("类型分布:", dict(collections.Counter(r["type"] for r in rows)))
t1 = [r for r in rows if r["type"] == "T1-T"]
u1 = t1[0]["messages"][1]["content"]
print("T1-T 首条 user 含 idx:", '"idx"' in u1)
print("T1-T 首条 user 含占位符:", '"词语1"' in u1)
print("T1-T 首条 user 围栏数:", u1.count("```"))
