import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = [
    json.loads(l)
    for l in (ROOT / "artifacts" / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
by = {}
for r in rows:
    by.setdefault(r["type"], []).append(r)

for t in ("T1-FULL", "T1-T", "T2"):
    grp = by.get(t, [])
    print(f"=== {t}  n={len(grp)} ===")
    if not grp:
        continue
    u = grp[0]["messages"][1]["content"]
    print("  user 含 idx 字段:", '"idx"' in u)
    print("  user 含占位符 词语1:", '"词语1"' in u)
    print("  user ``` 出现次数:", u.count("```"))
    print("  含 strict 第4条:", "4. **词条释义必须是一句话" in u)
    print("  含 strict 第5条:", "5. **诗句译文只翻译该句" in u)
    a = grp[0]["messages"][2]["content"]
    print("  assistant 含 ans_qa_words:", "ans_qa_words" in a)
    print("  assistant 含 ans_qa_sents:", "ans_qa_sents" in a)
    print("  assistant 含 flag:", '"flag"' in a)
    print()
