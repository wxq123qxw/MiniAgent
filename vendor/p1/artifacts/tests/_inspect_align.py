"""对齐质量抽检脚本（临时核查用，保留在 artifacts/tests 便于复现）。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = json.loads((ROOT / "artifacts" / "align_task1.json").read_text(encoding="utf-8"))
items = d["items"]

conf = []
for it in items:
    for p in it["pairs"]:
        conf.append((p["score"] * p["coverage"]) ** 0.5)

buckets = {"<0.2": 0, "0.2-0.3": 0, "0.3-0.5": 0, "0.5-0.7": 0, ">=0.7": 0}
for c in conf:
    if c < 0.2:
        buckets["<0.2"] += 1
    elif c < 0.3:
        buckets["0.2-0.3"] += 1
    elif c < 0.5:
        buckets["0.3-0.5"] += 1
    elif c < 0.7:
        buckets["0.5-0.7"] += 1
    else:
        buckets[">=0.7"] += 1
print("confidence buckets:", buckets, "total pairs:", len(conf))
print()

for it in items[:3]:
    print("TITLE:", it["title"])
    print("CONTENT:", " | ".join(it["content_clauses"]))
    print("TRANS  :", " | ".join(it["trans_clauses"]))
    for p in it["pairs"]:
        c = (p["score"] * p["coverage"]) ** 0.5
        print(f"  [{p['content_index']}] {p['align_type']} conf={c:.3f} cov={p['coverage']:.2f}")
        print(f"      YUAN: {p['content_clause']}")
        print(f"      YI  : {p['trans_span']}")
    print()
