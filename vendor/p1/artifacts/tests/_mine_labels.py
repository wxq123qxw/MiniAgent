import json, sys, re
from pathlib import Path
sys.path.insert(0, r"E:\A\poetry-eval\src")
from common import DATA_DIR
items = json.loads((DATA_DIR/"train_task1.json").read_text(encoding="utf-8"))
from collections import Counter
c = Counter()
for p in items:
    e = (p.get("emotion") or "").strip()
    if not e: continue
    for g in {e[i:i+2] for i in range(len(e)-1)}:
        c[g]+=1
noise = set("、与的了之在和也都很更不并又如若对从到自其以所被把则为于者乃且兮矣焉哉乎耶")
out = [(t,n) for t,n in c.most_common() if n>=3 and not (set(t) & noise)]
print("clean short-label candidates (count>=3):", len(out))
print(" ".join(f"{t}({n})" for t,n in out))
