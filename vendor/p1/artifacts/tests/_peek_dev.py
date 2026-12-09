import json
from pathlib import Path
d = json.loads(Path(r"E:\A\poetry-eval\artifacts\dev_task1.json").read_text(encoding="utf-8"))
r = d["records"][0]
print(json.dumps(r, ensure_ascii=False, indent=2)[:1200])
print("...共", len(d["records"]), "条")
t2 = json.loads(Path(r"E:\A\poetry-eval\artifacts\dev_task2.json").read_text(encoding="utf-8"))
print("task2 dev 正", sum(1 for x in t2["dev"] if x["flag"]==1), "负", sum(1 for x in t2["dev"] if x["flag"]==0))
print("task2 train 正", sum(1 for x in t2["train"] if x["flag"]==1), "负", sum(1 for x in t2["train"] if x["flag"]==0))
