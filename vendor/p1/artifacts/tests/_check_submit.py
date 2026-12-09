import json
from pathlib import Path
p = json.loads(Path(r"E:\A\poetry-eval\artifacts\tests\perfect_submit.json").read_text(encoding="utf-8"))
print("顶层键:", list(p.keys()))
print("task1 条数:", len(p["task1"]), "task2 条数:", len(p["task2"]))
print("task1[0]:", json.dumps(p["task1"][0], ensure_ascii=False)[:220])
print("task2[0]:", json.dumps(p["task2"][0], ensure_ascii=False)[:220])
i1 = [r["idx"] for r in p["task1"]]; i2 = [r["idx"] for r in p["task2"]]
print("task1 idx 连续且升序:", i1 == sorted(i1) == list(range(len(i1))))
print("task2 idx 连续且升序:", i2 == sorted(i2) == list(range(len(i2))))
print("task2 flag 分布:", {0: sum(1 for r in p["task2"] if r["flag"]==0), 1: sum(1 for r in p["task2"] if r["flag"]==1)})
