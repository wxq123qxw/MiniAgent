import json
from collections import Counter
from pathlib import Path
items = json.loads(Path(r"E:\A\poetry-eval\data\train_task1.json").read_text(encoding="utf-8"))
c = Counter(p["title"] for p in items)
print({t:n for t,n in c.items() if n>1})
print("条目", len(items), "唯一标题", len(c))
