import json
from pathlib import Path
fs = json.loads(Path(r"E:\A\poetry-eval\configs\fewshot_task1.json").read_text(encoding="utf-8"))
print("范例数:", len(fs))
print(fs[0]["assistant"])
