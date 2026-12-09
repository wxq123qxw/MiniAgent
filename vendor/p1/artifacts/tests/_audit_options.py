import json
from collections import Counter
from pathlib import Path
d = json.loads(Path(r"E:\A\poetry-eval\artifacts\dev_task1.json").read_text(encoding="utf-8"))
rs = d["records"]
longs = [r for r in rs if r["option_style"]=="long"]
shorts = [r for r in rs if r["option_style"]=="short"]
print("长描述 %d 条, 长度名次分布 %s" % (len(longs), dict(sorted(Counter(r["length_rank"] for r in longs).items()))))
print("短标签 %d 条, 长度名次分布 %s" % (len(shorts), dict(sorted(Counter(r["length_rank"] for r in shorts).items()))))
# gold length vs option length spread for short style
sp = []
for r in shorts:
    ls = sorted(len(v) for v in r["choose"].values())
    sp.append(ls[-1]-ls[0])
print("短标签选项长度极差: max=%d 平均=%.2f" % (max(sp), sum(sp)/len(sp)))
sp2 = []
for r in longs:
    ls = sorted(len(v) for v in r["choose"].values())
    sp2.append(ls[-1]-ls[0])
print("长描述选项长度极差: max=%d 平均=%.2f" % (max(sp2), sum(sp2)/len(sp2)))
