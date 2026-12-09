"""用"完美预测"控制组验证评分器：全对的预测应当得到 1.0 的所有指标。"""
import json
import subprocess
import sys
from pathlib import Path

# 用相对路径定位工程根目录，这样在 Windows 与 GPU 实例（Linux）上都能跑。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common import ARTIFACTS_DIR  # noqa: E402

dev1 = json.loads((ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8"))["records"]
dev2 = json.loads((ARTIFACTS_DIR / "dev_task2.json").read_text(encoding="utf-8"))["dev"]

perfect_task1 = [
    {
        "idx": r["idx"],
        "ans_qa_words": r["ans_qa_words"],
        "ans_qa_sents": r["ans_qa_sents"],
        "choose_id": r["choose_id"],
    }
    for r in dev1
]
perfect_task2 = [
    {"idx": r["idx"], "flag": r["flag"], "answer": r["answer"]} for r in dev2
]

out = ARTIFACTS_DIR / "tests" / "perfect_predictions.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(
    json.dumps({"task1": perfect_task1, "task2": perfect_task2}, ensure_ascii=False),
    encoding="utf-8",
)
print("控制组预测已写入", out)

cmd = [
    sys.executable,
    str(ROOT / "src" / "score.py"),
    "--pred",
    str(out),
    "--out",
    str(ARTIFACTS_DIR / "tests" / "perfect_metrics.json"),
    "--force",
]
if "--bert" in sys.argv:
    cmd += ["--device", "cpu"]
else:
    cmd += ["--no-bert", "--no-sensitivity"]
res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
print(res.stdout)
if res.returncode != 0:
    print(res.stderr[-4000:])
    sys.exit(res.returncode)

m = json.loads((ARTIFACTS_DIR / "tests" / "perfect_metrics.json").read_text(encoding="utf-8"))
print("summary:", json.dumps(m["summary"], ensure_ascii=False, indent=2))
