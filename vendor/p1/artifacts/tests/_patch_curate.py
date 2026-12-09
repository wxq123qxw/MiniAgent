"""把 curate_task2.py 里的内联负样本列表改为从 configs/ 加载。"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
target = ROOT / "src" / "curate_task2.py"
text = target.read_text(encoding="utf-8")

start_marker = "# ---------------------------------------------------------------- 人工策展的负样本"
end_marker = "def curate_task2_negatives("

i = text.index(start_marker)
j = text.index(end_marker)

new_block = '''# ---------------------------------------------------------------- 人工策展的负样本
# 从 train_task1 的诗句子句中逐条判定为“句中无典故”的句子。
# 选取标准：不含前代人物字号、不含承载具体事件的地名、不含前代作品引用、
# 不含固定典故意象，纯粹写景、抒情、叙事。
# 逐条判定结果保存在 configs/task2_negatives_curated.json，
# 可用 artifacts/tests/_validate_curation.py 校验其确实来自 train_task1。
_CURATED_PATH = Path(__file__).resolve().parent.parent / "configs" / "task2_negatives_curated.json"
CURATED_NEGATIVES: list[str] = json.loads(_CURATED_PATH.read_text(encoding="utf-8"))


'''

text = text[:i] + new_block + text[j:]
target.write_text(text, encoding="utf-8")
print("patched:", target)
print("curated negatives:", len(json.loads(_CURATED_PATH.read_text(encoding='utf-8'))))
