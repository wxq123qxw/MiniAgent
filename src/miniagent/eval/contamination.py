"""few-shot 污染检查（审计 P0-1）。

**问题**：`vendor/p1/configs/fewshot_task1.json` 的 5 条范例带有**完整诗作内容与金标答案**。
如果某个评测集里的记录与这 5 首诗同题，那么任何使用这些范例的配置（B1，以及角色 prompt 里
带范例的 A2/A3/LG1/LG2）在这些记录上等于**直接读到了答案**——增益不再来自方法。

实测（本次）：`eval_task1_p1dev` 的 idx=2（芙蓉楼送辛渐）与 idx=8（竹里馆）命中，
其金标字词答案「吴」「啸（xiào）」逐字出现在范例文件里；B1 相对 B0 的 poem_item 总增益
+0.1062 中 +0.1463（137.8%）来自这 2 条，剔除后 29 条的均值增益是 **−0.0014**。

**主评测集 `eval_task1_testlike` 是干净的**（构建时已排除 5 首 few-shot 标题），
所以主结论不受影响；受影响的只有 P1 口径子集上「用到 few-shot 范例」的配置。

本模块只做**检查**，不改数据：p1dev 必须保持与 P1 逐字节一致（方案 §5.3），
污染的处理方式是**报告时剔除并标注**，不是改评测集。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"
FEWSHOT_PATH = PROJECT_ROOT / "vendor" / "p1" / "configs" / "fewshot_task1.json"

FEWSHOT_TITLES: tuple[str, ...] = (
    "九月九日忆山东兄弟",
    "芙蓉楼送辛渐",
    "减字木兰花·竞渡",
    "竹里馆",
    "登鹳雀楼",
)

#: 已知且被接受的污染（p1dev 必须与 P1 逐字节一致，因此不能改数据，只能报告时剔除）
EXPECTED_CONTAMINATED: dict[str, tuple[int, ...]] = {
    "eval_task1_p1dev": (2, 8),
}


def _eval_files() -> list[Path]:
    return sorted(p for p in EVAL_DIR.glob("*.json") if p.name not in {"MANIFEST.json", "FROZEN_CONFIGS.schema.json"})


def _fewshot_blob() -> str:
    if not FEWSHOT_PATH.exists():
        return ""
    return json.dumps(json.loads(FEWSHOT_PATH.read_text(encoding="utf-8")), ensure_ascii=False)


def scan_fewshot_contamination(eval_dir: Path | None = None) -> dict[str, Any]:
    """扫描全部评测集，返回与 few-shot 范例同题的记录及其泄漏的金标字段。"""
    root = eval_dir or EVAL_DIR
    blob = _fewshot_blob()
    out: dict[str, Any] = {
        "fewshot_titles": list(FEWSHOT_TITLES),
        "fewshot_file": str(FEWSHOT_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "eval_sets": {},
    }
    for path in sorted(root.glob("*.json")):
        if path.name in {"MANIFEST.json", "FROZEN_CONFIGS.schema.json", "contamination_notes.json"}:
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(raw, dict) or "records" not in raw:
            continue
        hits: list[dict[str, Any]] = []
        for rec in raw.get("records") or []:
            title = rec.get("title")
            if title not in FEWSHOT_TITLES:
                continue
            leaked_words = [
                w for w, v in (rec.get("ans_qa_words") or {}).items() if v and v in blob
            ]
            leaked_sents = [
                s for s, v in (rec.get("ans_qa_sents") or {}).items() if v and v in blob
            ]
            hits.append(
                {
                    "idx": rec.get("idx"),
                    "title": title,
                    "leaked_gold_words": leaked_words,
                    "leaked_gold_sents": leaked_sents,
                }
            )
        out["eval_sets"][raw.get("eval_set", path.stem)] = {
            "n_records": len(raw.get("records") or []),
            "n_contaminated": len(hits),
            "contaminated": hits,
        }
    return out
