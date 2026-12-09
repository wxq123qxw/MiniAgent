"""生成提交文件。

官方最终提交格式是一个 JSON 对象，含 task1 与 task2 两个数组，元素按 idx 升序，
idx 与输入文件严格一一对应。本模块只做三件事：按契约裁剪字段、校验结构、
输出 submit.json。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import (
    DATA_DIR,
    LOG,
    ROOT,
    audit_predictions,
    load_data,
    write_json,
)


def build_task1(preds: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_idx = {p.get("idx"): p for p in preds}
    out: list[dict[str, Any]] = []
    for item in items:
        p = by_idx.get(item.get("idx")) or {}
        words = p.get("ans_qa_words") or {}
        sents = p.get("ans_qa_sents") or {}
        choose = str(p.get("choose_id", "") or "").strip().upper()
        out.append(
            {
                "idx": item.get("idx"),
                "ans_qa_words": {w: str(words.get(w, "") or "") for w in item.get("qa_words", [])},
                "ans_qa_sents": {s: str(sents.get(s, "") or "") for s in item.get("qa_sents", [])},
                "choose_id": choose if choose in ("A", "B", "C", "D") else "",
            }
        )
    return out


def build_task2(preds: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_idx = {p.get("idx"): p for p in preds}
    out: list[dict[str, Any]] = []
    for item in items:
        p = by_idx.get(item.get("idx")) or {}
        flag = p.get("flag")
        flag = int(flag) if flag in (0, 1) else 0
        answer = str(p.get("answer", "") or "").strip()
        if flag == 0:
            answer = ""
        out.append({"idx": item.get("idx"), "flag": flag, "answer": answer})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="生成提交文件")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default=str(ROOT / "submit.json"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    preds = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    if isinstance(preds, list):
        preds = {"task1": preds, "task2": []}

    t1_items = load_data("test_task1.json")
    t2_items = load_data("test_task2.json")

    task1 = build_task1(preds.get("task1") or [], t1_items)
    task2 = build_task2(preds.get("task2") or [], t2_items)

    payload = {"task1": task1, "task2": task2}

    a1 = audit_predictions(task1, t1_items, "task1")
    a2 = audit_predictions(task2, t2_items, "task2")
    LOG.info("task1 合规率 %.4f，空字段率 %.4f", a1["compliance_rate"], a1["empty_rate"])
    LOG.info("task2 合规率 %.4f，空字段率 %.4f", a2["compliance_rate"], a2["empty_rate"])

    missing1 = {r["idx"] for r in task1} ^ {i["idx"] for i in t1_items}
    missing2 = {r["idx"] for r in task2} ^ {i["idx"] for i in t2_items}
    if missing1 or missing2:
        raise AssertionError(f"idx 不匹配: task1 {sorted(missing1)}, task2 {sorted(missing2)}")

    out = write_json(Path(args.out), payload, force=args.force)
    LOG.info(
        "提交文件已写入 %s (task1 %d 条, task2 %d 条)", out, len(task1), len(task2)
    )


if __name__ == "__main__":
    main()
