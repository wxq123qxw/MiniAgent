"""把零样本 / 各 LoRA 组的输出与金标并排打印，供报告引用为定性证据。

用法：
    python tools/show_examples.py                 # 打印 3 组对照
    python tools/show_examples.py --n 4 --words 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ART = ROOT / "artifacts"
PRED_DIR = ROOT / "preds"

TAGS = [("零样本", "zero_shot"), ("LoRA A", "lora_A"), ("LoRA B", "lora_B"), ("LoRA C", "lora_C")]


def find_pred_file(tag: str) -> Path | None:
    for cand in (PRED_DIR / tag / "predictions.json", PRED_DIR / f"{tag}_predictions.json"):
        if cand.exists():
            return cand
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="打印几首诗")
    ap.add_argument("--words", type=int, default=3, help="每首打印几个词条")
    args = ap.parse_args()

    gold = json.loads((ART / "dev_task1.json").read_text(encoding="utf-8"))["records"]
    preds = {}
    for label, tag in TAGS:
        p = find_pred_file(tag)
        if p:
            preds[label] = {r.get("idx"): r for r in json.loads(p.read_text(encoding="utf-8"))["task1"]}

    # 挑「各组差异最大」的首：按组间词条答案的不同数排序
    scored = []
    for g in gold:
        idx = g.get("idx")
        answers = []
        for label in preds:
            p = preds[label].get(idx, {})
            pw = p.get("ans_qa_words") or {}
            answers.append(tuple(pw.get(w, "") for w in (g.get("ans_qa_words") or {})))
        diff = len(set(answers))
        scored.append((diff, g))
    scored.sort(key=lambda x: -x[0])

    for _, g in scored[: args.n]:
        idx = g.get("idx")
        print("=" * 78)
        print(f"【{g.get('title', '（无题名）')}】 idx={idx}")
        print("-" * 78)
        for w, ref in list((g.get("ans_qa_words") or {}).items())[: args.words]:
            print(f"  词条「{w}」 金标：{ref}")
            for label in preds:
                pw = preds[label].get(idx, {}).get("ans_qa_words") or {}
                print(f"      {label:<8}: {pw.get(w, '(空)')}")
        for s, ref in list((g.get("ans_qa_sents") or {}).items())[:1]:
            print(f"  诗句「{s[:18]}…」 金标：{ref}")
            for label in preds:
                ps = preds[label].get(idx, {}).get("ans_qa_sents") or {}
                print(f"      {label:<8}: {ps.get(s, '(空)')}")
        print(f"  情感选项 金标：{g.get('choose_id')}")
        for label in preds:
            print(f"      {label:<8}: {preds[label].get(idx, {}).get('choose_id')}")
    print("=" * 78)


if __name__ == "__main__":
    main()
