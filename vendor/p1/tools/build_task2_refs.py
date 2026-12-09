"""为测试集 task2 构造「参考答案代理」，补上官方私有参考答案缺失造成的能力缺口。

背景：官方 `test_task2.json` 只有 `que`（诗句），参考答案由主办方私有持有。
我们为 125 条测试集人工标注了 `flag` 与 `reason`（典故出处的一句话注解），
**但没有参考答案正文**。于是 `score.py` 的官方 Task2 公式
`Task2 = (flag_acc + answer_BERTScore) / 2` 在测试集上退化为：

    flag_acc = 0.76, answer_BERTScore = 0.0（无可比对条目）→ Task2 = 0.38

这个 0.38 **不是模型能力分，而是「尺子缺了一段」的表现**——直接写进报告会误导。

本脚本把人工标注的 `reason` 抽成参考答案代理（`artifacts/task2_answer_refs.json`），
使 `score.py --answer-refs` 能在测试集上算出可解释的答案相似度。

**口径声明（必须随分数一起给出）：**
- 这是**代理参考答案**，不是官方参考答案。绝对值与轨道 A（验证集，官方风格的长答案）
  的 answer_BERTScore **不可比**；
- 代理答案比官方参考答案短得多（人工 reason 6–30 字，官方答案通常 50–150 字），
  因此 BERTScore 的 precision 会系统性偏低，**recall（参考答案关键点是否被覆盖）才是可解释的部分**；
- 只用于**系统之间的横向对比**（零样本 vs 各 LoRA 组），不用于跨口径比较。

另外单独输出 `uncertain` 名单：人工标注时认为 flag 存疑的条目，
在敏感性分析里可单独剔除重算 flag_acc。

用法：
    python tools/build_task2_refs.py
    python tools/build_task2_refs.py --out artifacts/task2_answer_refs.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ARTIFACTS / "task2_labels.json"))
    ap.add_argument("--out", default=str(ARTIFACTS / "task2_answer_refs.json"))
    args = ap.parse_args()

    lab = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    recs = lab["records"] if isinstance(lab, dict) and "records" in lab else lab

    refs: dict[str, str] = {}
    uncertain: list[int] = []
    n_flag1 = 0
    for r in recs:
        idx = r.get("idx")
        if int(r.get("flag", 0)) != 1:
            continue
        n_flag1 += 1
        if r.get("uncertain"):
            uncertain.append(idx)
        reason = str(r.get("reason", "")).strip()
        if reason and not r.get("uncertain"):
            refs[str(idx)] = reason

    out = {
        "note": (
            "测试集 task2 的参考答案代理：来自人工标注的 reason 字段（典故出处的一句话注解）。"
            "官方参考答案私有持有，本文件只是代理，绝对值与验证集（轨道 A）不可比，"
            "仅用于系统间横向对比；BERTScore 的 recall 分量（关键点覆盖）比 F1 更可解释。"
        ),
        "source": "artifacts/task2_labels.json (人工标注 reason)",
        "counts": {
            "n_records": len(recs),
            "n_flag1": n_flag1,
            "n_refs": len(refs),
            "n_uncertain": len(uncertain),
        },
        "uncertain_idx": uncertain,
        "refs": refs,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {p}")
    print(json.dumps(out["counts"], ensure_ascii=False))
    lens = sorted(len(v) for v in refs.values())
    if lens:
        print(f"参考代理长度：最短 {lens[0]} / 中位 {lens[len(lens)//2]} / 最长 {lens[-1]} 字")


if __name__ == "__main__":
    main()
