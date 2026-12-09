"""S0 口径诊断：验证「BLEU/sim 偏低」是评分器问题还是验证集样本问题。

做法：
1. 逐字 diff 我们复刻的官方基线提示词 与 官方 run.py 原文重建的提示词；
2. 按金标答案长度分层重算 BLEU / BERTScore，看短金标是否是分数塌陷的机制；
3. 用 effective_order=True 重算（sacrebleu 对短参考更宽容）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import read_json  # noqa: E402
from prompt_lib import build_task1_messages  # noqa: E402
from score import compute_bleu, compute_bertscore  # noqa: E402

GOLD = json.loads((ROOT / "artifacts" / "dev_task1.json").read_text(encoding="utf-8"))["records"]
PRED = json.loads((ROOT / "_pull" / "preds_zero_shot.json").read_text(encoding="utf-8"))["task1"]
BY = {r["idx"]: r for r in PRED}

# ---------------------------------------------------------------- 1. 提示词逐字 diff


def official_prompt(item: dict) -> str:
    """按官方 run.py 原文逐字重建（缩进与 json.dumps 参数都照抄）。"""
    return f"""
        我会给你提供一个 JSON 数据，格式如下：
        - **"title"**：古诗词的标题
        - **"author"**：古诗词的作者
        - **"content"**：古诗词的内容
        - **"qa_words"**：古诗词中需要翻译的词语
        - **"qa_sents"**：古诗词中需要提供白话文译文的句子
        - **"choose"**：一个包含多个选项的字典，每个选项代表该诗词可能表达的情感

        这是我的数据：
        ```json
        {json.dumps(item, ensure_ascii=False, indent=4)}
        ```

        ### 你的任务：
        请你根据提供的数据，生成如下 JSON 格式的结果：
        - **"ans_qa_words"**：对 `"qa_words"` 词语的含义进行解释
        - **"ans_qa_sents"**：对 `"qa_sents"` 句子提供白话文译文
        - **"choose_id"**：从 `"choose"` 选项中选择最符合该古诗词情感的标号，仅输出对应的字母

        ### **输出格式示例：**
        {{
            "idx": {item.get("idx", 0)},
            "ans_qa_words": {{
                "词语1": "词语1的含义",
                "词语2": "词语2的含义",
                "词语3": "词语3的含义"
            }},
            "ans_qa_sents": {{
                "句子1": "句子1的白话文翻译",
                "句子2": "句子2的白话文翻译"
            }},
            "choose_id": ""
        }}
        ### **注意事项：**
        1. **仅返回 JSON 结果，不需要额外解释或输出其他内容。**
        2. **请确保 `"choose_id"` 只输出选项的字母，不要附加其他文本。**
        3. **请保持输出格式整洁，符合 JSON 规范。**
        """


def norm(s: str) -> str:
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


print("=" * 78)
print("1. 提示词逐字 diff（忽略行首缩进与行尾空白）")
print("=" * 78)
mismatch = 0
for g in GOLD[:3]:
    item = {
        "title": g["title"],
        "author": g.get("author", ""),
        "content": g["content"],
        "qa_words": g["qa_words"],
        "qa_sents": g["qa_sents"],
        "choose": g["choose"],
    }
    off = norm(official_prompt(item))
    ours = norm(build_task1_messages(item, exemplars=None, style="baseline")[1]["content"])
    same = off == ours
    mismatch += 0 if same else 1
    print(f"  idx={g['idx']:3d} {'一致 ✅' if same else '不一致 ❌'}")
    if not same:
        import difflib

        for d in difflib.unified_diff(
            off.splitlines(), ours.splitlines(), "官方", "我们", lineterm="", n=1
        ):
            print("      " + d)
print(f"  → 前 3 条中不一致: {mismatch} 条")

# ---------------------------------------------------------------- 2. 分层重算

print()
print("=" * 78)
print("2. 按金标长度分层重算（验证「短金标 → 分数塌陷」机制）")
print("=" * 78)

word_triples = []
sent_triples = []
for g in GOLD:
    p = BY.get(g["idx"])
    if not p:
        continue
    for k, ref in (g.get("ans_qa_words") or {}).items():
        word_triples.append((str(p.get("ans_qa_words", {}).get(k, "")), str(ref), len(str(ref).strip())))
    for k, ref in (g.get("ans_qa_sents") or {}).items():
        sent_triples.append((str(p.get("ans_qa_sents", {}).get(k, "")), str(ref), len(str(ref).strip())))


def report(label, triples):
    if not triples:
        return
    preds = [t[0] for t in triples]
    refs = [t[1] for t in triples]
    bleu = compute_bleu(preds, refs, tokenize="zh")
    bleu_eo = compute_bleu(preds, refs, tokenize="zh", use_effective_order=True)
    bs = compute_bertscore(preds, refs, device="cpu")
    print(
        f"  {label:26s} n={len(triples):3d}  BLEU={bleu['score']:.4f}  "
        f"BLEU(eff)={bleu_eo['score']:.4f}  sim={bs['f1']:.4f}"
    )


report("全部词条", word_triples)
report("全部诗句", sent_triples)
print("  -- 按金标长度分层 --")
for lo, hi, name in [(0, 4, "金标 <4 字"), (4, 8, "金标 4-7 字"), (8, 10**9, "金标 >=8 字")]:
    subset = [t for t in word_triples if lo <= t[2] < hi]
    report(f"  词条 {name}", subset)
for lo, hi, name in [(0, 8, "金标 <8 字"), (8, 10**9, "金标 >=8 字")]:
    subset = [t for t in sent_triples if lo <= t[2] < hi]
    report(f"  诗句 {name}", subset)

print()
print("  -- 只在「金标 >=4 字」的子集上（BLEU-4 有定义）--")
report("词条 金标>=4字", [t for t in word_triples if t[2] >= 4])
report("诗句 金标>=4字", [t for t in sent_triples if t[2] >= 4])
print()
print("  -- 只在「金标 >=8 字」的子集上 --")
report("词条 金标>=8字", [t for t in word_triples if t[2] >= 8])
report("诗句 金标>=8字", [t for t in sent_triples if t[2] >= 8])
