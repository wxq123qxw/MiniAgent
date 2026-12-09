"""合成监督微调数据。

设计要点：推理时模型的提示词一次要求同时给出字词释义、诗句译文与情感选项，
因此**每一条 task1 训练样本都使用与推理完全相同的官方提示词结构**，只是
被问的词条/句子子集与干扰项组合不同。拆成"只问词"或"只问句"的单字段样本
会让模型学到与推理不一致的输出习惯，因此本模块不这样做。

产出的样本类型：
  T1-FULL  官方提示词 → 完整 JSON（字词 + 诗句 + 情感字母），每首多份变体
  T1-T     整首译文样本，教模型掌握本语料的译文措辞（BLEU 奖励的就是这种贴合）
  T2       典故样本，few-shot 提示 → {flag, answer}
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    LOG,
    write_jsonl,
)
from build_dev_sets import build_mcq, load_short_labels
from prompt_lib import (
    OFFICIAL_SYSTEM_PROMPT,
    TASK2_SYSTEM_PROMPT,
    build_task1_user,
    build_task2_user,
)

#: 每首训练诗生成多少份 task1 变体。
#:
#: 变体数量的下限由**情感选项的多样性**决定，而不是词句覆盖：
#: ``target_letter = v % 4`` 让每个金标字母出现 v/4 次，``use_short = v % 2 == 1``
#: 让长短选项风格各占一半，``target_rank = (v // 2) % 4`` 让长度名次四档轮转。
#: 取 12 时：每个金标字母 3 次、长短各 6 次、长度名次各 3 次，覆盖完整而训练量减半。
VARIANTS_PER_POEM = 12

#: 每条 task2 样本使用的 few-shot 范例条数。
T2_FEWSHOT_K = 4

#: 每首训练诗最多抽取的词条数。
MAX_WORDS_PER_POEM = 8

#: 句级样本的置信度下限。
SENT_CONF_MIN = 0.30


def _messages(system: str, user: str, assistant: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def build_task1_full_samples(
    items: list[dict[str, Any]],
    train_titles: set[str],
    align: dict[str, dict[str, Any]],
    emotion_pool: list[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for poem in items:
        if poem.get("title", "") not in train_titles:
            continue
        keywords = poem.get("keywords") or {}
        if not keywords:
            continue
        emotion = (poem.get("emotion") or "").strip()
        if not emotion:
            continue
        al = align.get(poem.get("title", "")) or {}
        pairs = [
            p
            for p in (al.get("pairs") or [])
            if (p["score"] * p["coverage"]) ** 0.5 >= SENT_CONF_MIN
        ]
        word_keys = list(keywords.keys())
        for v in range(VARIANTS_PER_POEM):
            rng.shuffle(word_keys)
            n_words = rng.choice((2, 3))
            qa_words = word_keys[:n_words]
            if pairs:
                rng.shuffle(pairs)
                n_sents = rng.choice((1, 2))
                chosen = pairs[:n_sents]
                qa_sents = [p["content_clause"] for p in chosen]
            else:
                chosen = []
                qa_sents = []
            use_short = (v % 2 == 1)
            mcq = build_mcq(
                emotion,
                emotion_pool,
                rng,
                use_short=use_short,
                target_rank=(v // 2) % 4,
                target_letter=v % 4,
            )
            if mcq is None:
                continue
            options, gold_letter, _ = mcq
            item = {
                "idx": 0,
                "title": poem.get("title", ""),
                "author": "",
                "content": poem.get("content", ""),
                "qa_words": qa_words,
                "qa_sents": qa_sents,
                "choose": options,
            }
            answer = {
                "idx": 0,
                "ans_qa_words": {w: keywords[w] for w in qa_words},
                "ans_qa_sents": {p["content_clause"]: p["trans_span"] for p in chosen},
                "choose_id": gold_letter,
            }
            sample = _messages(
                OFFICIAL_SYSTEM_PROMPT,
                build_task1_user(item, style="strict"),
                json.dumps(answer, ensure_ascii=False, indent=2),
            )
            sample["type"] = "T1-FULL"
            sample["title"] = poem.get("title", "")
            samples.append(sample)
    return samples


def build_task1_translation_samples(
    items: list[dict[str, Any]],
    train_titles: set[str],
) -> list[dict[str, Any]]:
    """整首译文样本：教模型使用本语料的译文措辞，而不是泛化的文学翻译。"""
    prompt_tpl = (
        "请把下面这首古诗翻译成白话文，要求逐句对应、用词贴近常见白话译文。\n\n"
        "```json\n{payload}\n```\n\n"
        "### 输出要求\n1. **仅输出译文正文，不要解释、不要分段编号。**\n"
        "2. **保持与原诗相同的句子顺序。**"
    )
    samples: list[dict[str, Any]] = []
    for poem in items:
        if poem.get("title", "") not in train_titles:
            continue
        trans = (poem.get("trans") or "").strip()
        if not trans:
            continue
        payload = json.dumps(
            {"title": poem.get("title", ""), "content": poem.get("content", "")},
            ensure_ascii=False,
            indent=4,
        )
        sample = _messages(
            OFFICIAL_SYSTEM_PROMPT,
            prompt_tpl.format(payload=payload),
            trans,
        )
        sample["type"] = "T1-T"
        sample["title"] = poem.get("title", "")
        samples.append(sample)
    return samples


def build_task2_samples(
    task2_train: list[dict[str, Any]],
    rng: random.Random,
    rounds: int = 3,
) -> list[dict[str, Any]]:
    """task2 样本：每条用不同的 few-shot 组合，混合正负例，防止学到"总是有典故"。"""
    positives = [r for r in task2_train if r["flag"] == 1]
    negatives = [r for r in task2_train if r["flag"] == 0]
    samples: list[dict[str, Any]] = []
    for round_idx in range(rounds):
        rng.shuffle(positives)
        rng.shuffle(negatives)
        for rec in task2_train:
            pool: list[dict[str, Any]] = []
            p_take = positives[: max(1, T2_FEWSHOT_K // 2)]
            n_take = negatives[: T2_FEWSHOT_K - len(p_take)]
            pool.extend(p_take)
            pool.extend(n_take)
            rng.shuffle(pool)
            if rec in pool:
                pool.remove(rec)
            body = []
            for ex in pool[:T2_FEWSHOT_K]:
                body.append(
                    "【示例】诗句：" + ex["que"] + "\n"
                    "输出：" + json.dumps(
                        {"idx": 0, "flag": ex["flag"], "answer": ex["answer"]},
                        ensure_ascii=False,
                    )
                )
            user = (
                "\n\n".join(body)
                + "\n\n【待判断】\n"
                + build_task2_user({"que": rec["que"]})
            )
            answer = {
                "idx": 0,
                "flag": rec["flag"],
                "answer": rec["answer"],
            }
            sample = _messages(TASK2_SYSTEM_PROMPT, user, json.dumps(answer, ensure_ascii=False))
            sample["type"] = "T2"
            sample["title"] = ""
            samples.append(sample)
    return samples


def main() -> None:
    ap = argparse.ArgumentParser(description="合成监督微调数据")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    items = json.loads((DATA_DIR / "train_task1.json").read_text(encoding="utf-8"))
    split = json.loads((ARTIFACTS_DIR / "split.json").read_text(encoding="utf-8"))
    align_payload = json.loads((ARTIFACTS_DIR / "align_task1.json").read_text(encoding="utf-8"))
    align = {it["title"]: it for it in align_payload["items"]}
    task2 = json.loads((ARTIFACTS_DIR / "dev_task2.json").read_text(encoding="utf-8"))

    train_titles = set(split["train_titles"])
    emotion_pool = sorted(
        {(p.get("emotion") or "").strip() for p in items if (p.get("emotion") or "").strip()}
    )
    rng = random.Random(20261104)

    s1 = build_task1_full_samples(items, train_titles, align, emotion_pool, rng)
    s2 = build_task1_translation_samples(items, train_titles)
    s3 = build_task2_samples(task2["train"], rng)

    samples = s1 + s2 + s3
    rng.shuffle(samples)
    out = write_jsonl(ARTIFACTS_DIR / "sft_train.jsonl", samples, force=args.force)

    from collections import Counter

    counts = Counter(s["type"] for s in samples)
    LOG.info("SFT 样本 %d 条 -> %s", len(samples), out)
    LOG.info("类型分布: %s", dict(counts))
    LOG.info(
        "短标签池 %d, 训练诗 %d 首, dev 诗 %d 首",
        len(load_short_labels()),
        len(train_titles),
        len(split["dev_titles"]),
    )
    dev_leak = {s["title"] for s in samples if s["title"]} & set(split["dev_titles"])
    LOG.info("与验证集重叠的标题数: %d", len(dev_leak))
    if dev_leak:
        raise AssertionError(f"SFT 数据包含验证集标题: {sorted(dev_leak)}")


if __name__ == "__main__":
    main()
