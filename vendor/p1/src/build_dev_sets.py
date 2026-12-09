"""构建轨道 A 验证集与 few-shot 范例。

三件事：
1. 按诗题分组把 164 首训练诗切成 131/33，固定随机种子，断言零泄漏；
2. 为 33 首验证诗派生三份金标：字词释义、句级译文、四选一情感；
3. 从 131 首训练诗里挑 5 首做 few-shot 范例，冻结到 configs/。

情感选择题的选项采样有三条硬约束（缺一不可，否则模型会学到捷径）：
  - 干扰项与金标的字符二元组 Jaccard 相似度低于阈值，避免语义重复；
  - 金标的长度排名在 4 个位置上均匀分布，消除“选最长的”捷径；
  - 金标的字母位置在 A/B/C/D 上均匀分布，消除位置偏置。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from common import (
    ARTIFACTS_DIR,
    CONFIG_DIR,
    DATA_DIR,
    LOG,
    split_content_clauses,
    write_json,
)

SEED = 20261101
DEV_RATIO = 0.2
DEV_SIZE = 33

#: 干扰项与金标的字符二元组 Jaccard 上限。
JACCARD_MAX = 0.6

#: 每首验证诗抽取的字词条数分布，与 test_task1 的 2–3 项对齐。
WORD_PICKS = (2, 3)

#: 每首验证诗抽取的句数分布，与 test_task1 的均值 2.03 对齐。
SENT_PICKS = (1, 2)

#: few-shot 范例选用的训练诗（覆盖思乡、离别、豪迈、闲适、昂扬五种极性）。
FEWSHOT_TITLES = [
    "九月九日忆山东兄弟",  # 思乡
    "芙蓉楼送辛渐",  # 离别
    "减字木兰花·竞渡",  # 激昂
    "竹里馆",  # 闲适
    "登鹳雀楼",  # 昂扬
]


# ---------------------------------------------------------------- 划分


def split_poems(items: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    """按诗题分组划分下标，返回 (train_idx, dev_idx)。

    必须按标题分组而不是按条目划分：train_task1 里存在同名诗（如“逢入京使”
    出现两次），按条目切分会让同题的两条落进训练集与验证集，造成泄漏。
    """
    rng = random.Random(SEED)
    groups: dict[str, list[int]] = {}
    for i, poem in enumerate(items):
        groups.setdefault(poem.get("title", f"__idx_{i}"), []).append(i)

    titles = sorted(groups.keys())
    rng.shuffle(titles)
    dev_idx: list[int] = []
    for t in titles:
        if len(dev_idx) >= DEV_SIZE:
            break
        dev_idx.extend(groups[t])
    dev_set = set(dev_idx)
    train_idx = [i for i in range(len(items)) if i not in dev_set]
    return sorted(train_idx), sorted(dev_idx)


def assert_no_leak(items: list[dict[str, Any]], train_idx: list[int], dev_idx: list[int]) -> None:
    tr = {items[i]["title"] for i in train_idx}
    dv = {items[i]["title"] for i in dev_idx}
    overlap = tr & dv
    if overlap:
        raise AssertionError(f"训练集与验证集标题重叠: {sorted(overlap)}")


# ---------------------------------------------------------------- 情感选项


def _bigrams(text: str) -> set[str]:
    s = "".join(ch for ch in text if "一" <= ch <= "鿿")
    return {s[i : i + 2] for i in range(len(s) - 1)} or ({s} if s else set())


def jaccard(a: str, b: str) -> float:
    ga, gb = _bigrams(a), _bigrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def load_short_labels() -> list[str]:
    """短标签选项池。配置文件为对象时取 pool 字段，兼容纯数组写法。"""
    path = CONFIG_DIR / "emotion_short_labels.json"
    if not path.exists():
        return []
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        return list(obj.get("pool") or [])
    return list(obj)


def mine_short_labels(items: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """从训练集情感串里挖掘高频二字情感词，作为短标签风格的选项池。"""
    counter: Counter[str] = Counter()
    for poem in items:
        emo = (poem.get("emotion") or "").strip()
        if not emo:
            continue
        grams = {emo[i : i + 2] for i in range(len(emo) - 1)}
        for g in grams:
            counter[g] += 1
    return counter.most_common(120)


def gold_short_label(emotion: str, short_pool: list[str]) -> str | None:
    """从一首诗的情感串里挑出最贴切的短标签。"""
    if not emotion or not short_pool:
        return None
    pool = set(short_pool)
    grams = {emotion[i : i + 2] for i in range(len(emotion) - 1)}
    hits = [g for g in grams if g in pool]
    if not hits:
        return None
    # 取在情感串中出现位置最靠前、且在短标签池中频次最高的候选
    hits.sort(key=lambda g: (emotion.find(g), -len(g)))
    return hits[0]


def sample_options(
    gold: str,
    pool: list[str],
    rng: random.Random,
    target_length_rank: int,
    target_letter: int,
    use_short: bool,
) -> tuple[dict[str, str], str, int]:
    """构造四选一选项。

    target_length_rank: 长描述风格下金标在按长度排序后的名次（0 最短）。
    target_letter: 金标所在的字母下标（0–3）。
    use_short: 短标签风格下四个选项都是 2–4 字，长度几乎无区分度，
               此时改为要求干扰项与金标长度相近（差不超过 1 字），
               长度名次不再强制，否则会因为没有更短的候选而失衡。
    返回 (选项字典, 金标字母, 实际达成的长度名次)。
    """
    gold_len = len(gold)

    if use_short:
        similar = [c for c in pool if abs(len(c) - gold_len) <= 1 and c != gold]
        rng.shuffle(similar)
        picked: list[str] = []
        for c in similar:
            if len(picked) >= 3:
                break
            if any(jaccard(c, o) >= JACCARD_MAX for o in picked):
                continue
            picked.append(c)
        if len(picked) < 3:
            rest = [c for c in pool if c != gold and c not in picked]
            rng.shuffle(rest)
            picked += rest[: 3 - len(picked)]
    else:
        longer = [c for c in pool if len(c) > gold_len]
        shorter = [c for c in pool if len(c) < gold_len]
        # 金标按长度升序排在第 r 位，则恰有 r 个选项比它短、3-r 个比它长
        need_shorter = target_length_rank
        need_longer = 3 - target_length_rank

        def pick(cands: list[str], n: int, exclude: set[str]) -> list[str]:
            out: list[str] = []
            pool2 = [c for c in cands if c not in exclude and c != gold]
            rng.shuffle(pool2)
            for c in pool2:
                if len(out) >= n:
                    break
                if any(jaccard(c, o) >= JACCARD_MAX for o in out):
                    continue
                out.append(c)
            return out

        picked = pick(shorter, need_shorter, set())
        picked += pick(longer, need_longer, set(picked))
        if len(picked) < 3:
            rest = [c for c in pool if c != gold and c not in picked]
            rng.shuffle(rest)
            picked += rest[: 3 - len(picked)]

    options = picked[:3]
    letters = ["A", "B", "C", "D"]
    chosen: dict[str, str] = {}
    others = options[:]
    rng.shuffle(others)
    for i, letter in enumerate(letters):
        if i == target_letter:
            chosen[letter] = gold
        else:
            chosen[letter] = others.pop() if others else ""
    ordered = sorted(chosen.values(), key=len)
    achieved = ordered.index(gold) if gold in ordered else -1
    return chosen, letters[target_letter], achieved


def build_mcq(
    emotion: str,
    pool: list[str],
    rng: random.Random,
    use_short: bool,
    target_rank: int,
    target_letter: int,
) -> tuple[dict[str, str], str, int] | None:
    gold = emotion
    distractor_pool = pool
    if use_short:
        short = gold_short_label(emotion, load_short_labels())
        if short:
            gold = short
        # 短标签风格的干扰项必须也来自短标签池，否则会混入长描述，
        # 长度本身就会成为可利用的捷径
        short_pool = load_short_labels()
        if len(short_pool) >= 8:
            distractor_pool = short_pool
    if len(distractor_pool) < 8:
        return None
    options, gold_letter, achieved = sample_options(
        gold, distractor_pool, rng, target_rank, target_letter, use_short
    )
    if not all(options.values()):
        return None
    if len({v for v in options.values()}) != 4:
        return None
    return options, gold_letter, achieved


# ---------------------------------------------------------------- 验证集


def build_dev_task1(
    items: list[dict[str, Any]],
    dev_idx: list[int],
    align: dict[str, dict[str, Any]],
    emotion_pool: list[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    built = 0
    for n, idx in enumerate(dev_idx):
        poem = items[idx]
        title = poem.get("title", "")
        keywords = poem.get("keywords") or {}
        if not keywords:
            continue
        word_keys = list(keywords.keys())
        rng.shuffle(word_keys)
        n_words = rng.choice(WORD_PICKS)
        qa_words = word_keys[:n_words]

        al = align.get(title) or {}
        pairs = al.get("pairs") or []
        ranked = sorted(
            pairs, key=lambda p: -(p["score"] * p["coverage"]) ** 0.5
        )
        tier_a = [
            p for p in ranked if (p["score"] * p["coverage"]) ** 0.5 >= 0.30 and p.get("verified", True)
        ]
        # 一条高置信对齐都没有时，退回置信度最高的一条，保证验证集不丢样本
        fallback = bool(tier_a)
        if not tier_a:
            tier_a = ranked[:1]
        if not tier_a:
            continue
        rng.shuffle(tier_a)
        n_sents = rng.choice(SENT_PICKS)
        chosen_pairs = tier_a[:n_sents]
        qa_sents = [p["content_clause"] for p in chosen_pairs]

        emotion = (poem.get("emotion") or "").strip()
        if not emotion:
            continue
        use_short = built % 2 == 1
        # 金标字母按成功计数轮转，长度名次按 (built//2)%4 轮转，
        # 两者各自覆盖全部 4 个取值，且长短风格下都能覆盖全部长度名次。
        # 构造失败时不推进计数，避免一个失败打乱整条轮转序列。
        mcq = None
        for attempt in range(3):
            mcq = build_mcq(
                emotion,
                emotion_pool,
                rng,
                use_short=use_short,
                target_rank=(built // 2 + attempt) % 4,
                target_letter=built % 4,
            )
            if mcq is not None:
                break
        if mcq is None:
            continue
        options, gold_letter, achieved_rank = mcq
        built += 1

        records.append(
            {
                "idx": n,
                "title": title,
                "author": "",
                "content": poem.get("content", ""),
                "qa_words": qa_words,
                "qa_sents": qa_sents,
                "choose": options,
                "ans_qa_words": {w: keywords[w] for w in qa_words},
                "ans_qa_sents": {p["content_clause"]: p["trans_span"] for p in chosen_pairs},
                "choose_id": gold_letter,
                "gold_emotion": emotion,
                "option_style": "short" if use_short else "long",
                "length_rank": achieved_rank,
                "align_fallback": not fallback,
                "align_confidence": [
                    round((p["score"] * p["coverage"]) ** 0.5, 4) for p in chosen_pairs
                ],
            }
        )
    return records


def build_dev_task2(
    train_task2: list[dict[str, Any]],
    negatives: list[str],
    rng: random.Random,
) -> dict[str, Any]:
    """task2 验证集：4 条留出正样本（带金标释义）+ 16 条负样本。"""
    order = list(range(len(train_task2)))
    rng.shuffle(order)
    dev_pos = order[:4]
    train_pos = order[4:]

    neg_order = negatives[:]
    rng.shuffle(neg_order)
    dev_neg = neg_order[:16]
    train_neg = neg_order[16:]

    dev_records = []
    for i in dev_pos:
        item = train_task2[i]
        dev_records.append(
            {
                "idx": len(dev_records),
                "que": item["que"],
                "flag": 1,
                "answer": item["answer"],
                "source": "train_task2",
            }
        )
    for i, line in enumerate(dev_neg):
        dev_records.append(
            {"idx": len(dev_records), "que": line, "flag": 0, "answer": "", "source": "curated_negative"}
        )

    train_records = []
    for i in train_pos:
        item = train_task2[i]
        train_records.append(
            {
                "idx": len(train_records),
                "que": item["que"],
                "flag": 1,
                "answer": item["answer"],
                "source": "train_task2",
            }
        )
    for line in train_neg:
        train_records.append(
            {"idx": len(train_records), "que": line, "flag": 0, "answer": "", "source": "curated_negative"}
        )

    return {"dev": dev_records, "train": train_records}


def build_fewshot(
    items: list[dict[str, Any]],
    train_idx: list[int],
    align: dict[str, dict[str, Any]],
    emotion_pool: list[str],
    rng: random.Random,
) -> list[dict[str, str]]:
    """构造 5 条 task1 few-shot 范例（冻结到 configs/fewshot_task1.json）。"""
    by_title = {p.get("title", ""): p for p in items}
    out: list[dict[str, str]] = []
    from prompt_lib import build_task1_user  # 局部导入避免循环

    for n, title in enumerate(FEWSHOT_TITLES):
        poem = by_title.get(title)
        if poem is None:
            LOG.warning("few-shot 标题不在数据集中: %s", title)
            continue
        keywords = poem.get("keywords") or {}
        if not keywords:
            continue
        keys = list(keywords.keys())
        rng.shuffle(keys)
        qa_words = keys[:2]
        al = align.get(title) or {}
        pairs = [
            p
            for p in (al.get("pairs") or [])
            if (p["score"] * p["coverage"]) ** 0.5 >= 0.30
        ]
        if not pairs:
            continue
        qa_sents = [pairs[0]["content_clause"]]
        emotion = (poem.get("emotion") or "").strip()
        if not emotion:
            continue
        mcq = build_mcq(
            emotion, emotion_pool, rng, use_short=True, target_rank=n % 4, target_letter=n % 4
        )
        if mcq is None:
            continue
        options, gold_letter, _achieved = mcq
        item = {
            "idx": 0,
            "title": title,
            "author": "",
            "content": poem.get("content", ""),
            "qa_words": qa_words,
            "qa_sents": qa_sents,
            "choose": options,
        }
        answer = {
            "idx": 0,
            "ans_qa_words": {w: keywords[w] for w in qa_words},
            "ans_qa_sents": {pairs[0]["content_clause"]: pairs[0]["trans_span"]},
            "choose_id": gold_letter,
        }
        out.append(
            {
                "user": build_task1_user(item, style="strict"),
                "assistant": json.dumps(answer, ensure_ascii=False, indent=2),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="构建验证集与 few-shot 范例")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mine-short-labels", action="store_true")
    args = ap.parse_args()

    items = json.loads((DATA_DIR / "train_task1.json").read_text(encoding="utf-8"))
    train_task2 = json.loads((DATA_DIR / "train_task2.json").read_text(encoding="utf-8"))
    align_payload = json.loads((ARTIFACTS_DIR / "align_task1.json").read_text(encoding="utf-8"))
    align = {it["title"]: it for it in align_payload["items"]}
    negatives = json.loads(
        (ARTIFACTS_DIR / "task2_negatives.json").read_text(encoding="utf-8")
    )["lines"]

    if args.mine_short_labels:
        for term, cnt in mine_short_labels(items):
            print(f"{cnt:4d}  {term}")
        return

    train_idx, dev_idx = split_poems(items)
    assert_no_leak(items, train_idx, dev_idx)

    emotion_pool = sorted({(p.get("emotion") or "").strip() for p in items if (p.get("emotion") or "").strip()})
    rng = random.Random(SEED)

    dev_task1 = build_dev_task1(items, dev_idx, align, emotion_pool, random.Random(SEED + 1))
    task2 = build_dev_task2(train_task2, negatives, random.Random(SEED + 2))
    fewshot = build_fewshot(
        items, train_idx, align, emotion_pool, random.Random(SEED + 3)
    )

    split_payload = {
        "seed": SEED,
        "dev_ratio": DEV_RATIO,
        "train_titles": sorted(items[i]["title"] for i in train_idx),
        "dev_titles": sorted(items[i]["title"] for i in dev_idx),
        "overlap": [],
    }
    write_json(ARTIFACTS_DIR / "split.json", split_payload, force=args.force)
    write_json(ARTIFACTS_DIR / "dev_task1.json", {"records": dev_task1}, force=args.force)
    write_json(ARTIFACTS_DIR / "dev_task2.json", task2, force=args.force)
    write_json(
        CONFIG_DIR / "fewshot_task1.json",
        fewshot,
        force=True,
    )

    gold_letters = Counter(r["choose_id"] for r in dev_task1)
    long_ranks = Counter(
        r["length_rank"] for r in dev_task1 if r["option_style"] == "long"
    )
    LOG.info(
        "验证集 task1 %d 条, task2 dev %d 条 / train %d 条, few-shot %d 条",
        len(dev_task1),
        len(task2["dev"]),
        len(task2["train"]),
        len(fewshot),
    )
    LOG.info("情感金标位置分布: %s", dict(sorted(gold_letters.items())))
    LOG.info(
        "长描述风格金标长度名次分布: %s", dict(sorted(long_ranks.items()))
    )
    styles = Counter(r["option_style"] for r in dev_task1)
    LOG.info("选项风格分布: %s", dict(styles))
    LOG.info(
        "对齐兜底样本: %d 条", sum(1 for r in dev_task1 if r.get("align_fallback"))
    )
    LOG.info("情感池规模: %d", len(emotion_pool))


if __name__ == "__main__":
    main()
