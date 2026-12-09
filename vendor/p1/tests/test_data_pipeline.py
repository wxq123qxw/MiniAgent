"""数据流水线测试：对齐、划分、选项均衡、SFT 泄漏检查。"""
import json
from collections import Counter
from pathlib import Path

import pytest

from align_sentences import (
    LOW_CONF_THRESHOLD,
    align_poem_dp,
    coverage_ratio,
    merge_llm_alignment,
    overlap_score,
    parse_llm_alignment,
)
from build_dev_sets import assert_no_leak, build_mcq, split_poems
from common import ARTIFACTS_DIR, DATA_DIR, load_data, read_jsonl
from curate_task2 import CURATED_NEGATIVES, TEST_TASK2_LABELS
from prompt_lib import ALLUSION_LEXICON, LookupDict, lexicon_hits

TRAIN1 = load_data("train_task1.json")
TEST1 = load_data("test_task1.json")
TRAIN2 = load_data("train_task2.json")
TEST2 = load_data("test_task2.json")


class TestAlignment:
    def test_alignment_is_monotonic(self):
        res = align_poem_dp(
            "烟笼寒水月笼沙，夜泊秦淮近酒家。",
            "迷离的月色下，轻烟笼罩寒水白沙，夜晚船只停泊在秦淮边靠近岸上的酒家。",
        )
        idx = [p.content_index for p in res.pairs]
        assert idx == sorted(idx)
        tidx = [p.trans_index for p in res.pairs]
        assert tidx == sorted(tidx)

    def test_alignment_covers_more_than_naive(self):
        """朴素按子句计数只能对齐 27.4%，DP 应当显著更高。"""
        res = align_poem_dp(TRAIN1[0]["content"], TRAIN1[0]["trans"], TRAIN1[0]["title"])
        assert res.coverage_ratio > 0.6

    def test_overlap_and_coverage(self):
        assert overlap_score("夜泊秦淮近酒家", "夜晚船只停泊在秦淮边靠近岸上的酒家") > 0.1
        assert coverage_ratio("夜泊秦淮近酒家", "夜晚船只停泊在秦淮边靠近岸上的酒家") > 0.8

    def test_llm_parse_requires_verbatim_substring(self):
        trans = "雄鸡啼鸣，曙光微寒，黄莺婉转，春色正浓"
        raw = json.dumps(
            [
                {"i": 0, "span": "雄鸡啼鸣"},
                {"i": 1, "span": "曙光微寒"},
                {"i": 2, "span": "这句不在译文里"},
            ],
            ensure_ascii=False,
        )
        got = parse_llm_alignment(raw, trans)
        assert got == {0: "雄鸡啼鸣", 1: "曙光微寒"}

    def test_merge_prefers_llm_for_low_confidence(self):
        # 原文与译文毫无重叠时，DP 的置信度必然低，此时二级模型结果应被采纳
        content = "孤帆远影碧空尽"
        trans = "只看见长江向天边流去"
        dp = align_poem_dp(content, trans)
        assert all(p.confidence < LOW_CONF_THRESHOLD for p in dp.pairs)
        merged = merge_llm_alignment(dp, {0: "只看见长江向天边流去"}, trans)
        assert any(p.source == "llm" for p in merged.pairs)

    def test_align_artifact_exists(self):
        path = ARTIFACTS_DIR / "align_task1.json"
        if not path.exists():
            pytest.skip("对齐产物尚未生成")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["summary"]["poems"] == len(TRAIN1)
        assert payload["summary"]["clause_coverage"] > 0.8


class TestSplit:
    def test_no_leak(self):
        train_idx, dev_idx = split_poems(TRAIN1)
        assert_no_leak(TRAIN1, train_idx, dev_idx)

    def test_split_covers_all(self):
        train_idx, dev_idx = split_poems(TRAIN1)
        assert sorted(train_idx + dev_idx) == list(range(len(TRAIN1)))

    def test_duplicate_titles_stay_together(self):
        train_idx, dev_idx = split_poems(TRAIN1)
        by_title = {}
        for i, p in enumerate(TRAIN1):
            by_title.setdefault(p["title"], []).append(i)
        for title, idxs in by_title.items():
            if len(idxs) > 1:
                in_train = [i in set(train_idx) for i in idxs]
                assert len(set(in_train)) == 1, f"{title} 被拆开了"


class TestOptionSampling:
    def test_gold_letter_balanced(self):
        train_idx, dev_idx = split_poems(TRAIN1)
        payload = json.loads((ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8"))
        letters = Counter(r["choose_id"] for r in payload["records"])
        assert set(letters) == {"A", "B", "C", "D"}
        n = sum(letters.values())
        # n=31 时完全均衡不可达，最紧的分布是每项相差不超过 1 条
        assert max(letters.values()) - min(letters.values()) <= 1

    def test_short_style_options_have_same_length(self):
        payload = json.loads((ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8"))
        shorts = [r for r in payload["records"] if r["option_style"] == "short"]
        assert shorts
        for r in shorts:
            lens = {len(v) for v in r["choose"].values()}
            assert len(lens) == 1, f"短标签选项长度不一致: {lens}"

    def test_long_style_length_rank_balanced(self):
        payload = json.loads((ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8"))
        longs = [r for r in payload["records"] if r["option_style"] == "long"]
        ranks = Counter(r["length_rank"] for r in longs)
        assert set(ranks) == {0, 1, 2, 3}

    def test_mcq_returns_four_distinct_options(self):
        import random

        pool = sorted({(p.get("emotion") or "").strip() for p in TRAIN1 if (p.get("emotion") or "").strip()})
        got = build_mcq(
            pool[0], pool, random.Random(0), use_short=False, target_rank=1, target_letter=2
        )
        assert got is not None
        options, gold_letter, _ = got
        assert len(options) == 4
        assert len(set(options.values())) == 4
        assert gold_letter in ("A", "B", "C", "D")
        assert options[gold_letter] == pool[0]


class TestTask2Curation:
    def test_labels_cover_every_test_item(self):
        assert set(TEST_TASK2_LABELS) == {int(i["idx"]) for i in TEST2}
        assert len(TEST_TASK2_LABELS) == 125

    def test_label_flags_valid(self):
        for idx, (flag, uncertain, reason) in TEST_TASK2_LABELS.items():
            assert flag in (0, 1)
            assert isinstance(uncertain, bool)
            assert reason.strip()

    def test_negatives_all_exist_in_corpus(self):
        from common import split_content_clauses

        corpus = set()
        for poem in TRAIN1:
            corpus.update(split_content_clauses(poem.get("content", "")))
        missing = [c for c in CURATED_NEGATIVES if c not in corpus]
        assert not missing, f"策展负样本不在 train_task1 中: {missing[:5]}"

    def test_negatives_do_not_hit_lexicon(self):
        """策展的负样本不应命中典故词表，否则标签本身就不可信。"""
        hits = [(c, lexicon_hits(c)) for c in CURATED_NEGATIVES if lexicon_hits(c)]
        assert not hits, f"负样本命中典故词表: {hits[:5]}"

    def test_lexicon_covers_test_positives(self):
        """词表是对含典故样例的召回检验。

        词表是启发式线索而非金标：人工标注不依赖它，因此召回率不可能到
        100%。这里要求它能召回八成以上的正样本，作为"用它给人工标注当
        候选"这一用途的可用性门槛。
        """
        positives = [
            TEST2[i]["que"] for i in range(len(TEST2)) if TEST_TASK2_LABELS[int(TEST2[i]["idx"])][0] == 1
        ]
        hit = sum(1 for q in positives if lexicon_hits(q))
        assert hit / len(positives) > 0.8


class TestSftData:
    def test_no_dev_leakage(self):
        path = ARTIFACTS_DIR / "sft_train.jsonl"
        if not path.exists():
            pytest.skip("SFT 产物尚未生成")
        rows = read_jsonl(path)
        split = json.loads((ARTIFACTS_DIR / "split.json").read_text(encoding="utf-8"))
        dev_titles = set(split["dev_titles"])
        titles = {r.get("title") for r in rows if r.get("title")}
        assert not (titles & dev_titles)

    def test_all_rows_have_messages(self):
        path = ARTIFACTS_DIR / "sft_train.jsonl"
        if not path.exists():
            pytest.skip("SFT 产物尚未生成")
        rows = read_jsonl(path)
        for r in rows[:50]:
            msgs = r["messages"]
            assert msgs[0]["role"] == "system"
            assert msgs[-1]["role"] == "assistant"
            assert msgs[-1]["content"].strip()


class TestLookup:
    def test_lookup_hits_about_12_percent(self):
        lookup = LookupDict.from_train(TRAIN1)
        cov = lookup.coverage(TEST1)
        assert 0.08 <= cov["coverage"] <= 0.18

    def test_lookup_returns_definition(self):
        lookup = LookupDict.from_train(TRAIN1)
        key = next(iter(lookup.word))
        assert lookup.lookup_word(key) is not None
        assert lookup.lookup_word("这个词肯定不存在在训练集里") is None
