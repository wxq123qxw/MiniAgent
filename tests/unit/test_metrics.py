"""Item 级分数的单元测试（方案 §6.1–§6.3）。

覆盖：
- item 级公式（word/sent/emo/poem）；
- L1a（P1 官方口径）vs L1b（P2 严格）的差别；
- ``pass@τ`` / ``strict_pass`` 的定义；
- **「句级 BLEU 的均值 ≠ 语料级 BLEU」** 这条必须写明的性质。

本文件**不加载 BERTScore 模型**（单测要快）：BERTScore 的逐条 F1 被 monkeypatch
成固定值；BERTScore 相关的真实数值由 ``tests/regression/test_p1_parity.py`` 覆盖。
"""

from __future__ import annotations

import pytest

from miniagent.eval import metrics, p1_adapter

GOLD_ITEM = {
    "idx": 0,
    "qa_words": ["灵犀", "送钩"],
    "qa_sents": ["身无彩凤双飞翼"],
    "ans_qa_words": {"灵犀": "旧说犀牛有神异", "送钩": "古代腊日的一种游戏"},
    "ans_qa_sents": {"身无彩凤双飞翼": "身上虽没有彩凤的双翼"},
    "choose_id": "A",
}


def _patch_bert(monkeypatch, word_f1: list[float], sent_f1: list[float]):
    """把逐条 BERTScore F1 换成固定值（词一批、句一批，与 P1 的调用顺序一致）。"""
    batches = [word_f1, sent_f1]
    state = {"n": 0}

    def fake(pairs, *, device="cpu", batch_size=64):
        index = state["n"] % len(batches)
        state["n"] += 1
        return list(batches[index])

    monkeypatch.setattr(metrics, "bertscore_f1_per_item", fake)
    return state


# ------------------------------------------------------------------ 公式


def test_word_item_is_mean_of_bleu_and_bertscore(monkeypatch):
    _patch_bert(monkeypatch, word_f1=[0.8, 0.6], sent_f1=[0.4])
    pred = {
        "idx": 0,
        "ans_qa_words": {"灵犀": "甲", "送钩": "乙"},
        "ans_qa_sents": {"身无彩凤双飞翼": "丙"},
        "choose_id": "A",
    }
    item = metrics.score_task1_items([pred], [GOLD_ITEM])[0]

    bleu_0 = metrics.sentence_bleu_zh("甲", GOLD_ITEM["ans_qa_words"]["灵犀"])
    bleu_1 = metrics.sentence_bleu_zh("乙", GOLD_ITEM["ans_qa_words"]["送钩"])
    expected_word = ((bleu_0 + 0.8) / 2.0 + (bleu_1 + 0.6) / 2.0) / 2.0
    assert item.word_item == pytest.approx(expected_word, abs=1e-9)

    bleu_s = metrics.sentence_bleu_zh("丙", GOLD_ITEM["ans_qa_sents"]["身无彩凤双飞翼"])
    assert item.sent_item == pytest.approx((bleu_s + 0.4) / 2.0, abs=1e-9)


def test_emo_item_is_zero_or_one(monkeypatch):
    _patch_bert(monkeypatch, word_f1=[0.5, 0.5], sent_f1=[0.5])
    right = {
        "idx": 0,
        "ans_qa_words": {"灵犀": "甲", "送钩": "乙"},
        "ans_qa_sents": {"身无彩凤双飞翼": "丙"},
        "choose_id": "A",
    }
    wrong = dict(right, choose_id="B")
    assert metrics.score_task1_items([right], [GOLD_ITEM])[0].emo_item == 1.0
    assert metrics.score_task1_items([wrong], [GOLD_ITEM])[0].emo_item == 0.0


def test_poem_item_is_mean_of_three(monkeypatch):
    _patch_bert(monkeypatch, word_f1=[0.5, 0.5], sent_f1=[0.5])
    pred = {
        "idx": 0,
        "ans_qa_words": {"灵犀": "甲", "送钩": "乙"},
        "ans_qa_sents": {"身无彩凤双飞翼": "丙"},
        "choose_id": "A",
    }
    item = metrics.score_task1_items([pred], [GOLD_ITEM])[0]
    assert item.poem_item == pytest.approx(
        (item.word_item + item.sent_item + item.emo_item) / 3.0, abs=1e-9
    )


def test_task2_flag_item_is_zero_or_one():
    gold = [{"idx": 0, "flag": 1}, {"idx": 1, "flag": 0}]
    preds = [{"idx": 0, "flag": 1, "answer": "典故：释义"}, {"idx": 1, "flag": 1, "answer": ""}]
    items = metrics.score_task2_items(preds, gold)
    assert [it.flag_item for it in items] == [1.0, 0.0]
    assert all(it.flag_item in (0.0, 1.0) for it in items)


# ------------------------------------------------------------------ L1a vs L1b


def test_l1a_allows_extra_keys_but_l1b_does_not():
    pred = {
        "idx": 0,
        "ans_qa_words": {"灵犀": "甲", "送钩": "乙", "多余的词": "丙"},
        "ans_qa_sents": {"身无彩凤双飞翼": "丁"},
        "choose_id": "A",
    }
    ok_a, _ = metrics.check_l1a_task1(pred, GOLD_ITEM)
    ok_b, problems = metrics.check_l1b_task1(pred, GOLD_ITEM)
    assert ok_a is True, "P1 的校验器允许额外键"
    assert ok_b is False, "L1b 要求键集合与题目完全一致"
    assert any("多余键" in p for p in problems)


def test_both_layers_reject_missing_key():
    pred = {
        "idx": 0,
        "ans_qa_words": {"灵犀": "甲"},
        "ans_qa_sents": {"身无彩凤双飞翼": "丁"},
        "choose_id": "A",
    }
    assert metrics.check_l1a_task1(pred, GOLD_ITEM)[0] is False
    assert metrics.check_l1b_task1(pred, GOLD_ITEM)[0] is False


def test_l1b_choose_id_is_case_strict():
    pred = {
        "idx": 0,
        "ans_qa_words": {"灵犀": "甲", "送钩": "乙"},
        "ans_qa_sents": {"身无彩凤双飞翼": "丁"},
        "choose_id": "a",
    }
    assert metrics.check_l1a_task1(pred, GOLD_ITEM)[0] is True, "P1 允许大小写不敏感"
    assert metrics.check_l1b_task1(pred, GOLD_ITEM)[0] is False, "L1b 要求严格 A/B/C/D"


def test_l1b_task2_flag_zero_must_clear_answer():
    pred = {"idx": 0, "flag": 0, "answer": "不该出现的释义"}
    item = {"idx": 0}
    assert metrics.check_l1a_task2(pred, item)[0] is True, "P1 允许 flag=0 带着 answer"
    assert metrics.check_l1b_task2(pred, item)[0] is False


def test_l1b_task2_flag_one_requires_allusion_colon_format():
    assert metrics.check_l1b_task2({"idx": 0, "flag": 1, "answer": "后庭花：即《玉树后庭花》"}, {})[0]
    assert not metrics.check_l1b_task2({"idx": 0, "flag": 1, "answer": "没有冒号"}, {})[0]
    assert not metrics.check_l1b_task2({"idx": 0, "flag": 1, "answer": ""}, {})[0]
    assert not metrics.check_l1b_task2({"idx": 0, "flag": 1, "answer": "名" * 21 + "：释义"}, {})[0]
    assert metrics.check_l1b_task2({"idx": 0, "flag": 1, "answer": "名：释义"}, {})[0]


def test_l1b_task2_rejects_non_int_flag():
    assert not metrics.check_l1b_task2({"idx": 0, "flag": "1", "answer": "典故：释义"}, {})[0]
    assert not metrics.check_l1b_task2({"idx": 0, "flag": 7, "answer": ""}, {})[0]


# ------------------------------------------------------------------ 成功率


def _item(idx, word, sent, emo, poem, l1a=True, l1b=True):
    return metrics.Task1ItemScore(
        idx=idx,
        word_item=word,
        sent_item=sent,
        emo_item=emo,
        poem_item=poem,
        l1a=l1a,
        l1b=l1b,
    )


def test_pass_at_tau_requires_l1_and_threshold():
    items = [
        _item(1, 0.6, 0.6, 1.0, 0.7333),
        _item(2, 0.6, 0.6, 0.0, 0.4000),
        _item(3, 0.6, 0.6, 1.0, 0.7333, l1a=False, l1b=False),
    ]
    agg = metrics.aggregate_task1_items(items)
    assert agg["n_items"] == 3
    assert agg["format_success"] == pytest.approx(2 / 3)
    assert agg["format_success_l1b"] == pytest.approx(2 / 3)
    assert agg["pass_at_0.5"] == pytest.approx(1 / 3), "主阈值 τ=0.5"
    assert agg["pass_at_0.4"] == pytest.approx(2 / 3)
    assert agg["pass_at_0.6"] == pytest.approx(1 / 3)
    assert agg["tau_primary"] == 0.5


def test_strict_pass_definition():
    items = [
        _item(1, 0.45, 0.45, 1.0, 0.6333),   # word/sent ≥ 0.4 且情感对 → strict 通过
        _item(2, 0.30, 0.60, 1.0, 0.6333),   # word < 0.4 → 不通过
        _item(3, 0.60, 0.60, 0.0, 0.4000),   # 情感错 → 不通过
    ]
    agg = metrics.aggregate_task1_items(items)
    assert agg["strict_pass"] == pytest.approx(1 / 3)


def test_pass_at_tau_l1b_variant_tracks_l1b():
    items = [
        _item(1, 0.6, 0.6, 1.0, 0.7333, l1a=True, l1b=False),
    ]
    agg = metrics.aggregate_task1_items(items)
    assert agg["pass_at_0.5"] == pytest.approx(1.0)
    assert agg["pass_at_0.5_l1b"] == pytest.approx(0.0)


# ------------------------------------------------------------------ BLEU 性质


def test_mean_sentence_bleu_is_not_corpus_bleu():
    """句级 BLEU 的均值 ≠ 语料级 BLEU（brevity penalty 的聚合口径不同）。

    这条性质必须写死：两者**不可互换**，也不能互相校验。
    item 级分数只用于阈值成功率与配对 bootstrap；语料级分数才是与 P1 可比的数字。
    """
    preds = ["春眠不觉晓", "举头望明月"]
    refs = ["春眠不觉晓", "举头望明月低头思故乡故乡何处何处"]

    corpus = p1_adapter.p1_compute_bleu(preds, refs)
    mean_sentence = sum(
        metrics.sentence_bleu_zh(p, r) for p, r in zip(preds, refs)
    ) / len(preds)

    assert corpus["score"] != pytest.approx(mean_sentence, abs=1e-6)
    assert abs(mean_sentence - corpus["score"]) > 0.1
    # 两者连签名都不同（语料级 eff:no，句级 eff:yes）
    assert "eff:no" in corpus["signature"]
    assert "eff:yes" in metrics.sentence_bleu_signature()


def test_sentence_bleu_of_identical_text_is_one():
    assert metrics.sentence_bleu_zh("春眠不觉晓", "春眠不觉晓") == pytest.approx(1.0, abs=1e-6)
    assert metrics.sentence_bleu_zh("", "春眠不觉晓") == 0.0
