"""公共能力单元测试：分句、JSON 修复链、提交校验、文本指标。"""
import json

from common import (
    audit_predictions,
    confusion_metrics,
    extract_json_object,
    normalize_punct,
    rouge_l_builtin,
    rouge_n,
    semantic_coverage,
    split_clauses,
    split_content_clauses,
    split_trans_clauses,
    token_f1,
    validate_task1_record,
    validate_task2_record,
)


class TestSplit:
    def test_content_clauses(self):
        assert split_content_clauses("烟笼寒水月笼沙，夜泊秦淮近酒家。") == [
            "烟笼寒水月笼沙",
            "夜泊秦淮近酒家",
        ]

    def test_trans_keeps_dun_hao(self):
        # 顿号连接的是同一句内的并列成分，不能切开
        out = split_trans_clauses("轻烟笼罩寒水、白沙，夜晚船只停泊。")
        assert out == ["轻烟笼罩寒水、白沙", "夜晚船只停泊"]

    def test_empty(self):
        assert split_clauses("") == []
        assert split_clauses("   \n  ") == []

    def test_normalize_punct(self):
        assert normalize_punct("甲，乙。丙") == "甲,乙.丙"


class TestJsonRepair:
    def test_plain(self):
        assert extract_json_object('{"a": 1}') == {"a": 1}

    def test_code_fence(self):
        raw = '```json\n{"a": 1}\n```'
        assert extract_json_object(raw) == {"a": 1}

    def test_trailing_comma(self):
        assert extract_json_object('{"a": 1,}') == {"a": 1}

    def test_chinese_quotes(self):
        raw = '{"choose_id": "A", "ans_qa_words": {"泊": "停泊"}}'
        got = extract_json_object(raw.replace('"', "“").replace("泊”", "泊”"))
        assert got is not None
        assert got.get("choose_id") == "A"

    def test_prose_prefix(self):
        raw = '好的，这是结果：{"idx": 0, "choose_id": "B"} 希望有帮助。'
        got = extract_json_object(raw)
        assert got is not None and got["choose_id"] == "B"

    def test_regex_fallback(self):
        raw = '结果如下：{"ans_qa_words": {"泊": "停泊"}, "choose_id": "C"}'
        got = extract_json_object(raw)
        assert got is not None
        assert got["ans_qa_words"]["泊"] == "停泊"
        assert got["choose_id"] == "C"

    def test_garbage_returns_none(self):
        assert extract_json_object("完全不是 JSON 的内容") is None
        assert extract_json_object("") is None


class TestValidation:
    item = {
        "idx": 0,
        "qa_words": ["泊", "商女"],
        "qa_sents": ["烟笼寒水月笼沙"],
    }
    good = {
        "idx": 0,
        "ans_qa_words": {"泊": "停泊", "商女": "歌女"},
        "ans_qa_sents": {"烟笼寒水月笼沙": "雾中的月光"},
        "choose_id": "A",
    }

    def test_good_record(self):
        ok, problems = validate_task1_record(self.good, self.item)
        assert ok, problems

    def test_missing_word(self):
        bad = dict(self.good, ans_qa_words={"泊": "停泊"})
        ok, problems = validate_task1_record(bad, self.item)
        assert not ok
        assert any("商女" in p for p in problems)

    def test_bad_choose(self):
        bad = dict(self.good, choose_id="X")
        ok, problems = validate_task1_record(bad, self.item)
        assert not ok

    def test_task2_flag(self):
        ok, _ = validate_task2_record({"idx": 1, "flag": 1, "answer": "x"}, {"idx": 1})
        assert ok
        ok, problems = validate_task2_record({"idx": 1, "flag": 2, "answer": "x"}, {"idx": 1})
        assert not ok
        ok, problems = validate_task2_record({"idx": 1, "flag": 1, "answer": ""}, {"idx": 1})
        assert not ok

    def test_audit(self):
        items = [self.item]
        rep = audit_predictions([self.good], items, "task1")
        assert rep["compliance_rate"] == 1.0
        assert rep["empty_rate"] == 0.0

    def test_audit_detects_missing(self):
        rep = audit_predictions([], [self.item], "task1")
        assert rep["compliance_rate"] == 0.0


class TestTextMetrics:
    def test_token_f1_identical(self):
        assert token_f1("停泊", "停泊") == 1.0

    def test_token_f1_disjoint(self):
        assert token_f1("甲乙丙", "丁戊己") == 0.0

    def test_coverage(self):
        assert semantic_coverage("停泊在岸边", "停泊") == 1.0
        assert 0.0 <= semantic_coverage("", "停泊") <= 1.0

    def test_rouge_identical(self):
        assert rouge_n("烟笼寒水月笼沙", "烟笼寒水月笼沙", 1) == 1.0
        assert rouge_l_builtin("烟笼寒水月笼沙", "烟笼寒水月笼沙") == 1.0

    def test_confusion_metrics(self):
        m = confusion_metrics([("A", "A"), ("A", "B"), ("B", "B")])
        assert m["accuracy"] == round(2 / 3, 4)
        assert m["labels"] == ["A", "B"]
        assert "A" in m["confusion_matrix"]
