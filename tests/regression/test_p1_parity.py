"""回归测试：P1 的官方口径**没被 P2 改坏**（方案 §14 回归层）。

三件事：
1. 用 ``vendor/p1/preds/submit.json`` 复现 P1 报告的 test-125 数字
   （``vendor/p1/expected_metrics/test_主交付_关查表.json``：
   ``flag_acc 0.7600``、``answer_bertscore 0.6025``、``answers_compared 81``）。
2. P2 包装器算出的语料级指标与 **P1 自己的 scorer** 逐字段相等（容差 1e-9）。
3. 完美控制组（dev 金标当预测）每项指标都是 1.0。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from miniagent.eval import gold, metrics, p1_adapter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR = PROJECT_ROOT / "vendor" / "p1"

TOLERANCE = 1e-9

#: §20.5 要求的哈希格式。
SHA = "a" * 64


# ------------------------------------------------------------------ 夹具


@pytest.fixture()
def frozen_allowlist(tmp_path, monkeypatch):
    """临时白名单：只放行测试自己的 ``config_sha256``。

    官方 125 条金标属于 locked 来源，读它必须有白名单；测试用临时白名单，
    既能验证 allow 路径，又不会污染项目的 ``artifacts/eval/FROZEN_CONFIGS.json``。
    """
    gold_log = tmp_path / "gold_access.log"
    locked_log = tmp_path / "locked_access.log"
    monkeypatch.setattr(gold, "GOLD_ACCESS_LOG", gold_log)
    monkeypatch.setattr(gold, "LOCKED_ACCESS_LOG", locked_log)

    allowlist = tmp_path / "FROZEN_CONFIGS.json"
    allowlist.write_text(
        json.dumps(
            {
                "frozen_configs_version": 1,
                "created_at": "2026-12-09T00:00:00Z",
                "hash_algorithm": "sha256",
                "canonical_json": "sort_keys=True,ensure_ascii=False",
                "config_hash_definition": "sha256(canonical_json(resolved_run_config))",
                "preregistration_ref": "b" * 64,
                "allowed": [
                    {
                        "config_id": "TEST",
                        "track": "A",
                        "framework": "miniagent",
                        "task": "task2",
                        "eval_set": gold.OFFICIAL_125,
                        "split": "all",
                        "config_sha256": SHA,
                        "harness_contract_sha256": "c" * 64,
                        "toolset_sha256": "d" * 64,
                        "tools_sha256_by_role": {},
                        "system_prompt_sha256": "e" * 64,
                        "seeds": [20261102],
                        "frozen_at": "2026-12-09T00:00:00Z",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(allowlist))
    return SHA


@pytest.fixture()
def official_guard(frozen_allowlist):
    return gold.AccessGuard(
        actor="tests.regression.test_p1_parity",
        eval_set=gold.OFFICIAL_125,
        split="all",
        config_sha256=frozen_allowlist,
        config_id="TEST",
        track="A",
        framework="miniagent",
        run_id="r_test_p1_parity",
    )


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 1. 复现 P1 的数字


def test_p1_reported_task2_numbers_are_reproduced(official_guard):
    """P1 交付的 test-125 数字必须能被 P2 的包装器原样复现。"""
    submit = _load_json(VENDOR / "preds" / "submit.json")
    expected = _load_json(VENDOR / "expected_metrics" / "test_主交付_关查表.json")

    labels = gold.load_task2_labels(actor="test", guard=official_guard)
    refs = gold.load_task2_answer_refs(actor="test", guard=official_guard)

    got = p1_adapter.p1_score_task2(submit["task2"], labels, answer_refs=refs)
    exp = expected["task2"]

    # 方案 §2.1 / §6.3 点名的三个数字
    assert got["flag_acc"] == 0.7600
    assert got["answer_bertscore"] == 0.6025
    assert got["counts"]["answers_compared"] == 81

    # 与 P1 交付的指标文件逐字段一致
    assert got["flag_acc"] == exp["flag_acc"]
    assert got["flag_precision"] == exp["flag_precision"] == 0.9529
    assert got["flag_recall"] == exp["flag_recall"] == 0.7570
    assert got["flag_f1"] == exp["flag_f1"] == 0.8438
    assert got["counts"] == exp["counts"]
    assert got["coverage"] == exp["coverage"]
    assert got["Task2_score"] == exp["Task2_score"] == 0.6813
    assert got["answer_bertscore_detail"]["precision"] == exp["answer_bertscore_detail"]["precision"]
    assert got["answer_bertscore_detail"]["recall"] == exp["answer_bertscore_detail"]["recall"]
    assert got["flag_detail"] == exp["flag_detail"]


def test_p1_reported_uncertain_variant_and_trivial_baselines(official_guard):
    """剔除 7 条 uncertain 的变体 + 平凡基线（方案 §6.3 必须列出）。"""
    submit = _load_json(VENDOR / "preds" / "submit.json")
    expected = _load_json(VENDOR / "expected_metrics" / "test_主交付_关查表.json")

    labels = gold.load_task2_labels(actor="test", guard=official_guard)
    refs = gold.load_task2_answer_refs(actor="test", guard=official_guard)
    got = p1_adapter.p1_score_task2(submit["task2"], labels, answer_refs=refs)
    track = p1_adapter.p1_score_task2_uncertain(submit["task2"], labels)

    assert track == expected["task2"]["trackB_flag_on_125"]
    assert track["n_all"] == 125
    assert track["n_without_uncertain"] == 118
    assert track["flag_acc_all"] == 0.7600
    assert track["flag_acc_without_uncertain"] == 0.8051

    # 平凡基线：全 1 / 全 0
    n_flag1 = sum(1 for r in labels if int(r.get("flag", 0)) == 1)
    assert n_flag1 == 107
    assert round(n_flag1 / 125, 4) == 0.856
    assert round((125 - n_flag1) / 125, 4) == 0.144
    # P1 交付的 0.76 **低于**全 1 基线
    assert got["flag_acc"] < 0.856


# ------------------------------------------------------------------ 2. 逐字段相等


def _assert_same(actual, expected, path: str = "", ignore: tuple[str, ...] = ()) -> None:
    """递归比较两个 JSON 结构（浮点按容差）。"""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: 类型不同"
        assert set(actual) == set(expected), f"{path}: 键集合不同"
        for key in expected:
            if key in ignore:
                continue
            _assert_same(actual[key], expected[key], f"{path}.{key}", ignore)
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: 类型不同"
        assert len(actual) == len(expected), f"{path}: 长度不同"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_same(a, e, f"{path}[{i}]", ignore)
    elif isinstance(expected, float) or isinstance(actual, float):
        assert abs(float(actual) - float(expected)) <= TOLERANCE, f"{path}: {actual} != {expected}"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def test_wrapper_is_field_by_field_identical_to_p1_scorer(official_guard):
    """P2 包装器 vs P1 自己的 scorer：逐字段相等（容差 1e-9）。

    这条回归就是「没有 fork 掉度量代码」的证明。
    """
    submit = _load_json(VENDOR / "preds" / "submit.json")
    labels = gold.load_task2_labels(actor="test", guard=official_guard)
    refs = gold.load_task2_answer_refs(actor="test", guard=official_guard)

    mine = p1_adapter.p1_score_task2(submit["task2"], labels, answer_refs=refs)
    theirs = p1_adapter.p1_score().score_task2(submit["task2"], labels, answer_refs=refs)

    # BERTScore 指纹里的 transformers 版本随本机环境变化，不参与逐字段比较
    _assert_same(mine, theirs, "task2", ignore=("hash",))
    assert mine == theirs, "包装器与 P1 原函数应完全一致（本机同环境）"


def test_task1_wrapper_is_field_by_field_identical_to_p1_scorer():
    """task1 语料级：包装器 vs P1 原函数，逐字段相等。"""
    perfect = _load_json(VENDOR / "artifacts" / "tests" / "perfect_predictions.json")
    dev1 = _load_json(VENDOR / "artifacts" / "dev_task1.json")["records"]

    mine = p1_adapter.p1_score_task1(perfect["task1"], dev1)
    theirs = p1_adapter.p1_score().score_task1(perfect["task1"], dev1)
    _assert_same(mine, theirs, "task1", ignore=("hash",))
    assert mine == theirs


# ------------------------------------------------------------------ 3. 完美控制组


def test_perfect_control_group_scores_one_on_every_metric():
    """完美控制组（dev 金标当预测）每项指标都必须是 1.0。"""
    perfect = _load_json(VENDOR / "artifacts" / "tests" / "perfect_predictions.json")
    dev1 = _load_json(VENDOR / "artifacts" / "dev_task1.json")["records"]
    dev2 = _load_json(VENDOR / "artifacts" / "dev_task2.json")["dev"]

    t1 = p1_adapter.p1_score_task1(perfect["task1"], dev1)
    for key in ("bleu_words", "bleu_sents", "sim_words", "sim_sents", "emo_acc"):
        assert t1[key] == 1.0, f"task1.{key} != 1.0"
    assert t1["word_score"] == 1.0
    assert t1["sent_score"] == 1.0
    assert t1["Task1_score"] == 1.0
    assert t1["detail"]["bertscore_words"]["f1"] == 1.0
    assert t1["detail"]["bertscore_sents"]["f1"] == 1.0
    assert t1["coverage"]["n_matched_records"] == 31

    t2 = p1_adapter.p1_score_task2(perfect["task2"], dev2)
    for key in ("flag_acc", "flag_precision", "flag_recall", "flag_f1", "answer_bertscore"):
        assert t2[key] == 1.0, f"task2.{key} != 1.0"
    assert t2["Task2_score"] == 1.0
    assert t2["counts"]["answers_compared"] == 4
    assert t2["coverage"]["n_matched_records"] == 20


def test_perfect_control_group_item_level_scores_are_one():
    """完美控制组的 **item 级**分数也必须全是 1.0。"""
    perfect = _load_json(VENDOR / "artifacts" / "tests" / "perfect_predictions.json")
    dev1 = _load_json(VENDOR / "artifacts" / "dev_task1.json")["records"]

    items = metrics.score_task1_items(perfect["task1"], dev1)
    assert len(items) == 31
    for item in items:
        assert item.word_item == pytest.approx(1.0, abs=1e-6)
        assert item.sent_item == pytest.approx(1.0, abs=1e-6)
        assert item.emo_item == 1.0
        assert item.poem_item == pytest.approx(1.0, abs=1e-6)
        assert item.l1a is True
        assert item.l1b is True

    agg = metrics.aggregate_task1_items(items)
    assert agg["format_success"] == 1.0
    assert agg["pass_at_0.5"] == 1.0
    assert agg["strict_pass"] == 1.0


def test_published_aggregation_regression_passes():
    """P1 的公开行聚合公式断言在 P2 里也必须过。"""
    rows = p1_adapter.p1_assert_published_aggregation()
    assert len(rows) == 2
    assert rows[0]["taskB_recomputed"] == 0.5637
    assert rows[1]["taskB_recomputed"] == 0.582
