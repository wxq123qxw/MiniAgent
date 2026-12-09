"""评测集构建的单元测试（方案 §5.2 / §5.5 / §14）。

覆盖：
- **泄漏**：5 个 few-shot 标题不在评测集；dev/locked 切分互斥且同题不跨侧。
- **逐字性**：每条 ``qa_sents`` 必须逐字出现在对应 ``content`` 里。
- **无长度捷径**：金标永远不是「唯一最长」的选项；选项长度均值 ≤5、上限 ≤10。
- **字母分布**：A/B/C/D 各 25%±3%。
- **idx**：唯一且连续 0..N-1。
- **分布门槛**：§5.2 step-7 的每一条门槛都是 PASS。
- **确定性**子进程里用 ``PYTHONHASHSEED`` 0/1/2 重建三次，产物哈希必须一致。
- **与 P1 等价**：本模块自写的切句 / 哈希与 P1 的 ``split_content_clauses`` /
  ``sha256_short`` 在 P1 自己的输入上逐条相等。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from miniagent.eval import build_eval_sets as B
from miniagent.eval import schema as S

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"

FEWSHOT_TITLES = [
    "九月九日忆山东兄弟",
    "芙蓉楼送辛渐",
    "减字木兰花·竞渡",
    "竹里馆",
    "登鹳雀楼",
]

EVAL_JSON_NAMES = [
    "eval_task1_testlike.json",
    "eval_task1_p1dev.json",
    "eval_task2_p1dev.json",
    "eval_task2_dev100.json",
    "task2_official_125.json",
    "distribution_report.json",
    "FROZEN_CONFIGS.schema.json",
    "MANIFEST.json",
]


# ---------------------------------------------------------------- fixtures


def _run_builder(out_dir: Path, seed: int = 20261101, hashseed: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONIOENCODING"] = "utf-8"
    if hashseed is not None:
        env["PYTHONHASHSEED"] = hashseed
    else:
        env.pop("PYTHONHASHSEED", None)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "miniagent.eval.build_eval_sets",
            "--out",
            str(out_dir),
            "--seed",
            str(seed),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


@pytest.fixture(scope="session")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """在临时目录里跑一次完整构建（相当于「全新 checkout」）。"""
    out = tmp_path_factory.mktemp("eval_build")
    proc = _run_builder(out)
    assert proc.returncode == 0, f"构建失败：\n{proc.stdout}\n{proc.stderr}"
    return out


@pytest.fixture(scope="session")
def testlike(built: Path) -> dict[str, Any]:
    return json.loads((built / "eval_task1_testlike.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def report(built: Path) -> dict[str, Any]:
    return json.loads((built / "distribution_report.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 与 P1 等价


def test_split_with_offsets_equals_p1_split_content_clauses() -> None:
    """本模块自写的带偏移切句，必须与 P1 ``split_content_clauses`` 逐条相等。"""
    common, _bds = B.load_p1()
    paths = [
        PROJECT_ROOT / "data" / "train_task1.json",
        PROJECT_ROOT / "data" / "test_task1.json",
    ]
    n_checked = 0
    for path in paths:
        for item in json.loads(path.read_text(encoding="utf-8")):
            text = item.get("content", "")
            mine = [c for c, _s, _e in B.split_with_offsets(text, common.CLAUSE_SPLIT_RE)]
            p1 = common.split_content_clauses(text)
            assert mine == p1, f"{path.name} 切句结果与 P1 不一致：{text!r}"
            # 偏移必须能把原文切片还原出来
            for clause, start, end in B.split_with_offsets(text, common.CLAUSE_SPLIT_RE):
                assert text[start:end] == clause
            n_checked += 1
    assert n_checked >= 400


def test_canonical_sha256_equals_p1_sha256_short() -> None:
    """旁车哈希口径必须与 P1 ``common.sha256_short`` 一致。"""
    common, _bds = B.load_p1()
    payload = {"b": 1, "a": "中文", "c": [1, 2, {"z": None}]}
    assert S.canonical_sha256(payload) == common.sha256_short(payload)
    assert len(S.canonical_sha256(payload)) == 8


def test_gold_short_label_and_build_mcq_reused_from_p1() -> None:
    """情感金标与选项构造必须走 P1 的实现（不是复制）。"""
    _common, bds = B.load_p1()
    pool = bds.load_short_labels()
    assert pool and len(pool) == 75
    assert bds.gold_short_label("思念，感慨", pool) == "思念"
    assert bds.gold_short_label("没有任何二元格的情感", pool) is None


# ---------------------------------------------------------------- 产物完整性


def test_all_outputs_exist_with_sidecars(built: Path) -> None:
    for name in EVAL_JSON_NAMES:
        target = built / name
        assert target.exists(), f"缺少产物 {name}"
        sidecar = target.with_suffix(target.suffix + ".sha256")
        assert sidecar.exists(), f"缺少旁车 {name}.sha256"
    assert (built / "distribution_report.md").exists()
    assert (built / "LOCKED.sha256").exists()


def test_sidecars_match_canonical_hash(built: Path) -> None:
    for name in EVAL_JSON_NAMES:
        target = built / name
        digest = target.with_suffix(target.suffix + ".sha256").read_text(encoding="utf-8").strip()
        assert digest == S.canonical_sha256(json.loads(target.read_text(encoding="utf-8")))
        assert len(digest) == 8


def test_manifest_matches_disk(built: Path) -> None:
    manifest = json.loads((built / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["builder"] == "miniagent.eval.build_eval_sets"
    assert manifest["seed"] == 20261101
    assert manifest["task2_seed"] == 20261102
    assert manifest["inputs"], "MANIFEST 必须记录输入文件哈希"
    for name, info in manifest["inputs"].items():
        path = PROJECT_ROOT / name
        assert path.exists(), f"输入文件不存在：{name}"
        assert path.stat().st_size == info["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
    for name, info in manifest["outputs"].items():
        path = built / name
        assert path.exists(), f"MANIFEST 列了不存在的文件：{name}"
        assert path.stat().st_size == info["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]


def test_locked_sha256_matches_locked_records(testlike: dict[str, Any], built: Path) -> None:
    locked_idx = testlike["splits"]["locked"]
    payload = {
        "eval_set": "eval_task1_testlike",
        "split": "locked",
        "seed": testlike["seed"],
        "idx": locked_idx,
        "records": [testlike["records"][i] for i in locked_idx],
    }
    expect = hashlib.sha256(S.canonical_json(payload).encode("utf-8")).hexdigest()
    assert (built / "LOCKED.sha256").read_text(encoding="utf-8").strip() == expect


def test_frozen_configs_allowlist_absent_but_schema_present(built: Path) -> None:
    """白名单本体**不得**由构建器生成（冻结时点才写）；schema 必须存在。"""
    assert not (built / "FROZEN_CONFIGS.json").exists()
    schema = json.loads((built / "FROZEN_CONFIGS.schema.json").read_text(encoding="utf-8"))
    required = {
        "frozen_configs_version",
        "created_at",
        "hash_algorithm",
        "canonical_json",
        "config_hash_definition",
        "allowed",
    }
    assert required <= set(schema["required"])
    assert schema["properties"]["hash_algorithm"]["const"] == "sha256"
    item = schema["properties"]["allowed"]["items"]
    for field in (
        "config_id",
        "track",
        "framework",
        "task",
        "eval_set",
        "split",
        "config_sha256",
        "harness_contract_sha256",
        "toolset_sha256",
        "tools_sha256_by_role",
        "system_prompt_sha256",
        "seeds",
        "frozen_at",
    ):
        assert field in item["required"]
    assert item["properties"]["config_sha256"]["pattern"] == "^[0-9a-f]{64}$"


# ---------------------------------------------------------------- 泄漏


def test_fewshot_titles_not_in_eval_set(testlike: dict[str, Any]) -> None:
    titles = {r["title"] for r in testlike["records"]}
    assert titles & set(FEWSHOT_TITLES) == set()


def test_eval_titles_come_from_train_only(testlike: dict[str, Any]) -> None:
    train = json.loads((PROJECT_ROOT / "data" / "train_task1.json").read_text(encoding="utf-8"))
    train_titles = {p["title"] for p in train}
    for rec in testlike["records"]:
        assert rec["title"] in train_titles
        assert rec["content"] in {p["content"] for p in train}


def test_split_disjoint_complete_and_no_title_crossing(testlike: dict[str, Any]) -> None:
    dev = testlike["splits"]["dev"]
    locked = testlike["splits"]["locked"]
    n = len(testlike["records"])
    assert set(dev) & set(locked) == set()
    assert set(dev) | set(locked) == set(range(n))
    assert len(dev) + len(locked) == n
    # dev ≈ 30%
    assert 0.25 <= len(dev) / n <= 0.35
    # 同题不跨侧（防同题泄漏）
    title_of = {r["idx"]: r["title"] for r in testlike["records"]}
    assert {title_of[i] for i in dev} & {title_of[i] for i in locked} == set()


def test_task2_official_125_gold_not_inlined(built: Path) -> None:
    payload = json.loads((built / "task2_official_125.json").read_text(encoding="utf-8"))
    assert payload["records"] and len(payload["records"]) == 125
    for rec in payload["records"]:
        assert set(rec.keys()) == {"idx", "que"}
    ref = payload["gold_ref"]
    # 金标路径必须指向真实存在的文件
    from miniagent.eval import gold

    assert ref["labels_file"] == gold.VENDOR_TASK2_LABELS.resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()
    assert ref["answer_refs_file"] == gold.VENDOR_TASK2_ANSWER_REFS.resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()
    for key in ("labels_file", "answer_refs_file"):
        assert (PROJECT_ROOT / ref[key]).exists(), f"gold_ref 指向的文件不存在：{ref[key]}"
    assert ref["idx_key"] == "idx" and ref["que_key"] == "que"
    assert ref["flag_key"] == "flag" and ref["answer_key"] == "answer"
    # 金标**内容**不得出现在本文件里（只允许 ``que`` 这类输入）
    labels = json.loads(
        (PROJECT_ROOT / "vendor/p1/artifacts/task2_labels.json").read_text(encoding="utf-8")
    )
    blob = json.dumps(payload["records"], ensure_ascii=False)
    for rec in labels["records"]:
        if rec.get("reason"):
            assert rec["reason"] not in blob, "金标 reason 泄漏进了官方 125 输入文件"
    # 也不得出现 flag / answer 这两个金标字段
    assert '"flag"' not in blob
    assert '"answer"' not in blob


def test_builder_does_not_read_gold_files() -> None:
    """构建器**不读**官方 task2 的金标文件（只给路径引用）。

    金标文件名只允许出现在 ``miniagent.eval.gold`` 里（方案 §5.5）；
    构建器只产出「指向它们的路径」。
    """
    from miniagent.eval import gold

    builder = Path(B.__file__)
    text = builder.read_text(encoding="utf-8")
    for name in ("task2_labels.json", "task2_answer_refs.json"):
        assert name not in text, f"构建器源码里出现了金标文件名：{name}"
    # 引用路径由 gold.py 提供
    ref = B.gold_ref_block()
    assert ref["labels_file"].endswith(gold.VENDOR_TASK2_LABELS.name)


# ---------------------------------------------------------------- 记录级


def test_idx_unique_and_contiguous(testlike: dict[str, Any]) -> None:
    idxs = [r["idx"] for r in testlike["records"]]
    assert len(set(idxs)) == len(idxs)
    assert idxs == list(range(len(idxs)))


def test_qa_sents_are_verbatim_slices(testlike: dict[str, Any]) -> None:
    for rec in testlike["records"]:
        assert rec["qa_sents"], "每条记录至少一个 qa_sent"
        for sent in rec["qa_sents"]:
            assert sent in rec["content"], f"qa_sents 不是 content 的逐字切片：{sent!r}"


def test_answers_cover_questions(testlike: dict[str, Any]) -> None:
    for rec in testlike["records"]:
        assert set(rec["ans_qa_words"]) == set(rec["qa_words"])
        assert set(rec["ans_qa_sents"]) == set(rec["qa_sents"])
        for value in rec["ans_qa_words"].values():
            assert str(value).strip()
        for value in rec["ans_qa_sents"].values():
            assert str(value).strip()


def test_gold_is_never_uniquely_longest(testlike: dict[str, Any]) -> None:
    for rec in testlike["records"]:
        lengths = [len(v) for v in rec["choose"].values()]
        gold_len = len(rec["choose"][rec["choose_id"]])
        assert not (gold_len == max(lengths) and lengths.count(gold_len) == 1), (
            f"金标是唯一最长选项：{rec['title']} {rec['choose']}"
        )
        assert rec["gold_len"] == gold_len


def test_option_lengths_within_gate(testlike: dict[str, Any]) -> None:
    lengths = [len(v) for rec in testlike["records"] for v in rec["choose"].values()]
    assert sum(lengths) / len(lengths) <= 5.0
    assert max(lengths) <= 10
    for rec in testlike["records"]:
        assert set(rec["choose"].keys()) == {"A", "B", "C", "D"}
        assert len(set(rec["choose"].values())) == 4
        assert rec["choose_id"] in ("A", "B", "C", "D")
        assert rec["option_style"] == "short"
        assert rec["distractor_source"] == "p1_short_pool"


def test_letter_distribution_uniform(testlike: dict[str, Any]) -> None:
    n = len(testlike["records"])
    for letter in ("A", "B", "C", "D"):
        count = sum(1 for r in testlike["records"] if r["choose_id"] == letter)
        assert abs(count / n - 0.25) <= 0.03, f"{letter} 占比 {count / n}"


def test_no_ambiguous_distractor(testlike: dict[str, Any]) -> None:
    """干扰项不得是该诗 emotion 串的子串（同一 emotion 的其它二元组也算）。"""
    train = {
        p["title"]: p
        for p in json.loads((PROJECT_ROOT / "data" / "train_task1.json").read_text(encoding="utf-8"))
    }
    for rec in testlike["records"]:
        emotion = train[rec["title"]]["emotion"]
        for letter, value in rec["choose"].items():
            if letter == rec["choose_id"]:
                continue
            assert value not in emotion, f"干扰项 {value!r} 也是 emotion 串的子串：{rec['title']}"


def test_align_fallback_rate_below_ten_percent(testlike: dict[str, Any]) -> None:
    n = len(testlike["records"])
    rate = sum(1 for r in testlike["records"] if r["align_fallback"]) / n
    assert rate < 0.10
    for rec in testlike["records"]:
        assert len(rec["align_confidence"]) == rec["clause_count"]


# ---------------------------------------------------------------- 分布门槛


def test_distribution_report_gates_all_pass(report: dict[str, Any]) -> None:
    failures = [g["gate"] for g in report["gates"] if not g["pass"]]
    assert not failures, f"未通过的门槛：{failures}"
    assert report["all_gates_pass"] is True


def test_distribution_report_matches_test_reference(report: dict[str, Any]) -> None:
    built_ = report["built"]
    test = report["test"]
    assert abs(built_["words_per_poem"] - test["words_per_poem"]) <= 0.3
    assert abs(built_["sents_per_poem"] - test["sents_per_poem"]) <= 0.3
    assert abs(built_["mean_sent_len"] - test["mean_sent_len"]) <= 2.0
    assert built_["verbatim_rate"] >= 0.95
    assert abs(built_["punct_rate"] - test["punct_rate"]) <= 0.10
    assert report["clause_chi2"] <= report["clause_chi2_crit"] or report["clause_max_dev_pp"] < 8.0
    assert built_["gold_uniquely_longest"] == 0


def test_clause_count_distribution_within_8pp(report: dict[str, Any]) -> None:
    for row in report["clause_rows"]:
        assert abs(row["built_pct"] - row["test_pct"]) * 100 < 8.0


# ---------------------------------------------------------------- task2 集合


def test_task2_dev100_structure(built: Path) -> None:
    payload = json.loads((built / "eval_task2_dev100.json").read_text(encoding="utf-8"))
    records = payload["records"]
    assert len(records) == 100
    assert [r["idx"] for r in records] == list(range(100))
    pos = [r for r in records if r["flag"] == 1]
    neg = [r for r in records if r["flag"] == 0]
    assert len(pos) == 20 and len(neg) == 80
    train_task2 = json.loads((PROJECT_ROOT / "data" / "train_task2.json").read_text(encoding="utf-8"))
    train_ques = {item["que"] for item in train_task2}
    assert all(r["que"] in train_ques for r in pos)
    assert all(r["answer"].strip() for r in pos)
    assert all(r["answer"] == "" for r in neg)
    assert all(r["source"] == "train_task2" for r in pos)
    assert all(r["source"] == "curated_negative" for r in neg)


def test_p1_parity_subsets_are_verbatim(built: Path) -> None:
    p1_dev1 = json.loads(
        (PROJECT_ROOT / "vendor/p1/artifacts/dev_task1.json").read_text(encoding="utf-8")
    )
    p1_dev2 = json.loads(
        (PROJECT_ROOT / "vendor/p1/artifacts/dev_task2.json").read_text(encoding="utf-8")
    )
    mine1 = json.loads((built / "eval_task1_p1dev.json").read_text(encoding="utf-8"))
    mine2 = json.loads((built / "eval_task2_p1dev.json").read_text(encoding="utf-8"))
    assert mine1["records"] == p1_dev1["records"]
    assert len(mine1["records"]) == 31
    assert mine2["records"] == p1_dev2["dev"]
    assert len(mine2["records"]) == 20


# ---------------------------------------------------------------- 确定性


def test_determinism_across_pyhashseed(tmp_path: Path) -> None:
    """PYTHONHASHSEED 0/1/2 三次重建，产物哈希必须完全一致。"""
    digests: list[dict[str, str]] = []
    for hashseed in ("0", "1", "2"):
        out = tmp_path / f"hs{hashseed}"
        proc = _run_builder(out, hashseed=hashseed)
        assert proc.returncode == 0, f"PYTHONHASHSEED={hashseed} 构建失败：\n{proc.stderr}"
        digests.append(
            {
                name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                for name in EVAL_JSON_NAMES + ["distribution_report.md", "LOCKED.sha256"]
            }
        )
    assert digests[0] == digests[1] == digests[2], "不同 PYTHONHASHSEED 下产物哈希不一致"


def test_rebuild_is_byte_identical_to_committed_artifacts(built: Path) -> None:
    """重建结果必须与仓库里已落盘的 artifacts/eval 逐字节一致。"""
    if not EVAL_DIR.exists():
        pytest.skip("artifacts/eval 尚未生成")
    for name in EVAL_JSON_NAMES:
        committed = EVAL_DIR / name
        if not committed.exists():
            continue
        assert committed.read_bytes() == (built / name).read_bytes(), f"{name} 与已落盘产物不一致"


# ---------------------------------------------------------------- split 与记录的一致性


def test_splits_only_reference_existing_record_idx() -> None:
    """每个 split 里的 idx 必须在 records 里存在；``all`` 类 split 必须恰好覆盖全部记录。

    回归用例：P1 的 ``dev_task1`` 记录 idx **不连续**（缺 9 与 11），
    早期实现用 ``range(len(records))`` 生成 split，导致评测器只评到 29/31 条、
    与 P1 的 31 条基线不可比。
    """
    for name in EVAL_JSON_NAMES:
        path = EVAL_DIR / name
        if not path.exists():
            pytest.skip("artifacts/eval 尚未生成")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "records" not in raw:  # distribution_report / schema / MANIFEST 不是评测集
            continue
        record_idx = {r["idx"] for r in raw["records"]}
        for split, ids in (raw.get("splits") or {}).items():
            dangling = [i for i in ids if i not in record_idx]
            assert not dangling, f"{name} 的 split={split} 引用了不存在的 idx：{dangling}"
            assert len(ids) == len(set(ids)), f"{name} 的 split={split} 存在重复 idx"
            if split == "all":
                missing = sorted(record_idx - set(ids))
                assert not missing, f"{name} 的 all split 未覆盖全部记录，缺：{missing}"
