"""locked 守卫管线测试（方案 §5.5 / §20.5）。

覆盖三件事：

1. **meta accessor 不泄漏金标**——``gold.load_eval_set_meta`` 只返回
   ``eval_set`` / ``task`` / ``version`` / ``seed`` / 各分片**条数**，
   绝不返回记录或任何金标字段（实测 ``artifacts/eval/eval_task1_p1dev.json``）。
2. **守卫按 config_sha256 放行**——临时白名单（``P2_FROZEN_CONFIGS``）里
   有该 sha → 放行；sha 不在白名单 → 抛 :class:`gold.LockedAccessDenied`。
3. **哈希 parity 护栏**——已完成的 dev run 的 ``config_sha256`` 必须与
   **用新代码路径重算**的结果逐个相等（防止改动哈希载荷）。

外加：``scripts/freeze_configs.py --check`` 自身能跑通。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from miniagent.eval import gold
from miniagent.runners._evalset import load_eval_set_meta
from miniagent.runners.resolved_config import build_resolved_config, canonical_json, sha256_text
from miniagent.runners.run_agent import (
    agent_long_term,
    agent_resolved_config,
    build_backend,
    build_registry,
    load_contract,
    matrix_framework,
)
from miniagent.runners.run_b0n import b0n_resolved_config
from miniagent.runners.run_baseline import baseline_resolved_config, sampling_for_track
from miniagent.runners.run_trivial import trivial_resolved_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"
GOLD_KEYS = (
    "ans_qa_words",
    "ans_qa_sents",
    "choose_id",
    "flag",
    "answer",
    "gold_emotion",
    "align_confidence",
    "que",
    "content",
    "title",
)


# ------------------------------------------------------------------ ① meta accessor
def test_meta_accessor_returns_no_gold_or_records() -> None:
    """meta accessor 只给元信息：一个记录 / 金标键都不许出现。"""
    meta = load_eval_set_meta("eval_task1_p1dev")
    assert meta["eval_set"] == "eval_task1_p1dev"
    assert meta["task"] == "task1"
    assert meta["version"]
    assert meta["seed"] == 20261101
    # splits 是「键 → 条数」，不是 idx 列表
    assert meta["splits"] == {"all": 31}

    for key in GOLD_KEYS:
        assert key not in meta, f"meta 不该含 {key}"
    assert "records" not in meta
    # 递归检查：任何嵌套结构里都不许出现金标键
    def _walk(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                assert k not in GOLD_KEYS, f"meta 嵌套里出现金标键 {k}"
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(meta)


def test_meta_accessor_on_locked_eval_set_returns_only_sizes() -> None:
    """受保护集合的 meta 也只给条数（不给 idx / 不给金标）。"""
    meta = gold.load_eval_set_meta(EVAL_DIR / "eval_task1_testlike.json")
    assert meta["task"] == "task1"
    assert meta["splits"] == {"dev": 45, "locked": 104}
    for key in GOLD_KEYS:
        assert key not in meta


# ------------------------------------------------------------------ ② 守卫放行 / 拒绝
def _write_allowlist(path: Path, sha: str) -> None:
    path.write_text(
        json.dumps(
            {
                "frozen_configs_version": "1.0",
                "created_at": "2026-12-09T00:00:00Z",
                "hash_algorithm": "sha256",
                "canonical_json": "sort_keys=True,ensure_ascii=False",
                "config_hash_definition": "sha256(canonical_json(resolved_run_config))",
                "preregistration_ref": "b" * 64,
                "locked_set_sha256": "c" * 64,
                "allowed": [
                    {
                        "config_id": "A2",
                        "track": "A",
                        "framework": "miniagent",
                        "task": "task1",
                        "eval_set": gold.TESTLIKE,
                        "split": "locked",
                        "config_sha256": sha,
                        "harness_contract_sha256": "d" * 64,
                        "toolset_sha256": "e" * 64,
                        "tools_sha256_by_role": {},
                        "system_prompt_sha256": "f" * 64,
                        "seeds": [20261101],
                        "frozen_at": "2026-12-09T00:00:00Z",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_guard_allows_when_sha_in_allowlist(tmp_path, monkeypatch) -> None:
    allowlist = tmp_path / "FROZEN_CONFIGS.json"
    sha = "a" * 64
    _write_allowlist(allowlist, sha)
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(allowlist))

    guard = gold.AccessGuard(
        actor="test",
        eval_set=gold.TESTLIKE,
        split="locked",
        config_sha256=sha,
        config_id="A2",
        track="A",
        framework="miniagent",
        run_id="r_test",
    )
    blob = gold.load_eval_set(
        EVAL_DIR / "eval_task1_testlike.json", actor="test", guard=guard, split="locked"
    )
    assert blob["materialized_split"] == "locked"
    assert len(blob["records"]) == 104


def test_guard_denies_when_sha_not_in_allowlist(tmp_path, monkeypatch) -> None:
    allowlist = tmp_path / "FROZEN_CONFIGS.json"
    _write_allowlist(allowlist, "f" * 64)
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(allowlist))

    guard = gold.AccessGuard(
        actor="test",
        eval_set=gold.TESTLIKE,
        split="locked",
        config_sha256="a" * 64,
        config_id="A2",
        track="A",
        framework="miniagent",
        run_id="r_test",
    )
    with pytest.raises(gold.LockedAccessDenied):
        gold.load_eval_set(
            EVAL_DIR / "eval_task1_testlike.json", actor="test", guard=guard, split="locked"
        )


def test_runner_load_eval_set_forwards_guard(tmp_path, monkeypatch) -> None:
    """``_evalset.load_eval_set`` 必须把 guard 转发给 gold accessor。"""
    from miniagent.runners import _evalset

    allowlist = tmp_path / "FROZEN_CONFIGS.json"
    _write_allowlist(allowlist, "a" * 64)
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(allowlist))

    guard = gold.AccessGuard(
        actor="test",
        eval_set=gold.TESTLIKE,
        split="locked",
        config_sha256="a" * 64,
        config_id="A2",
        track="A",
        framework="miniagent",
        run_id="r_test",
    )
    blob = _evalset.load_eval_set("eval_task1_testlike", split="locked", guard=guard)
    assert len(blob["records"]) == 104

    bad = gold.AccessGuard(
        actor="test",
        eval_set=gold.TESTLIKE,
        split="locked",
        config_sha256="b" * 64,
        run_id="r_test",
    )
    with pytest.raises(gold.LockedAccessDenied):
        _evalset.load_eval_set("eval_task1_testlike", split="locked", guard=bad)


# ------------------------------------------------------------------ ③ 哈希 parity
def _recompute_agent(config_id: str, track: str, task: str, eval_set: str, split: str | None, seed: int):
    framework = matrix_framework(config_id)
    contract = load_contract()
    registry = build_registry(task, track)
    long_term = agent_long_term(config_id)
    backend = build_backend(
        config_id=config_id,
        framework=framework,
        task=task,
        track=track,
        registry=registry,
        contract=contract,
        long_term=long_term,
    )
    return agent_resolved_config(
        config_id=config_id,
        framework=framework,
        track=track,
        task=task,
        eval_set=eval_set,
        split=split,
        seed=seed,
        contract=contract,
        registry=registry,
        backend=backend,
        long_term=long_term,
    )


#: (run 目录, 期望 config_sha256)——**已完成的 dev run**（不得因改造而变）。
PARITY_CASES: tuple[tuple[str, str], ...] = (
    ("runs/s4/B1_A_eval_task1_p1dev_all_s20261101", "dd747ca559df26817e6d4eb5bde06cea4f4c13fa0bb6e52d560d7ef458b40038"),
    ("runs/s4/A1_A_eval_task1_p1dev_all_s20261101", "af4c7b11335781c7a77765617f1ace140797feea5a4d2967b50aaaa68330002f"),
    ("runs/s4/LG1_A_eval_task1_testlike_dev_s20261101", "bf214d64831d0ee377165b5431f3ba68f87341b17480da99b7876210d3de488d"),
    ("runs/s4/ABL_NO_VERIFIER_A_eval_task1_testlike_dev_s20261101", "b6fb2570a4fbc28f6b208fd028e13cb5fec239de42ffe59bdef2abfa2a5cb9d3"),
    ("runs/B0_A_task1_p1dev_llmclient", "9b22c82426224a18587c1315ed80575066f1d28248287ae2b5d4cebf6e678a8d"),
    ("runs/B1_A_task1_p1dev", "dd747ca559df26817e6d4eb5bde06cea4f4c13fa0bb6e52d560d7ef458b40038"),
)


@pytest.mark.parametrize("run_dir,expected_sha", PARITY_CASES)
def test_completed_dev_run_hash_is_unchanged(run_dir: str, expected_sha: str) -> None:
    """已完成 dev run 的 ``config_sha256`` 必须与「用新代码路径重算」完全相等。"""
    config_path = PROJECT_ROOT / run_dir / "config.json"
    if not config_path.exists():
        pytest.skip(f"缺少已完成 run：{run_dir}")
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["config_sha256"] == expected_sha, "已冻结的 dev run 哈希被改了？"

    cid = saved["config_id"]
    track = saved["track"]
    task = saved["task"]
    eval_set = saved["eval_set"]
    split = saved["split"] if saved["split"] != "all" else None
    seed = int((saved.get("seeds") or [0])[0])

    if cid in ("A2", "A3", "LG1", "LG2", "A1") or cid.startswith("ABL_"):
        recomputed = _recompute_agent(cid, track, task, eval_set, split, seed)
    elif cid in ("B0", "B1"):
        recomputed = baseline_resolved_config(
            config_id=cid,
            track=track,
            task=task,
            eval_set=eval_set,
            split=split,
            seed=seed,
            sampling=sampling_for_track(track, seed),
            repair=(saved.get("extra") or {}).get("repair", "p1"),
        )
    elif cid == "B0N":
        recomputed = b0n_resolved_config(
            track=track,
            task=task,
            eval_set=eval_set,
            split=split,
            seed=seed,
            n=int((saved.get("extra") or {}).get("n", 3)),
            sampling=sampling_for_track(track, seed),
        )
    elif cid == "TRIV":
        recomputed = trivial_resolved_config(
            track=track,
            task=task,
            eval_set=eval_set,
            split=split,
            variant=(saved.get("extra") or {}).get("variant", "all1"),
        )
    else:  # pragma: no cover - 未知配置直接失败
        raise AssertionError(f"未知配置 {cid}")

    assert recomputed["config_sha256"] == expected_sha, (
        f"{run_dir}：新代码路径算出的哈希与冻结值不一致"
    )
    # 载荷本身（除运行期字段）也必须逐键一致
    for key, value in recomputed.items():
        if key in ("n_items", "limit"):
            continue
        assert saved.get(key) == value, f"{run_dir} 的载荷字段 {key} 变了"


def test_hash_payload_keys_are_exactly_the_fourteen() -> None:
    """哈希载荷的键集恰好 14 个（防「往载荷里加键」）。"""
    resolved = _recompute_agent(
        "A2", "A", "task1", "eval_task1_testlike", "dev", 20261101
    )
    from miniagent.runners.resolved_config import REQUIRED_KEYS

    payload = {k: v for k, v in resolved.items() if k not in ("n_items", "limit", "config_sha256")}
    assert set(payload) == set(REQUIRED_KEYS)
    assert resolved["config_sha256"] == sha256_text(canonical_json(payload))


# ------------------------------------------------------------------ freeze_configs --check
def test_freeze_configs_check_passes() -> None:
    """``scripts/freeze_configs.py --check`` 必须能跑通（白名单与当前口径一致）。"""
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "freeze_configs.py"), "--check"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "校验通过" in (proc.stdout or "")
