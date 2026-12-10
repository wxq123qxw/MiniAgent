"""``run_b0n`` / ``run_decomp`` 的合规标注必须按轨写（收尾修复）。

背景：这两个 runner 曾把 ``summary.json`` 的 ``compliance`` 硬编码成主轨文案，
导致副轨 B 的 B0N / B2 / B3 产物**没有**自曝「闭源 / 不作为竞赛提交」。
已补修的 3 个 summary 用的是带模型名与「不得与 A 轨混比」的文案，
本测试把**代码产物**与**磁盘上已补修的产物**锁在一起，防止再次漂移。
"""
from __future__ import annotations

import json
from pathlib import Path

from miniagent.runners.run_b0n import compliance_note as b0n_compliance
from miniagent.runners.run_decomp import compliance_note as decomp_compliance

ROOT = Path(__file__).resolve().parents[2]
TRACK_A_TEXT = "主轨合规：开源 Qwen2.5-7B-Instruct（≤10B），无查询时检索，无向量库"
TRACK_B_TEXT = "副轨：闭源 DeepSeek（deepseek-v4-pro），不作为竞赛提交；不得与 A 轨数字混比"


def test_track_a_text_unchanged() -> None:
    assert b0n_compliance("A") == TRACK_A_TEXT
    assert decomp_compliance("A") == TRACK_A_TEXT
    # 大小写不敏感
    assert b0n_compliance("a") == TRACK_A_TEXT


def test_track_b_text_is_explicit() -> None:
    for fn in (b0n_compliance, decomp_compliance):
        text = fn("B")
        assert text == TRACK_B_TEXT
        assert "不作为竞赛提交" in text
        assert "不得与 A 轨数字混比" in text
        assert "主轨合规" not in text


def test_code_matches_already_patched_artifacts() -> None:
    """代码产出的 B 轨文案必须与磁盘上已补修的 summary 逐字一致。"""
    patched = [
        ROOT / "runs" / "s4b" / "B0N_B_eval_task1_testlike_dev_s20261101" / "summary.json",
        ROOT / "runs" / "s4b" / "B2_B_eval_task1_testlike_dev_s20261101" / "summary.json",
        ROOT / "runs" / "s4b" / "B3_B_eval_task1_testlike_dev_s20261101" / "summary.json",
    ]
    for path in patched:
        if not path.is_file():  # 产物被清理时跳过，不让测试变脆
            continue
        got = json.loads(path.read_text(encoding="utf-8")).get("compliance")
        assert got == TRACK_B_TEXT, f"{path.name} 的 compliance 与代码不一致：{got!r}"


def test_no_runner_hardcodes_track_a_for_b() -> None:
    """反向护栏：任何副轨 run 的 summary 都不得出现「主轨合规」。"""
    for root in (ROOT / "runs" / "s4b", ROOT / "runs" / "s4b_locked"):
        if not root.is_dir():
            continue
        for summary in root.glob("*/summary.json"):
            blob = json.loads(summary.read_text(encoding="utf-8"))
            if str(blob.get("track", "")).upper() != "B":
                continue
            text = str(blob.get("compliance") or "")
            assert "主轨合规" not in text, f"{summary} 是副轨却写了主轨合规：{text!r}"
