"""运行配置哈希载荷的契约测试（方案 §20.1 / 审计 P2）。

**为什么需要**：S3 要主张「MiniAgent 与 LangGraph 的载荷**只差 framework**」，
这个主张只有在**两套框架共用同一个构造器**、且**载荷键集被测试钉死**时才可证明。
没有这个测试，任何一侧多写一个键（例如把 `n_items` 算进哈希）都会静默改变
`config_sha256`，冻结白名单与公平性断言随之失效。
"""
from __future__ import annotations

import pytest

from miniagent.runners import resolved_config as RC


def _base_kwargs(**over):
    kwargs = dict(
        config_id="A2",
        track="A",
        framework="miniagent",
        task="task1",
        eval_set="eval_task1_testlike",
        split="locked",
        seeds=[20261101],
        sampling={"temperature": 0.2, "max_tokens": 512, "seed": "per-run"},
        system_prompt_sha256={"solver_words": "a" * 64},
    )
    kwargs.update(over)
    return kwargs


def test_payload_key_set_is_exactly_the_contract() -> None:
    out = RC.build_resolved_config(**_base_kwargs())
    payload = set(out) - {"config_sha256"}
    assert payload == set(RC.REQUIRED_KEYS), (
        f"载荷键集必须恰好是 {sorted(RC.REQUIRED_KEYS)}，实际 {sorted(payload)}"
    )
    assert len(RC.REQUIRED_KEYS) == 14


def test_run_size_never_enters_the_hash() -> None:
    """n_items / limit 属于运行规模，不得进哈希（否则同配置不同 --limit 会得到不同身份）。"""
    a = RC.build_resolved_config(**_base_kwargs())
    b = RC.build_resolved_config(**_base_kwargs())
    a["n_items"] = 5
    a["limit"] = 5
    b["n_items"] = 149
    b["limit"] = 0
    assert a["config_sha256"] == b["config_sha256"]


def test_assert_payload_keys_rejects_forbidden_keys() -> None:
    payload = {k: None for k in RC.REQUIRED_KEYS}
    RC.assert_payload_keys(payload)  # 合法载荷不应抛
    with pytest.raises(ValueError):
        RC.assert_payload_keys({**payload, "n_items": 31})
    with pytest.raises(ValueError):
        RC.assert_payload_keys({**payload, "limit": 5})
    with pytest.raises(ValueError):
        RC.assert_payload_keys({k: v for k, v in payload.items() if k != "extra"})


def test_hash_changes_with_framework_and_with_extra() -> None:
    """framework 在载荷里 → 两侧哈希按设计不相等；extra 变化也必须改变哈希。"""
    mini = RC.build_resolved_config(**_base_kwargs(framework="miniagent"))
    lg = RC.build_resolved_config(**_base_kwargs(framework="langgraph"))
    assert mini["config_sha256"] != lg["config_sha256"]

    same = RC.build_resolved_config(**_base_kwargs(extra={"repair": "p1"}))
    other = RC.build_resolved_config(**_base_kwargs(extra={"repair": "none"}))
    assert same["config_sha256"] != other["config_sha256"]


def test_payloads_differ_only_in_framework() -> None:
    """S3 的可证明主张：把 framework 换成 langgraph，其余键完全相同。"""
    mini = RC.build_resolved_config(**_base_kwargs(framework="miniagent"))
    lg = RC.build_resolved_config(**_base_kwargs(framework="langgraph"))
    diff = {k for k in RC.REQUIRED_KEYS if mini[k] != lg[k]}
    assert diff == {"framework"}, f"两侧载荷应只差 framework，实际差异键：{sorted(diff)}"
