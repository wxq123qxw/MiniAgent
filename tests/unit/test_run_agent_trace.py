"""``run_agent`` 的 trace 接线单测（S5：真实 ``TraceWriter`` 接进运行器）。

覆盖：

1. A2（Supervisor 路径）产出 ``spans.jsonl`` + ``content/``，且能被
   :func:`miniagent.trace.replay.read_spans` + :func:`miniagent.trace.replay.build_tree`
   重建出「item → 角色 → LLM/工具」树；
2. **A1 路径**同样产出 span（历史上只接了 Supervisor 路径，差点又漏掉 A1）；
3. ``MINIAGENT_TRACE=0`` 时**不产生**任何 span / content 文件；
4. config 哈希载荷**没被** trace 改动（键集仍恰好是那 14 个键）。

**全程离线**：用假 LLM（照 ``tests/unit/test_run_agent.py`` 的 ``FakeLLM`` 写法）。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from miniagent.runners.run_agent import run_experiment
from miniagent.trace import build_tree, read_spans

#: 角色识别标记：只看该段的指令文案（与 ``test_run_agent.py`` 同口径）。
_ROLE_MARKERS = (
    ("「字词释义」这一段", "solver_words"),
    ("「诗句翻译」这一段", "solver_sents"),
    ("「情感选择」这一段", "solver_emotion"),
    ("一次性完成三件事", "solver_all"),
)


def _payload(messages: Sequence[Any]) -> tuple[str, dict[str, Any]]:
    role = ""
    item: dict[str, Any] = {}
    for message in reversed(list(messages)):
        if isinstance(message, str):
            content = message
        elif isinstance(message, dict):
            content = message.get("content")
        else:
            content = getattr(message, "content", "")
        if not isinstance(content, str) or not content.strip():
            continue
        try:
            blob = json.loads(content)
        except (TypeError, ValueError):
            continue
        if not isinstance(blob, dict) or not isinstance(blob.get("item"), dict):
            continue
        item = blob["item"]
        instruction = str(blob.get("instruction") or "")
        for marker, name in _ROLE_MARKERS:
            if marker in instruction:
                role = name
                break
    return role, item


class FakeLLM:
    """按角色返回脚本化的 ``submit_answer`` 工具调用（离线）。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        from miniagent.types import LLMResponse, ToolCall, Usage

        role, item = _payload(messages)
        idx = int(item.get("idx") or 0)
        words = {str(w): "这是该字词在诗中的含义。" for w in (item.get("qa_words") or [])}
        sents = {str(s): "这是该诗句的白话译文。" for s in (item.get("qa_sents") or [])}
        if role == "solver_all":
            payload = {
                "idx": idx,
                "ans_qa_words": words,
                "ans_qa_sents": sents,
                "choose_id": "A",
            }
        else:
            payload = {
                "idx": idx,
                "ans_qa_words": words if role == "solver_words" else {},
                "ans_qa_sents": sents if role == "solver_sents" else {},
                "choose_id": "A" if role == "solver_emotion" else "",
            }
        self.calls.append({"role": role, "idx": idx})
        raw = json.dumps(payload, ensure_ascii=False)
        call_id = f"call_{role}_{len(self.calls)}"
        return LLMResponse(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "submit_answer", "arguments": raw},
                    }
                ],
            },
            content=None,
            reasoning=None,
            tool_calls=(
                ToolCall(id=call_id, name="submit_answer", arguments_raw=raw, arguments=payload),
            ),
            finish_reason="tool_calls",
            usage=Usage(prompt_tokens=12, completion_tokens=6),
            latency_ms=1,
            model="fake",
        )


def _run(config_id: str, out: Path, **kwargs: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "config_id": config_id,
        "track": "A",
        "eval_set": "eval_task1_p1dev",
        "split": None,
        "seed": 20261101,
        "concurrency": 2,
        "out": out,
        "limit": 2,
    }
    params.update(kwargs)
    return asyncio.run(run_experiment(**params))


def _walk(node: dict[str, Any], depth: int = 1) -> list[tuple[int, dict[str, Any]]]:
    out = [(depth, node)]
    for child in node.get("children") or []:
        out.extend(_walk(child, depth + 1))
    return out


# ------------------------------------------------------------------ A2（Supervisor 路径）
def test_a2_run_writes_spans_and_content(tmp_path: Path) -> None:
    """A2：真实 TraceWriter → ``spans.jsonl`` + ``content/``，且能重建树。"""
    llm = FakeLLM()
    _run("A2", tmp_path / "run_a2", llm=llm)

    out = tmp_path / "run_a2"
    spans_path = out / "spans.jsonl"
    assert spans_path.is_file(), "A2 必须产出 spans.jsonl"
    assert spans_path.stat().st_size > 0
    assert (out / "content").is_dir(), "必须有 content sidecar 目录"

    spans, skipped = read_spans(spans_path)
    assert skipped == 0, "不得有写坏的行"
    assert spans

    # item 级根 span：每条 item 一个 ``invoke_workflow item-{idx}``
    roots = [s for s in spans if s["type"] == "node" and s["name"].startswith("invoke_workflow item-")]
    assert roots, "缺少 item 级根 span"
    item_idxs = {s["attributes"].get("miniagent.item_idx") for s in roots}
    assert item_idxs == {0, 1}, item_idxs

    # 树：item 根 → （节点 / 角色）→ LLM / 工具
    tree = build_tree(spans)
    assert not tree["orphans"], f"不得有孤儿 span：{len(tree['orphans'])}"
    assert len(tree["roots"]) == len(roots)
    flat = [node for root in tree["roots"] for node in _walk(root)]
    names = [node["name"] for _depth, node in flat]
    assert any(n.startswith("invoke_agent ") for n in names), names
    assert any(n.startswith("chat ") for n in names), names
    assert any(n.startswith("execute_tool ") for n in names), names
    # 「item → 角色 → LLM」必须真的串起来（LLM span 的祖先里有角色 span）
    llm_parents = {
        node["parent_span_id"]
        for _d, node in flat
        if node["name"].startswith("chat ")
    }
    agent_ids = {
        node["span_id"] for _d, node in flat if node["name"].startswith("invoke_agent ")
    }
    assert llm_parents & agent_ids, "LLM span 必须挂在角色 span 下面"

    # content sidecar：llm span 的 input_ref / output_ref 指向真实文件
    llm_spans = [s for s in spans if s["name"].startswith("chat ")]
    assert llm_spans
    for span in llm_spans:
        for key in ("input_ref", "output_ref"):
            ref = span.get(key)
            assert isinstance(ref, str) and ref.startswith("content/"), (key, ref)
            assert (out / ref).is_file(), ref


# ------------------------------------------------------------------ A1 路径
def test_a1_path_also_writes_spans(tmp_path: Path) -> None:
    """A1（单 Agent 路径）**同样**要产出 span——别再只接 Supervisor。"""
    llm = FakeLLM()
    _run("A1", tmp_path / "run_a1", llm=llm)

    out = tmp_path / "run_a1"
    spans_path = out / "spans.jsonl"
    assert spans_path.is_file(), "A1 必须产出 spans.jsonl"
    spans, skipped = read_spans(spans_path)
    assert skipped == 0
    roots = [
        s for s in spans if s["name"].startswith("invoke_workflow item-")
    ]
    assert roots, "A1 也要有 item 级根 span"
    tree = build_tree(spans)
    flat = [node for root in tree["roots"] for node in _walk(root)]
    names = [node["name"] for _d, node in flat]
    assert any(n.startswith("invoke_agent solver_all") for n in names), names
    assert any(n.startswith("chat ") for n in names), names


# ------------------------------------------------------------------ 开关
def test_trace_disabled_produces_no_span_files(tmp_path: Path, monkeypatch: Any) -> None:
    """``MINIAGENT_TRACE=0``：不产生 spans.jsonl / content/，其余产物照旧。"""
    monkeypatch.setenv("MINIAGENT_TRACE", "0")
    llm = FakeLLM()
    summary = _run("A2", tmp_path / "run_off", llm=llm)

    out = tmp_path / "run_off"
    assert not (out / "spans.jsonl").exists()
    assert not (out / "content").exists()
    # 其余产物照旧
    assert (out / "summary.json").is_file()
    assert (out / "predictions.json").is_file()
    assert summary["n_items"] == 2


# ------------------------------------------------------------------ config 载荷未变
def test_config_payload_has_no_trace_keys(tmp_path: Path) -> None:
    """trace 是纯附加产物：config 哈希载荷键集**没变**。"""
    from miniagent.runners.resolved_config import REQUIRED_KEYS

    _run("A2", tmp_path / "run_cfg", llm=FakeLLM())
    resolved = json.loads((tmp_path / "run_cfg" / "config.json").read_text(encoding="utf-8"))
    payload_keys = set(resolved) - {"config_sha256", "n_items", "limit"}
    assert payload_keys == set(REQUIRED_KEYS), payload_keys ^ set(REQUIRED_KEYS)
    assert len(resolved["config_sha256"]) == 64


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
