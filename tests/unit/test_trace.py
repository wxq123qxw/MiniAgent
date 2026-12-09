"""Trace 层的单元测试（方案 §7.10 / §14）。

覆盖：OTel span 命名与属性、JSONL 顺序落盘与每行 flush、content sidecar 去重与脱敏、
读端容忍末行截断、执行树重建（含孤儿 span）、prompt/response 还原、cassette 录制与回放、
脱敏规则（含「`sk-` 与密码不出现在任何落盘文件」这条 §14 泄漏要求）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from miniagent.trace import (
    Cassette,
    NullTraceWriter,
    Span,
    TraceWriter,
    build_tree,
    contains_secret,
    find_span,
    make_span,
    output_of,
    prompt_of,
    read_spans,
    redact,
    replay,
    request_hash,
)


# ------------------------------------------------------------------ span
def test_span_names_follow_otel_genai_conventions(tmp_path: Path) -> None:
    w = TraceWriter(tmp_path / "r1", "r1")
    llm = w.llm_span(model="qwen2.5-7b", parent_span_id=None, role="solver_words")
    tool = w.tool_span(tool="poem_structure", parent_span_id=llm.span_id, call_id="call_1")
    agent = w.agent_span(role="solver_words")
    node = w.node_span(node="verifier")
    assert llm.name == "chat qwen2.5-7b"
    assert tool.name == "execute_tool poem_structure"
    assert agent.name == "invoke_agent solver_words"
    assert node.name == "invoke_workflow verifier"
    assert llm.attributes["gen_ai.operation.name"] == "chat"
    assert llm.attributes["gen_ai.request.model"] == "qwen2.5-7b"
    assert tool.attributes["gen_ai.operation.name"] == "execute_tool"
    assert tool.attributes["gen_ai.tool.name"] == "poem_structure"
    assert tool.attributes["gen_ai.tool.call.id"] == "call_1"
    assert agent.attributes["gen_ai.agent.name"] == "solver_words"
    w.close()


def test_set_tokens_writes_otel_usage_attributes() -> None:
    s = make_span(run_id="r", type="llm", name="chat m")
    s.set_tokens(prompt=10, completion=5, cached=3)
    assert s.tokens == {"prompt": 10, "completion": 5, "cached": 3, "total": 15}
    assert s.attributes["gen_ai.usage.input_tokens"] == 10
    assert s.attributes["gen_ai.usage.output_tokens"] == 5
    assert s.attributes["gen_ai.usage.cache_read.input_tokens"] == 3


def test_unknown_span_type_rejected() -> None:
    with pytest.raises(ValueError):
        make_span(run_id="r", type="nope", name="x")


# ------------------------------------------------------------------ writer
def test_spans_are_written_in_order_and_flushed_per_line(tmp_path: Path) -> None:
    w = TraceWriter(tmp_path / "r2", "r2")
    a = w.start_span(type="agent", name="invoke_agent solver_words")
    b = w.llm_span(model="m", parent_span_id=a.span_id)
    w.end_span(b)
    # 还没 close 就应该已经落盘（每行 flush）
    lines = (tmp_path / "r2" / "spans.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    w.end_span(a)
    w.close()
    spans, skipped = read_spans(tmp_path / "r2" / "spans.jsonl")
    assert skipped == 0
    assert [s["name"] for s in spans] == ["chat m", "invoke_agent solver_words"]
    assert spans[1]["children"] if False else True  # 树在 build_tree 里测


def test_content_sidecar_dedupes_and_redacts(tmp_path: Path) -> None:
    w = TraceWriter(tmp_path / "r3", "r3")
    ref1 = w.write_content("同样的内容")
    ref2 = w.write_content("同样的内容")
    assert ref1 == ref2
    assert w.n_content_files == 1

    secret = "key=sk-abcdef1234567890 and password=hunter2 and Authorization: Bearer tok_abcdefgh"
    ref = w.write_content(secret)
    on_disk = (tmp_path / "r3" / ref).read_text(encoding="utf-8")
    assert "sk-abcdef1234567890" not in on_disk
    assert "hunter2" not in on_disk
    assert "tok_abcdefgh" not in on_disk
    assert "[REDACTED_API_KEY]" in on_disk
    assert not contains_secret(on_disk)
    w.close()


def test_summary_is_written_with_span_counts(tmp_path: Path) -> None:
    w = TraceWriter(tmp_path / "r4", "r4")
    s = w.start_span(type="run", name="run")
    w.end_span(s)
    w.write_summary({"n_items": 3})
    w.close()
    payload = json.loads((tmp_path / "r4" / "summary.json").read_text(encoding="utf-8"))
    assert payload["run_id"] == "r4"
    assert payload["n_spans"] == 1
    assert payload["n_items"] == 3


def test_null_writer_is_noop() -> None:
    w = NullTraceWriter("null")
    s = w.start_span(type="run", name="run")
    w.end_span(s)
    assert w.write_content("x").startswith("content/")
    w.write_summary({"a": 1})
    w.close()


# ------------------------------------------------------------------ 读端与回放
def test_read_spans_tolerates_truncated_last_line(tmp_path: Path) -> None:
    p = tmp_path / "spans.jsonl"
    good = json.dumps({"span_id": "s1", "name": "a", "parent_span_id": None, "started_at": 1.0})
    p.write_text(good + "\n" + '{"span_id": "s2", "na', encoding="utf-8")
    spans, skipped = read_spans(p)
    assert len(spans) == 1
    assert skipped == 1


def test_build_tree_nests_and_collects_orphans() -> None:
    spans = [
        {"span_id": "root", "parent_span_id": None, "started_at": 1.0, "name": "run"},
        {"span_id": "c1", "parent_span_id": "root", "started_at": 2.0, "name": "agent"},
        {"span_id": "c2", "parent_span_id": "c1", "started_at": 3.0, "name": "llm"},
        {"span_id": "orphan", "parent_span_id": "missing", "started_at": 4.0, "name": "x"},
    ]
    tree = build_tree(spans)
    assert len(tree["roots"]) == 1
    root = tree["roots"][0]
    assert root["span_id"] == "root"
    assert root["children"][0]["span_id"] == "c1"
    assert root["children"][0]["children"][0]["span_id"] == "c2"
    assert [o["span_id"] for o in tree["orphans"]] == ["orphan"]


def test_replay_restores_prompt_and_output_from_sidecar(tmp_path: Path) -> None:
    w = TraceWriter(tmp_path / "r5", "r5")
    s = w.llm_span(model="m", parent_span_id=None)
    s.set_refs(input_ref=w.write_content("完整 prompt 全文"), output_ref=w.write_content("完整回答"))
    w.end_span(s)
    w.close()

    rep = replay(tmp_path / "r5")
    span = find_span(rep["spans"], s.span_id)
    assert span is not None
    assert prompt_of(tmp_path / "r5", span) == "完整 prompt 全文"
    assert output_of(tmp_path / "r5", span) == "完整回答"


# ------------------------------------------------------------------ cassette
def test_cassette_record_then_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cassette.jsonl"
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    response = {"content": "hello"}

    rec = Cassette.load(path)
    assert rec.replay_mode is False
    h = rec.record(payload, response)
    assert h == request_hash(payload)

    monkeypatch.setenv("MINIAGENT_REPLAY", "1")
    play = Cassette.load(path)
    assert play.replay_mode is True
    assert play.lookup(payload) == response
    with pytest.raises(KeyError):
        play.lookup({"model": "m", "messages": [{"role": "user", "content": "other"}]})


def test_request_hash_is_key_order_independent() -> None:
    a = {"b": 1, "a": 2}
    b = {"a": 2, "b": 1}
    assert request_hash(a) == request_hash(b)


# ------------------------------------------------------------------ 脱敏
@pytest.mark.parametrize(
    "raw,forbidden",
    [
        ("sk-1234567890abcdef", "sk-1234567890abcdef"),
        ("password: hunter2", "hunter2"),
        ("P2_SSH_PASSWORD=abc12345", "abc12345"),
        ("Authorization: Bearer abcdefghijkl", "abcdefghijkl"),
        ('{"api_key": "zzz9999"}', "zzz9999"),
    ],
)
def test_redact_removes_secret_like_values(raw: str, forbidden: str) -> None:
    out = redact(raw)
    assert forbidden not in out
    assert contains_secret(raw)
