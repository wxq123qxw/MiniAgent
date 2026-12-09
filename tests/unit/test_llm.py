"""LLMClient 与消息不变量的单元测试（方案 §7.2 / §7.3 / §14）。

**不联网**：用注入的假 OpenAI 客户端驱动 `LLMClient`，覆盖启动自检、重试与不可重试分类、
熔断、预算降级、thinking 参数、strict 工具、记账（cached token 与成本）、cassette 离线重放、
trace span 与 content sidecar 脱敏。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from miniagent.llm.client import Backend, CircuitOpenError, LLMClient, LLMError, backend_from_tracks
from miniagent.llm.message import (
    MessageInvariantError,
    append_assistant,
    append_tool_results,
    assert_message_invariants,
    assert_tools_stable,
    tools_fingerprint,
)
from miniagent.trace import Cassette, TraceWriter
from miniagent.types import Budget, LLMResponse, ToolCall, ToolResult, Usage


# ------------------------------------------------------------------ 假后端
class _FakeStatus(Exception):
    def __init__(self, status_code: int, message: str = "boom") -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeCompletions:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.script.pop(0) if self.script else _ok_response()
        if isinstance(item, Exception):
            raise item
        return _Resp(item)


class _FakeModels:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids

    async def list(self) -> Any:
        return type("R", (), {"data": [type("M", (), {"id": i})() for i in self.ids]})()


class _FakeClient:
    def __init__(self, ids: list[str], script: list[Any]) -> None:
        self.models = _FakeModels(ids)
        self.chat = type("C", (), {"completions": _FakeCompletions(script)})()
        self.api_key = "EMPTY"

    async def close(self) -> None:
        return None


class _Resp:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def model_dump(self) -> dict[str, Any]:
        return self._payload


def _ok_response(
    *,
    content: str | None = "hi",
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: str | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    cached: int = 0,
    finish: str = "stop",
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return {
        "id": "chatcmpl-x",
        "model": "qwen2.5-7b",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_cache_hit_tokens": cached,
        },
    }


def _client(tmp_path: Path, script: list[Any] | None = None, *, ids=("qwen2.5-7b",)) -> LLMClient:
    backend = Backend(
        name="vllm-qwen2.5-7b",
        base_url="http://127.0.0.1:8000/v1",
        model="qwen2.5-7b",
        price={"input_miss": 1.0, "input_hit": 0.1, "output": 2.0},
    )
    trace = TraceWriter(tmp_path / "run", "run")
    c = LLMClient(backend, trace=trace, budget=Budget())
    c._client = _FakeClient(list(ids), script or [])  # type: ignore[assignment]
    return c


# ------------------------------------------------------------------ 消息不变量
def test_append_assistant_keeps_reasoning_and_tool_calls() -> None:
    msgs: list[dict[str, Any]] = []
    resp = LLMResponse(
        message={
            "role": "assistant",
            "content": None,
            "reasoning_content": "think",
            "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": "{}"}}],
        },
        content=None,
        reasoning="think",
        tool_calls=(ToolCall(id="c1", name="t", arguments_raw="{}", arguments={}),),
        finish_reason="tool_calls",
        usage=Usage(),
        latency_ms=1,
        model="m",
    )
    append_assistant(msgs, resp)
    assert msgs[0]["reasoning_content"] == "think"
    assert msgs[0]["tool_calls"][0]["id"] == "c1"


def test_tool_results_must_pair_every_call_including_skipped() -> None:
    msgs: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "function": {"name": "a", "arguments": "{}"}},
                {"id": "c2", "function": {"name": "b", "arguments": "{}"}},
            ],
        }
    ]
    append_tool_results(
        msgs,
        [
            (ToolCall(id="c1", name="a", arguments_raw="{}", arguments={}), ToolResult(ok=True, content="ok"), None),
            (ToolCall(id="c2", name="b", arguments_raw="{}", arguments={}), None, "budget_exhausted"),
        ],
    )
    assert [m["tool_call_id"] for m in msgs[1:]] == ["c1", "c2"]
    assert msgs[2]["content"].startswith("[SKIPPED: budget_exhausted]")
    assert_message_invariants(msgs)


def test_invariant_detects_missing_tool_message() -> None:
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "a", "arguments": "{}"}}],
        }
    ]
    with pytest.raises(MessageInvariantError):
        assert_message_invariants(msgs)


def test_invariant_detects_duplicate_tool_call_id() -> None:
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "function": {"name": "a", "arguments": "{}"}},
                {"id": "c1", "function": {"name": "b", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
        {"role": "tool", "tool_call_id": "c1", "content": "y"},
    ]
    with pytest.raises(MessageInvariantError):
        assert_message_invariants(msgs)


def test_tools_fingerprint_and_stability() -> None:
    a = [{"type": "function", "function": {"name": "x", "parameters": {}}}]
    b = [{"function": {"parameters": {}, "name": "x"}, "type": "function"}]
    assert tools_fingerprint(a) == tools_fingerprint(b)
    assert_tools_stable(tools_fingerprint(a), tools_fingerprint(b))
    with pytest.raises(MessageInvariantError):
        assert_tools_stable(tools_fingerprint(a), tools_fingerprint([]))


# ------------------------------------------------------------------ 启动自检
@pytest.mark.asyncio
async def test_startup_assertion_rejects_unknown_model(tmp_path: Path) -> None:
    c = _client(tmp_path, ids=("other-model",))
    with pytest.raises(LLMError, match="不在"):
        await c.assert_model_available()


# ------------------------------------------------------------------ 调用与记账
@pytest.mark.asyncio
async def test_complete_parses_tool_calls_and_accounts_usage(tmp_path: Path) -> None:
    payload = _ok_response(
        content=None,
        tool_calls=[{"id": "c1", "function": {"name": "poem_structure", "arguments": '{"content":"x"}'}}],
        prompt_tokens=100,
        completion_tokens=20,
        cached=40,
        finish="tool_calls",
    )
    c = _client(tmp_path, [payload])
    resp = await c.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert resp.has_tool_calls
    assert resp.tool_calls[0].name == "poem_structure"
    assert resp.tool_calls[0].arguments == {"content": "x"}
    assert resp.usage.prompt_tokens == 100
    assert resp.usage.cached_tokens == 40
    # 成本：未命中 60 × 1.0 + 命中 40 × 0.1 + 输出 20 × 2.0（每 1M）
    assert resp.usage.cost_usd == pytest.approx((60 * 1.0 + 40 * 0.1 + 20 * 2.0) / 1_000_000)
    assert c.budget.llm_calls == 1
    # span 落盘且带 OTel 属性
    spans = (tmp_path / "run" / "spans.jsonl").read_text(encoding="utf-8").splitlines()
    span = json.loads(spans[-1])
    assert span["name"] == "chat qwen2.5-7b"
    assert span["attributes"]["gen_ai.operation.name"] == "chat"
    assert span["attributes"]["gen_ai.usage.input_tokens"] == 100
    assert span["attributes"]["gen_ai.usage.cache_read.input_tokens"] == 40


@pytest.mark.asyncio
async def test_malformed_tool_arguments_become_parse_error(tmp_path: Path) -> None:
    payload = _ok_response(
        content=None,
        tool_calls=[{"id": "c1", "function": {"name": "t", "arguments": "{not json"}}],
    )
    c = _client(tmp_path, [payload])
    resp = await c.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert resp.tool_calls[0].arguments is None
    assert resp.tool_calls[0].parse_error


@pytest.mark.asyncio
async def test_reasoning_content_is_preserved(tmp_path: Path) -> None:
    c = _client(tmp_path, [_ok_response(reasoning="think hard")])
    resp = await c.complete([{"role": "user", "content": "hi"}])
    assert resp.reasoning == "think hard"
    assert resp.message["reasoning_content"] == "think hard"


# ------------------------------------------------------------------ 重试 / 熔断
@pytest.mark.asyncio
async def test_400_is_not_retried(tmp_path: Path) -> None:
    c = _client(tmp_path, [_FakeStatus(400, "invalid tool_call_id pairing")])
    with pytest.raises(LLMError, match="不可重试"):
        await c.complete([{"role": "user", "content": "hi"}])
    assert c.n_retries == 0


@pytest.mark.asyncio
async def test_429_is_retried_then_succeeds(tmp_path: Path) -> None:
    c = _client(tmp_path, [_FakeStatus(429), _ok_response()])
    resp = await c.complete([{"role": "user", "content": "hi"}])
    assert resp.content == "hi"
    assert c.n_retries == 1


@pytest.mark.asyncio
async def test_circuit_opens_after_repeated_failures(tmp_path: Path) -> None:
    c = _client(tmp_path, [_FakeStatus(503)] * 20)
    for _ in range(LLMClient.CB_THRESHOLD):
        with pytest.raises(LLMError):
            await c.complete([{"role": "user", "content": "hi"}])
    assert c.n_circuit_opens >= 1
    with pytest.raises(CircuitOpenError):
        await c.complete([{"role": "user", "content": "hi"}])


# ------------------------------------------------------------------ 降级与参数
@pytest.mark.asyncio
async def test_budget_warning_tightens_max_tokens(tmp_path: Path) -> None:
    c = _client(tmp_path, [_ok_response()])
    c.budget.llm_calls = c.budget.max_llm_calls - 1  # 使用率逼近上限
    await c.complete([{"role": "user", "content": "hi"}], max_tokens=512)
    sent = c._client.chat.completions.calls[-1]  # type: ignore[attr-defined]
    assert sent["max_tokens"] == c.backend.warn_max_tokens


@pytest.mark.asyncio
async def test_thinking_disables_temperature_and_sets_extra_body(tmp_path: Path) -> None:
    backend = backend_from_tracks("B")
    trace = TraceWriter(tmp_path / "runB", "runB")
    c = LLMClient(backend, trace=trace, budget=Budget())
    c._client = _FakeClient(["deepseek-v4-pro"], [_ok_response()])  # type: ignore[assignment]
    await c.complete(
        [{"role": "user", "content": "hi"}], temperature=0.2, thinking=True, reasoning_effort="high"
    )
    sent = c._client.chat.completions.calls[-1]  # type: ignore[attr-defined]
    assert "temperature" not in sent
    assert sent["extra_body"] == {"thinking": {"type": "enabled"}}
    assert sent["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_deepseek_non_thinking_sends_disabled_and_temperature(tmp_path: Path) -> None:
    backend = backend_from_tracks("B")
    trace = TraceWriter(tmp_path / "runB2", "runB2")
    c = LLMClient(backend, trace=trace, budget=Budget())
    c._client = _FakeClient(["deepseek-v4-pro"], [_ok_response()])  # type: ignore[assignment]
    await c.complete([{"role": "user", "content": "hi"}], temperature=0.0)
    sent = c._client.chat.completions.calls[-1]  # type: ignore[attr-defined]
    assert sent["temperature"] == 0.0
    assert sent["extra_body"] == {"thinking": {"type": "disabled"}}


# ------------------------------------------------------------------ cassette
@pytest.mark.asyncio
async def test_cassette_replay_does_not_call_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cassette.jsonl"
    c = _client(tmp_path)
    # 录制必须用客户端自己的指纹构造器，否则回放时 hash 对不上
    payload = c.cassette_payload([{"role": "user", "content": "hi"}])
    rec = Cassette.load(path)
    rec.record(payload, _ok_response(content="from-cassette"))

    monkeypatch.setenv("MINIAGENT_REPLAY", "1")
    c.cassette = Cassette.load(path)
    resp = await c.complete([{"role": "user", "content": "hi"}])
    assert resp.content == "from-cassette"
    assert c._client.chat.completions.calls == []  # type: ignore[attr-defined]


# ------------------------------------------------------------------ 脱敏
@pytest.mark.asyncio
async def test_request_body_in_sidecar_is_redacted(tmp_path: Path) -> None:
    c = _client(tmp_path, [_ok_response()])
    await c.complete([{"role": "user", "content": "my key is sk-abcdef1234567890"}])
    sidecar = tmp_path / "run" / "content"
    texts = [p.read_text(encoding="utf-8") for p in sidecar.glob("*.txt")]
    assert any("[REDACTED_API_KEY]" in t for t in texts)
    assert not any("sk-abcdef1234567890" in t for t in texts)


# ------------------------------------------------------------------ 轨迹
@pytest.mark.asyncio
async def test_unparsed_tool_call_is_flagged(tmp_path: Path) -> None:
    payload = _ok_response(content='<tool_call>{"name":"x","arguments":{}}</tool_call>')
    c = _client(tmp_path, [payload])
    await c.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    span = json.loads((tmp_path / "run" / "spans.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert span["attributes"]["miniagent.unparsed_tool_call_suspected"] is True
