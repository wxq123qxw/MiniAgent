"""LLMClient：一个 OpenAI 兼容出口，两种后端（方案 §7.3）。

后端只有 `base_url`/model/参数集合不同：
- 主轨 A：本地 vLLM（`http://127.0.0.1:8000/v1`，无 key，per-request `seed`）
- 副轨 B：DeepSeek（`https://api.deepseek.com`，`thinking` 开关、`strict` 工具走 beta base_url）

**必须实现的行为**（逐条对应方案 §7.3 / §7.2）：
1. 启动自检：`GET {base_url}/models` 断言目标 model 在列表里，不在则立即失败
   （DeepSeek 的模型名已从 `deepseek-chat` 换成 `deepseek-flash`/`deepseek-v4-pro`）。
2. 重试：3 次、指数退避 + 抖动；429/5xx/超时/连接错误可重试；
   **400/401/403 不重试**（400 属 harness bug，必须立刻暴露并把请求体写进 trace）。
3. 熔断：连续 5 次可重试失败 → 开 60 秒，半开探测一次。
4. 并发与限流：`asyncio.Semaphore(concurrency)` + 可选令牌桶。
5. thinking：DeepSeek 用 `extra_body={"thinking": {...}}` + `reasoning_effort`；
   thinking 开启时**不传 temperature**（被忽略还误导日志）；`reasoning_content` 原样保留在
   `LLMResponse.message` 里，由调用方原样回灌（否则带 tools 的后续请求 400）。
6. strict 工具：`base_url` 切到 beta 且所有 function 设 `strict: true`。
7. 记账：从 `response.usage` 读 prompt/completion/cached token；DeepSeek 成本默认按
   **峰时价**保守计价并记录 UTC 时间戳；vLLM 记 `gpu_seconds`、成本 0。
8. 前缀缓存友好：system + tools 放在最前且跨 item 字节稳定（由调用方保证，客户端只校验）。
9. 降级：预算使用率 ≥warn_ratio 时收紧 `max_tokens` 并记 `miniagent.degrade_level`；
   「强制 submit_answer + 追加 user 消息」由 AgentLoop 负责（§7.6 step 5），避免两处实现。
10. trace：每次调用一个 `chat {model}` span，属性用 `gen_ai.*`，prompt/response 全文写
    content sidecar（**脱敏**）。
11. cassette：`MINIAGENT_REPLAY=1` 时按请求指纹离线重放，不真实调用。
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from openai import AsyncOpenAI

from miniagent.trace import Cassette, NullTraceWriter, TraceWriter
from miniagent.types import Budget, LLMResponse, ToolCall, Usage


class LLMError(RuntimeError):
    """不可重试的 LLM 失败（400/401/403、模型名错误、熔断打开等）。"""


class CircuitOpenError(LLMError):
    """熔断器打开中。"""


@dataclass
class Backend:
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    api_key_default: str = "EMPTY"
    supports_thinking: bool = False
    supports_strict_tools: bool = False
    strict_base_url: str | None = None
    max_context: int = 8192
    max_output: int = 2048
    concurrency: int = 16
    connect_timeout: float = 10.0
    read_timeout: float = 120.0
    rate_limit_rps: float | None = None
    price: dict[str, float] | None = None
    provider: str = "vllm"
    server_address: str = "127.0.0.1"
    server_port: int = 8000
    warn_max_tokens: int = 256

    @property
    def is_deepseek(self) -> bool:
        return "deepseek" in self.base_url


def backend_from_tracks(track: str, model: str | None = None) -> Backend:
    """从 `configs/tracks.yaml` 的语义构造 Backend（不引入 yaml 依赖的硬编码兜底）。"""
    if track == "A":
        return Backend(
            name="vllm-qwen2.5-7b",
            base_url=os.environ.get("P2_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            model=model or os.environ.get("P2_VLLM_MODEL", "qwen2.5-7b"),
            api_key_env="P2_VLLM_API_KEY",
            api_key_default="EMPTY",
            supports_thinking=False,
            supports_strict_tools=False,
            max_context=8192,
            max_output=2048,
            concurrency=16,
            read_timeout=120.0,
            price=None,
            provider="vllm",
        )
    if track == "B":
        mdl = model or "deepseek-v4-pro"
        price = (
            {"input_miss": 1.32, "input_hit": 0.044, "output": 3.96}
            if mdl == "deepseek-v4-pro"
            else {"input_miss": 0.30, "input_hit": 0.006, "output": 1.20}
        )
        return Backend(
            name=f"deepseek-{mdl.split('-')[-1]}",
            base_url="https://api.deepseek.com",
            model=mdl,
            api_key_env="DEEPSEEK_API_KEY",
            api_key_default="",
            supports_thinking=True,
            supports_strict_tools=True,
            strict_base_url="https://api.deepseek.com/beta",
            max_context=1_000_000,
            max_output=384_000,
            concurrency=32,
            read_timeout=300.0,
            rate_limit_rps=None,
            price=price,
            provider="deepseek",
            server_address="api.deepseek.com",
            server_port=443,
        )
    raise ValueError(f"未知 track={track!r}")


@dataclass
class _TokenBucket:
    rate: float
    capacity: float = 0.0
    tokens: float = 0.0
    updated: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.capacity = self.capacity or max(1.0, self.rate)
        self.tokens = self.capacity

    async def acquire(self) -> None:
        while True:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return
            await asyncio.sleep(max(0.01, (1.0 - self.tokens) / self.rate))


class LLMClient:
    """实现 `interfaces.LLMClientProtocol`。"""

    RETRYABLE_STATUS = (408, 409, 425, 429, 500, 502, 503, 504)
    NON_RETRYABLE_STATUS = (400, 401, 403, 404, 422)
    MAX_ATTEMPTS = 3
    CB_THRESHOLD = 5
    CB_OPEN_SECONDS = 60.0

    def __init__(
        self,
        backend: Backend,
        *,
        trace: TraceWriter | None = None,
        budget: Budget | None = None,
        cassette: Cassette | None = None,
        parent_span_id: str | None = None,
        role: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.backend = backend
        self.trace = trace or NullTraceWriter("null")
        self.budget = budget or Budget()
        self.cassette = cassette
        self.parent_span_id = parent_span_id
        self.role = role
        self.seed = seed

        api_key = os.environ.get(backend.api_key_env or "", backend.api_key_default)
        if backend.is_deepseek and not api_key:
            raise LLMError(
                f"缺少环境变量 {backend.api_key_env}（凭证只能通过环境变量注入，方案 §1.4）"
            )
        self._client = AsyncOpenAI(
            api_key=api_key or "EMPTY",
            base_url=backend.base_url,
            timeout=backend.read_timeout,
            max_retries=0,  # 重试自己管，便于记账与 span
        )
        self._sem = asyncio.Semaphore(backend.concurrency)
        self._bucket = _TokenBucket(backend.rate_limit_rps) if backend.rate_limit_rps else None
        self._consecutive_failures = 0
        self._open_until = 0.0
        self.n_calls = 0
        self.n_retries = 0
        self.n_circuit_opens = 0

    # ---------------------------------------------------------------- 启动自检
    async def assert_model_available(self) -> list[str]:
        resp = await self._client.models.list()
        ids = [m.id for m in resp.data]
        if self.backend.model not in ids:
            raise LLMError(
                f"模型 {self.backend.model!r} 不在 {self.backend.base_url} 的列表里：{ids}。"
                "请核对 served-model-name / 模型名（DeepSeek 必须是 deepseek-flash 或 deepseek-v4-pro）。"
            )
        return ids

    # ---------------------------------------------------------------- cassette 指纹
    def cassette_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        max_tokens: int = 512,
        temperature: float | None = None,
        seed: int | None = None,
        thinking: bool = False,
    ) -> dict[str, Any]:
        """cassette 录制/回放用的**规范化请求指纹载荷**。

        录制与回放必须用同一个构造器，否则两边算出的 hash 不一致（审计发现的同类问题）。
        """
        return {
            "model": self.backend.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed if seed is not None else self.seed,
            "thinking": bool(thinking and self.backend.supports_thinking),
        }

    # ---------------------------------------------------------------- 主调用
    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        response_format: dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        seed: int | None = None,
        thinking: bool = False,
        reasoning_effort: str = "high",
        tag: str = "",
        strict_tools: bool = False,
    ) -> LLMResponse:
        # 熔断
        if time.monotonic() < self._open_until:
            raise CircuitOpenError(
                f"熔断中（连续 {self._consecutive_failures} 次可重试失败），"
                f"{self._open_until - time.monotonic():.0f}s 后半开探测"
            )

        degrade_level = 0
        if self.budget.should_warn():
            degrade_level = 1
            max_tokens = min(max_tokens, self.backend.warn_max_tokens)

        kwargs: dict[str, Any] = {
            "model": self.backend.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            kwargs["tools"] = tools
            if strict_tools and self.backend.supports_strict_tools:
                kwargs["tools"] = [_with_strict(t) for t in tools]
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format

        if thinking and self.backend.supports_thinking:
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            kwargs["reasoning_effort"] = reasoning_effort
            # thinking 模式下 temperature 被忽略（官方文档），干脆不传
        else:
            if temperature is not None:
                kwargs["temperature"] = temperature
            if self.backend.is_deepseek:
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        use_seed = seed if seed is not None else self.seed
        if use_seed is not None:
            kwargs["seed"] = use_seed

        if strict_tools and self.backend.strict_base_url:
            # strict 需要 beta base_url；用独立 client 避免影响普通调用
            client = AsyncOpenAI(
                api_key=self._client.api_key,
                base_url=self.backend.strict_base_url,
                timeout=self.backend.read_timeout,
                max_retries=0,
            )
        else:
            client = self._client

        span = self.trace.llm_span(
            model=self.backend.model, parent_span_id=self.parent_span_id, role=self.role
        )
        span.set_attributes(
            **{
                "gen_ai.provider.name": self.backend.provider,
                "server.address": self.backend.server_address,
                "server.port": self.backend.server_port,
                "miniagent.tag": tag,
                "miniagent.degrade_level": degrade_level,
                "miniagent.thinking": bool(thinking and self.backend.supports_thinking),
                "miniagent.strict_tools": bool(strict_tools),
                "miniagent.seed": use_seed,
            }
        )
        req_ref = self.trace.write_content(json.dumps(kwargs, ensure_ascii=False, default=str))
        span.set_refs(input_ref=req_ref)
        span.set_input_preview(json.dumps(messages, ensure_ascii=False)[:300])

        payload_for_cassette = self.cassette_payload(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=use_seed,
            thinking=thinking,
        )

        started = time.monotonic()
        last_exc: Exception | None = None
        for attempt in range(self.MAX_ATTEMPTS):
            if self.cassette is not None and self.cassette.replay_mode:
                raw = self.cassette.lookup(payload_for_cassette)
                return self._build_response(raw, span, started, attempt, from_cassette=True)

            try:
                if self._bucket is not None:
                    await self._bucket.acquire()
                async with self._sem:
                    resp = await client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if status in self.NON_RETRYABLE_STATUS or _is_client_bug(exc):
                    # 400 视为 harness bug：不重试、立刻暴露，并把请求体留在 trace
                    span.set_error(f"http_{status or 'client'}", str(exc)[:400])
                    self.trace.end_span(span, status="error")
                    raise LLMError(
                        f"不可重试的 LLM 失败（status={status}）：{exc}\n"
                        f"请求体已写入 trace span {span.span_id}；400 通常是 schema/工具配对/模型名错误。"
                    ) from exc
                if status is not None and status not in self.RETRYABLE_STATUS:
                    span.set_error(f"http_{status}", str(exc)[:400])
                    self.trace.end_span(span, status="error")
                    raise LLMError(f"LLM 失败（status={status}）：{exc}") from exc
                self.n_retries += 1
                span.set_attributes(**{"miniagent.retry_attempt": attempt + 1})
                if attempt == self.MAX_ATTEMPTS - 1:
                    break
                await asyncio.sleep((2**attempt) + random.random())
                continue

            self._consecutive_failures = 0
            raw = resp.model_dump()
            if self.cassette is not None:
                self.cassette.record(payload_for_cassette, raw)
            return self._build_response(raw, span, started, attempt)

        # 重试耗尽 → 计入熔断
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.CB_THRESHOLD:
            self._open_until = time.monotonic() + self.CB_OPEN_SECONDS
            self.n_circuit_opens += 1
        span.set_error(type(last_exc).__name__ if last_exc else "unknown", str(last_exc)[:400])
        self.trace.end_span(span, status="error")
        raise LLMError(f"重试 {self.MAX_ATTEMPTS} 次后仍失败：{last_exc}") from last_exc

    # ---------------------------------------------------------------- 构造响应
    def _build_response(
        self,
        raw: dict[str, Any],
        span: Any,
        started: float,
        attempt: int,
        *,
        from_cassette: bool = False,
    ) -> LLMResponse:
        latency_ms = int((time.monotonic() - started) * 1000)
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage_raw = raw.get("usage") or {}

        prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
        completion_tokens = int(usage_raw.get("completion_tokens") or 0)
        cached = int(usage_raw.get("prompt_cache_hit_tokens") or 0)
        if not cached:
            details = usage_raw.get("prompt_tokens_details") or {}
            cached = int(details.get("cached_tokens") or 0)

        cost = 0.0
        if self.backend.price:
            p = self.backend.price
            cost = (
                max(0, prompt_tokens - cached) * p.get("input_miss", 0.0)
                + cached * p.get("input_hit", 0.0)
                + completion_tokens * p.get("output", 0.0)
            ) / 1_000_000

        tool_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments") or ""
            parsed: dict[str, Any] | None = None
            parse_error: str | None = None
            try:
                parsed = json.loads(args_raw) if args_raw else {}
                if not isinstance(parsed, dict):
                    parse_error = f"arguments 不是 JSON 对象：{type(parsed).__name__}"
                    parsed = None
            except Exception as exc:  # noqa: BLE001
                parse_error = f"{type(exc).__name__}: {exc}"
            tool_calls.append(
                ToolCall(
                    id=str(tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments_raw=str(args_raw),
                    arguments=parsed,
                    parse_error=parse_error,
                )
            )

        content = msg.get("content")
        reasoning = msg.get("reasoning_content")
        # ``reasoning_content`` 必须**原样**回灌（DeepSeek thinking + tools 时置空会 400）。
        # 为 ``null`` 时**去掉这个键**（而不是留一个 null 回去）：否则带 tools 的下一次
        # 请求会被 ``loop.py`` 的不变量 3 判成「被置空」而整条 item 失败。
        message = dict(msg)
        if message.get("reasoning_content") is None:
            message.pop("reasoning_content", None)

        # vLLM 解析器丢弃解析不了的调用 → 必须能被发现（方案 §2.6）
        if not tool_calls and content and _looks_like_raw_tool_call(content):
            span.set_attributes(**{"miniagent.unparsed_tool_call_suspected": True})

        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached,
            cost_usd=cost,
            gpu_seconds=latency_ms / 1000.0 if self.backend.provider == "vllm" else 0.0,
        )
        self.budget.llm_calls += 1
        self.budget.add_usage(usage)
        self.n_calls += 1

        span.set_tokens(prompt_tokens, completion_tokens, cached)
        span.set_cost(cost)
        span.set_attributes(
            **{
                "gen_ai.response.model": raw.get("model") or self.backend.model,
                "gen_ai.response.id": raw.get("id"),
                "gen_ai.response.finish_reasons": [choice.get("finish_reason")],
                "miniagent.retry_attempt": attempt,
                "miniagent.from_cassette": from_cassette,
                "miniagent.utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        out_ref = self.trace.write_content(json.dumps(raw, ensure_ascii=False, default=str))
        span.set_refs(output_ref=out_ref)
        span.set_output_preview(str(content or "")[:300])
        self.trace.end_span(span, status="ok")

        return LLMResponse(
            message=message,
            content=content,
            reasoning=reasoning,
            tool_calls=tuple(tool_calls),
            finish_reason=str(choice.get("finish_reason") or ""),
            usage=usage,
            latency_ms=latency_ms,
            model=str(raw.get("model") or self.backend.model),
            response_id=raw.get("id"),
            retries=attempt,
        )

    async def aclose(self) -> None:
        await self._client.close()


def _with_strict(tool: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(tool))
    fn = out.get("function")
    if isinstance(fn, dict):
        fn["strict"] = True
    return out


def _is_client_bug(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        k in text
        for k in (
            "invalid_request",
            "tool_call_id",
            "messages must",
            "missing required",
            "authentication",
            "permission",
        )
    )


def _looks_like_raw_tool_call(content: str) -> bool:
    lowered = content.lower()
    return (
        "<tool_call>" in lowered
        or ("\"name\"" in lowered and "\"arguments\"" in lowered)
        or ("function_call" in lowered and "{" in lowered)
    )
