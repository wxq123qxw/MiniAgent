"""最小 OpenAI 兼容异步聊天客户端（S0 阶段供 B0/B1 基线使用）。

为什么单独写一个而不是直接用 P1 的 `infer.VLLMClient`：
- P1 的客户端**从不读 `usage`**（方案 §2.1 缺口 #1），而 P2 的每个指标都要 token 记账；
- P1 的客户端不传 `seed`，主轨无法做 3 seed 复现；
- P1 的客户端只支持本地 vLLM，没有 DeepSeek 的 `thinking` 开关与 `reasoning_content` 保留。

S1 的完整 `LLMClient` 会取代它（补熔断、预算降级、trace span、消息不变量）。
本模块刻意保持极小：只做「发请求 → 重试 → 记账 → 返回文本」。

已验证（openai 3.66.0）：`ChatCompletionMessage` 与 `CompletionUsage` 的 pydantic
`extra="allow"`，因此 DeepSeek 的 `reasoning_content` 与
`prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` 都能通过属性读到，
也会出现在 `model_dump()` 里——这是「原样回灌完整 assistant 消息」的前提。
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI


@dataclass
class CallUsage:
    """一次调用的用量。cached 单列，不与 prompt_tokens 相加（方案 §20.1）。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    retries: int = 0
    model: str = ""
    response_id: str | None = None
    finish_reason: str = ""
    reasoning: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "retries": self.retries,
            "model": self.model,
            "response_id": self.response_id,
            "finish_reason": self.finish_reason,
        }


@dataclass
class ChatResult:
    text: str
    usage: CallUsage
    message: dict[str, Any] = field(default_factory=dict)  # 完整 assistant 消息（可原样回灌）


class MinimalChat:
    """OpenAI 兼容 `/v1/chat/completions` 的最小异步封装。

    重试策略与方案 §7.3 一致：3 次、指数退避 + 抖动；429/5xx/超时/连接错误可重试；
    400/401/403 **不重试**（400 属 harness bug，必须立刻暴露）。
    """

    RETRYABLE = ("429", "500", "502", "503", "504", "timeout", "connection", "apiconnection")

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        concurrency: int = 16,
        timeout: float = 120.0,
        retries: int = 3,
        thinking: bool = False,
        reasoning_effort: str = "high",
        seed: int | None = None,
        price: dict[str, float] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.price = price or {}
        self.retries = retries
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=self.base_url, timeout=timeout, max_retries=0
        )
        self._sem = asyncio.Semaphore(concurrency)

    # ---------------------------------------------------------------- 启动自检
    async def assert_model_available(self) -> list[str]:
        """断言目标模型在服务端列表里（方案 §7.3：避免静默走错模型）。"""
        resp = await self._client.models.list()
        ids = [m.id for m in resp.data]
        if self.model not in ids:
            raise RuntimeError(
                f"模型 {self.model!r} 不在 {self.base_url} 的列表里：{ids}。"
                "请核对 served-model-name / 模型名（DeepSeek 必须是 deepseek-flash 或 deepseek-v4-pro）。"
            )
        return ids

    # ---------------------------------------------------------------- 单次调用
    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = 0.2,
        max_tokens: int = 520,
        seed: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        # thinking 开启时 DeepSeek 会忽略 temperature（官方文档），此时干脆不传，避免误导日志
        if self.thinking:
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            kwargs["reasoning_effort"] = self.reasoning_effort
        else:
            if temperature is not None:
                kwargs["temperature"] = temperature
            # DeepSeek 默认开 thinking；显式关掉才能让 temperature 生效并保证可比性
            if "deepseek" in self.base_url:
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        use_seed = seed if seed is not None else self.seed
        if use_seed is not None:
            kwargs["seed"] = use_seed

        last_err: Exception | None = None
        for attempt in range(self.retries):
            started = time.monotonic()
            try:
                async with self._sem:
                    resp = await self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                text = f"{type(exc).__name__}: {exc}".lower()
                if any(k in text for k in ("400", "401", "403", "invalid_request", "authentication")):
                    raise
                if attempt == self.retries - 1:
                    raise
                await asyncio.sleep((2**attempt) + random.random())
                continue

            latency_ms = int((time.monotonic() - started) * 1000)
            choice = resp.choices[0]
            msg = choice.message
            usage = resp.usage
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            cached = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
            if not cached:
                details = getattr(usage, "prompt_tokens_details", None)
                cached = getattr(details, "cached_tokens", 0) or 0 if details else 0
            cost = 0.0
            if self.price:
                cost = (
                    (prompt_tokens - cached) * self.price.get("input_miss", 0.0)
                    + cached * self.price.get("input_hit", 0.0)
                    + completion_tokens * self.price.get("output", 0.0)
                ) / 1_000_000
            return ChatResult(
                text=msg.content or "",
                usage=CallUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached,
                    cost_usd=cost,
                    latency_ms=latency_ms,
                    retries=attempt,
                    model=getattr(resp, "model", self.model) or self.model,
                    response_id=getattr(resp, "id", None),
                    finish_reason=getattr(choice, "finish_reason", "") or "",
                    reasoning=getattr(msg, "reasoning_content", None),
                ),
                message=msg.model_dump(exclude_none=True),
            )
        raise RuntimeError(f"重试耗尽：{last_err}")

    async def aclose(self) -> None:
        await self._client.close()


def deepseek_price(model: str) -> dict[str, float]:
    """DeepSeek 峰时价（美元/1M token）。方案 §7.3：默认一律按峰时价保守计价。"""
    if model == "deepseek-v4-pro":
        return {"input_miss": 1.32, "input_hit": 0.044, "output": 3.96}
    if model == "deepseek-flash":
        return {"input_miss": 0.30, "input_hit": 0.006, "output": 1.20}
    return {}
