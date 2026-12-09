"""LLM 接入层。

S0 阶段只有 `minimal.py`（B0/B1 基线用的最小 OpenAI 兼容客户端：重试 + usage + seed +
thinking 开关）。S1 会在此目录补齐完整的 `LLMClient`（熔断、预算降级、trace span、
消息不变量校验），届时基线运行器切换到 LLMClient，`minimal.py` 只保留为最小可用实现。
"""

from __future__ import annotations
