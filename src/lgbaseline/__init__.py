"""LangGraph 1.2.25 对照基线（LG1 = ``langchain.agents.create_agent``，LG2 = 自建 ``StateGraph``）。

与 MiniAgent 共用同一份 harness 契约、同一批工具实现、同一套 span schema。

- ``base``：共享适配层——system prompt 字节、**模型侧** tools 数组（必须与 MiniAgent 逐字节相同）、
  **执行侧**工具对象、固定错误回灌模板。LG1 / LG2 都必须走它，否则对照不成立。
- ``lg1`` / ``lg2``：两个实现（§8.2）。

**禁止**使用 ``create_deep_agent``（预装摘要/记忆/子 agent，会污染对照）。
本包**不得** import ``miniagent.eval``（金标隔离）。
"""

from __future__ import annotations

__all__ = ["base"]
