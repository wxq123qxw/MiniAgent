"""当前 span 的上下文（ContextVar）：把「谁在调用」传给更内层的 span。

**为什么需要它**：Supervisor 的图节点（``invoke_workflow {node}``）与它内部跑的
AgentLoop（``invoke_agent {role}``）之间**没有参数能传 span id**——LangGraph 的节点
签名是固定的（``state -> state``），而 AgentLoop 是节点里被 await 的对象。
于是用 ContextVar 传递「当前节点 span id」：AgentLoop 建 agent span 时优先用它做
parent，拿不到时才退回显式传入的 parent（A1 路径就是显式传入 item 根 span）。

**并发安全**：ContextVar 按 asyncio task 隔离。运行器里每条 item 都是
``asyncio.gather`` 里的独立 task（``run_agent.run_experiment``），
因此 16 条 item 并发写同一个 ``spans.jsonl`` 时**不会互相串 parent**：
每条 item 的「当前 span」只在自己的 task 里可见。

**依赖方向**：本模块只依赖标准库（不 import miniagent 其它包）。
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Iterator

#: 当前「正在执行」的 span id（``None`` 表示没有）。
CURRENT_SPAN: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "miniagent_current_span", default=None
)


def current_span() -> str | None:
    """当前 task 内的 span id（没有则 ``None``）。"""
    return CURRENT_SPAN.get()


@contextmanager
def use_span(span_id: str | None) -> Iterator[None]:
    """把 ``span_id`` 设为「当前 span」，退出时恢复原值（异常安全）。"""
    token = CURRENT_SPAN.set(span_id)
    try:
        yield
    finally:
        CURRENT_SPAN.reset(token)
