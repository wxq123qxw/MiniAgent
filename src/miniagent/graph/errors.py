"""StateGraph 的异常类型（方案 §7.7）。

- ``Interrupt``：节点主动抛出，图以 ``status="interrupted"`` 结束；
- ``GraphError`` / ``GraphCompileError``：图本身的错误（编译期或运行期）。
"""
from __future__ import annotations

from typing import Any


class GraphError(Exception):
    """图运行时错误（节点返回非法增量、路由非法、死锁等）。"""


class GraphCompileError(GraphError):
    """编译期静态校验失败（入口缺失、不可达节点、path_map 越界、并行写冲突等）。"""


class GraphTimeoutError(GraphError):
    """节点超时（``add_node(..., timeout=...)``）。"""


class Interrupt(Exception):
    """节点请求人工介入：``raise Interrupt(payload)``。

    图会回滚当前 super-step 的全部状态更新并返回
    ``GraphResult(status="interrupted", payload=...)``；``resume(run_id, value)``
    会从**该节点的第一行**重跑，因此中断前的副作用必须幂等（与 LangGraph 一致）。
    """

    def __init__(self, payload: Any = None) -> None:
        super().__init__("graph interrupted")
        self.payload = payload
