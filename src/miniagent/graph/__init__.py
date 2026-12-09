"""自研最小 StateGraph（方案 §7.7）。

公开 API：

* ``END``：终止标记（条件边 router 的合法返回值，且必须是 path_map 的键）；
* ``GraphResult``：一次运行的结果；
* ``StateGraph``：图构造器（``add_node`` / ``add_edge`` / ``add_conditional_edges`` /
  ``add_parallel`` / ``add_reducer`` / ``set_entry_point`` / ``compile``）；
* ``CompiledGraph``：可运行对象（``run`` / ``resume`` / ``arun`` / ``aresume``）；
* ``Interrupt``：节点用于请求人工介入的异常。

依赖方向：本包只依赖标准库。
"""
from __future__ import annotations

from .errors import GraphCompileError, GraphError, GraphTimeoutError, Interrupt
from .graph import END, CompiledGraph, GraphResult, StateGraph

__all__ = [
    "END",
    "CompiledGraph",
    "GraphCompileError",
    "GraphError",
    "GraphResult",
    "GraphTimeoutError",
    "Interrupt",
    "StateGraph",
]
