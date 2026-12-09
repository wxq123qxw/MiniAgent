"""自研最小 StateGraph（方案 §7.7）。

与 LangGraph 对齐的部分：

* 节点返回 dict，作为**本步增量**合并进 state；
* super-step 事务语义：一步内任一节点抛错 → 该步全部状态更新丢弃，
  图以 ``status="error"`` 结束（方案 §7.12「图 / 节点抛错」行）；
* 全局 ``max_steps``（默认 = 4 × 节点数）与单节点 ``max_visits``，
  超限以 ``status="max_steps"`` 结束；
* 并行分支按**节点名字典序**顺序执行（确定性，async 下同样是顺序 await，不并发）；
* join 节点等待全部分支完成；
* ``interrupt()`` → ``GraphResult(status="interrupted", payload=...)``，
  ``resume(run_id, value)`` / ``aresume(run_id, value)`` 从中断节点**第一行**重跑
  （因此中断前的副作用必须幂等）；
* 可选 state 快照 ``<root>/<run_id>/states/<step>.json``。

同步与异步：节点函数既可以是 ``def fn(state) -> dict``，也可以是
``async def fn(state) -> dict``。异步图请用 ``arun`` / ``aresume``
（在 supervisor 自己的事件循环里跑，避免 ``LLMClient`` 内部
``asyncio.Semaphore`` 绑定到别的 loop）；同步的 ``run`` / ``resume``
保留，内部用 ``asyncio.run`` 驱动，方便单测。

依赖方向：本模块只依赖标准库，不 import 任何其它 ``miniagent.*`` 子包
（方案 §7.1 的依赖图里 graph 只允许向下依赖）。
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from .errors import GraphCompileError, GraphError, GraphTimeoutError, Interrupt

__all__ = [
    "END",
    "CompiledGraph",
    "GraphResult",
    "Interrupt",
    "StateGraph",
]

#: 终止标记。既是条件边 ``router`` 的合法返回值，也必须是 ``path_map`` 的键。
END = "__end__"

Status = Literal["completed", "interrupted", "error", "max_steps"]

#: reducer 签名：``reducer(old_value, new_value) -> merged_value``
Reducer = Callable[[Any, Any], Any]


@dataclass
class GraphResult:
    """一次图运行的结果。"""

    status: Status
    state: dict = field(default_factory=dict)
    payload: Any | None = None
    steps: int = 0
    error: str | None = None
    run_id: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "completed"


@dataclass
class _Node:
    name: str
    fn: Callable[[dict], Any]
    retry: int = 0
    timeout: float | None = None
    max_visits: int | None = None
    writes: tuple[str, ...] | None = None


@dataclass
class _Conditional:
    src: str
    router: Callable[[dict], str]
    path_map: dict[str, str]


@dataclass
class _Runtime:
    """一次运行的全部可变状态（用于 interrupt → resume 往返）。"""

    state: dict
    entry: str
    steps: int = 0
    exec_count: dict[str, int] = field(default_factory=dict)
    fired: dict[str, int] = field(default_factory=dict)
    consumed: dict[str, int] = field(default_factory=dict)
    resolved: dict[tuple[str, str], int] = field(default_factory=dict)
    pending_batch: list[str] = field(default_factory=list)
    resume_value: Any = None
    interrupted_node: str | None = None


class StateGraph:
    """最小可用的状态图构造器。"""

    def __init__(
        self,
        state_schema: type | None = None,
        entry: str | None = None,
        *,
        max_steps: int | None = None,
    ) -> None:
        self.state_schema = state_schema
        self._entry = entry
        self._nodes: dict[str, _Node] = {}
        self._edges: dict[str, list[str]] = {}
        self._conditionals: dict[str, _Conditional] = {}
        self._reducers: dict[str, Reducer] = {}
        self._max_steps = max_steps

    # ------------------------------------------------------------------ 构建
    def add_node(
        self,
        name: str,
        fn: Callable[[dict], Any],
        *,
        retry: int = 0,
        timeout: float | None = None,
        max_visits: int | None = None,
        writes: tuple[str, ...] | None = None,
    ) -> "StateGraph":
        """注册节点。``fn(state) -> dict``（同步或 async）返回本步要合并进 state 的增量。"""
        if name in self._nodes:
            raise GraphCompileError(f"节点 {name!r} 重复定义")
        if not callable(fn):
            raise GraphCompileError(f"节点 {name!r} 的 fn 不可调用")
        self._nodes[name] = _Node(
            name,
            fn,
            retry=retry,
            timeout=timeout,
            max_visits=max_visits,
            writes=tuple(writes) if writes is not None else None,
        )
        self._edges.setdefault(name, [])
        return self

    def add_edge(self, a: str, b: str) -> "StateGraph":
        """静态边。同一源节点可以有多条边（= 并行分支 fan-out）。"""
        self._edges.setdefault(a, [])
        if b not in self._edges[a]:
            self._edges[a].append(b)
        return self

    def add_conditional_edges(
        self, src: str, router: Callable[[dict], str], path_map: dict[str, str]
    ) -> "StateGraph":
        """条件边。

        ``router(state)`` 的返回值必须是 ``path_map`` 的键；``path_map`` 必须包含
        ``END`` 键（router 可能返回 ``END`` 表示结束），缺覆盖在 **compile 期** 报错。
        """
        if src in self._conditionals:
            raise GraphCompileError(f"节点 {src!r} 已定义条件边")
        if not callable(router):
            raise GraphCompileError("router 必须可调用")
        self._conditionals[src] = _Conditional(src, router, dict(path_map))
        return self

    def add_parallel(self, a: str, branches: list[str], join: str) -> "StateGraph":
        """fan-out + join：``a`` 的分支全部完成后 ``join`` 才可运行。"""
        for b in branches:
            self.add_edge(a, b)
            self.add_edge(b, join)
        return self

    def add_reducer(self, key: str, reducer: Reducer) -> "StateGraph":
        """声明某 state 字段的合并语义（并行分支写同一字段时必须声明）。"""
        self._reducers[key] = reducer
        return self

    def set_entry_point(self, name: str) -> "StateGraph":
        self._entry = name
        return self

    def set_max_steps(self, max_steps: int | None) -> "StateGraph":
        self._max_steps = max_steps
        return self

    # ------------------------------------------------------------------ 编译
    def compile(self, *, snapshot_root: str | os.PathLike[str] | None = None) -> "CompiledGraph":
        """静态校验 + 返回可运行对象。"""
        if not self._nodes:
            raise GraphCompileError("图中没有任何节点")
        entry = self._entry
        if entry is None:
            raise GraphCompileError("未设置入口节点（set_entry_point）")
        if entry not in self._nodes:
            raise GraphCompileError(f"入口节点 {entry!r} 不存在")

        for cond in self._conditionals.values():
            if cond.src not in self._nodes:
                raise GraphCompileError(f"条件边源节点 {cond.src!r} 不存在")
            if self._edges.get(cond.src):
                raise GraphCompileError(f"节点 {cond.src!r} 同时有静态边和条件边，语义歧义")
            if not cond.path_map:
                raise GraphCompileError(f"节点 {cond.src!r} 的 path_map 为空")
            if END not in cond.path_map:
                raise GraphCompileError(
                    f"节点 {cond.src!r} 的 path_map 缺少 {END!r} 键；"
                    "router 可能返回 END 表示结束，必须显式覆盖"
                )
            for key, target in cond.path_map.items():
                if target != END and target not in self._nodes:
                    raise GraphCompileError(
                        f"节点 {cond.src!r} 的 path_map[{key!r}] 指向不存在的节点 {target!r}"
                    )

        for src, targets in self._edges.items():
            if src not in self._nodes:
                raise GraphCompileError(f"边的源节点 {src!r} 不存在")
            for t in targets:
                if t != END and t not in self._nodes:
                    raise GraphCompileError(f"边 {src!r} -> {t!r} 指向不存在的节点")

        # 可达性：不可达节点在编译期报错（避免「静默走错分支」）。
        reachable = self._reachable(entry)
        unreachable = sorted(set(self._nodes) - reachable)
        if unreachable:
            raise GraphCompileError(f"以下节点从入口不可达: {unreachable}")

        # 并行分支写同一字段必须声明 reducer，否则编译期报错。
        self._check_parallel_writes()

        max_steps = self._max_steps if self._max_steps is not None else 4 * len(self._nodes)
        if max_steps <= 0:
            raise GraphCompileError("max_steps 必须为正整数")

        return _Compiled(
            nodes=dict(self._nodes),
            edges={k: list(v) for k, v in self._edges.items()},
            conditionals=dict(self._conditionals),
            entry=entry,
            max_steps=max_steps,
            reducers=dict(self._reducers),
            snapshot_root=Path(snapshot_root) if snapshot_root is not None else None,
        )

    # ------------------------------------------------------------------ 内部
    def _reachable(self, entry: str) -> set[str]:
        seen = {entry}
        stack = [entry]
        while stack:
            cur = stack.pop()
            targets = list(self._edges.get(cur, []))
            cond = self._conditionals.get(cur)
            if cond is not None:
                targets += list(cond.path_map.values())
            for t in targets:
                if t == END or t in seen:
                    continue
                seen.add(t)
                stack.append(t)
        return seen

    def _check_parallel_writes(self) -> None:
        """fan-out 的分支若声明写同一字段且无 reducer → 编译期报错。"""
        for src, targets in self._edges.items():
            if len(targets) < 2:
                continue
            writers = [t for t in targets if t in self._nodes]
            for i, a in enumerate(writers):
                for b in writers[i + 1 :]:
                    wa = self._nodes[a].writes or ()
                    wb = self._nodes[b].writes or ()
                    for key in set(wa) & set(wb):
                        if key not in self._reducers:
                            raise GraphCompileError(
                                f"并行分支 {a!r} 与 {b!r} 同时写字段 {key!r}，"
                                "必须先声明 reducer（add_reducer）"
                            )


class CompiledGraph:
    """``StateGraph.compile()`` 的返回类型（协议类，实现见 ``_Compiled``）。"""

    def run(self, initial_state: dict, *, run_id: str | None = None) -> GraphResult:  # pragma: no cover
        raise NotImplementedError

    def resume(self, run_id: str, value: Any) -> GraphResult:  # pragma: no cover
        raise NotImplementedError

    async def arun(self, initial_state: dict, *, run_id: str | None = None) -> GraphResult:  # pragma: no cover
        raise NotImplementedError

    async def aresume(self, run_id: str, value: Any) -> GraphResult:  # pragma: no cover
        raise NotImplementedError


class _Compiled(CompiledGraph):
    """``CompiledGraph`` 的实现（由 ``StateGraph.compile`` 构造）。"""

    def __init__(
        self,
        *,
        nodes: dict[str, _Node],
        edges: dict[str, list[str]],
        conditionals: dict[str, _Conditional],
        entry: str,
        max_steps: int,
        reducers: dict[str, Reducer],
        snapshot_root: Path | None,
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._conditionals = conditionals
        self._entry = entry
        self._max_steps = max_steps
        self._reducers = reducers
        self._snapshot_root = snapshot_root
        self._runs: dict[str, _Runtime] = {}

        # 反向索引：static_incoming[target] = [src]（静态边，必须全部到达）
        #            cond_incoming[target] = [src]（条件边候选，不阻塞）
        self._static_incoming: dict[str, list[str]] = {name: [] for name in nodes}
        self._cond_incoming: dict[str, list[str]] = {name: [] for name in nodes}
        for src, targets in edges.items():
            for t in targets:
                if t != END and src not in self._static_incoming[t]:
                    self._static_incoming[t].append(src)
        for cond in conditionals.values():
            for t in set(cond.path_map.values()):
                if t != END and cond.src not in self._cond_incoming[t]:
                    self._cond_incoming[t].append(cond.src)

    # -------------------------------------------------------------- 运行入口
    async def arun(self, initial_state: dict, *, run_id: str | None = None) -> GraphResult:
        """异步运行（supervisor 场景：节点内部 ``await AgentLoop.run(...)``）。"""
        rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
        rt = _Runtime(state=dict(initial_state), entry=self._entry)
        self._runs[rid] = rt
        return await self._adrive(rt, rid)

    async def aresume(self, run_id: str, value: Any) -> GraphResult:
        """异步恢复：从中断节点第一行重跑。"""
        rt = self._runs.get(run_id)
        if rt is None:
            raise GraphError(f"未知 run_id {run_id!r}，无法恢复")
        rt.resume_value = value
        # 恢复值以 state["resume_value"] 交给被中断的节点。
        rt.state["resume_value"] = value
        return await self._adrive(rt, run_id, resuming=True)

    def run(self, initial_state: dict, *, run_id: str | None = None) -> GraphResult:
        """同步运行（内部用 ``asyncio.run`` 驱动；仅适合单测 / 无 loop 场景）。"""
        return asyncio.run(self.arun(initial_state, run_id=run_id))

    def resume(self, run_id: str, value: Any) -> GraphResult:
        """同步恢复（内部用 ``asyncio.run`` 驱动）。"""
        return asyncio.run(self.aresume(run_id, value))

    # -------------------------------------------------------------- 调度
    def _ready_nodes(self, rt: _Runtime) -> list[str]:
        """本 super-step 可执行的节点。

        规则：
        * 节点已被上游「触发」（fired > consumed）；
        * 所有**静态**入边的上游都已执行过并结算（join 因此等待全部分支）；
        * 条件边的候选分支未被选中时不会被触发，因此不会执行。
        """
        ready: list[str] = []
        for name in self._nodes:
            if name == rt.entry and rt.exec_count.get(name, 0) == 0:
                ready.append(name)
                continue
            if rt.fired.get(name, 0) <= rt.consumed.get(name, 0):
                continue
            settled = True
            for src in self._static_incoming.get(name, []):
                src_exec = rt.exec_count.get(src, 0)
                if src_exec == 0:
                    settled = False
                    break
                if rt.resolved.get((src, name), 0) < src_exec:
                    settled = False
                    break
            if settled:
                ready.append(name)
        ready.sort()  # 确定性：按节点名字典序执行
        return ready

    def _fire(self, rt: _Runtime, name: str, state: dict) -> None:
        """节点执行完成后「发射」它的出边。"""
        cond = self._conditionals.get(name)
        if cond is not None:
            key = cond.router(state)
            if key not in cond.path_map:
                raise GraphError(
                    f"router 返回 {key!r}，不在 path_map 的键 {sorted(cond.path_map)} 中"
                )
            target = cond.path_map[key]
            # 所有候选分支都算「已结算」，只有被选中的分支被触发。
            for alt in set(cond.path_map.values()):
                rt.resolved[(name, alt)] = rt.resolved.get((name, alt), 0) + 1
            if target != END:
                rt.fired[target] = rt.fired.get(target, 0) + 1
            return
        for t in self._edges.get(name, []):
            rt.resolved[(name, t)] = rt.resolved.get((name, t), 0) + 1
            if t != END:
                rt.fired[t] = rt.fired.get(t, 0) + 1

    # -------------------------------------------------------------- 节点调用
    async def _call_node(self, node: _Node, state: dict) -> dict:
        result = node.fn(state)
        if inspect.isawaitable(result):
            result = await result
        if result is None:
            return {}
        if not isinstance(result, dict):
            raise GraphError(
                f"节点 {node.name!r} 必须返回 dict 增量，实际返回 {type(result).__name__}"
            )
        return result

    async def _invoke(self, node: _Node, state: dict) -> dict:
        """带 retry / timeout 的节点调用（同步与 async 节点同等待遇）。"""
        attempts = max(1, node.retry + 1)
        last_exc: BaseException | None = None
        for _ in range(attempts):
            try:
                if node.timeout is None:
                    return await self._call_node(node, state)
                if inspect.iscoroutinefunction(node.fn):
                    return await asyncio.wait_for(
                        self._call_node(node, state), timeout=node.timeout
                    )
                # 同步节点 + timeout：必须在独立线程里**跑完整个协程**（asyncio.run）。
                # 只 submit 协程对象的话，fut.result() 拿到的是「未 await 的 coroutine」，
                # 合并阶段会炸 AttributeError 并穿透图（违反 §7.12「节点抛错 → 图以 error 结束」）。
                pool = ThreadPoolExecutor(max_workers=1)
                try:
                    fut = pool.submit(asyncio.run, self._call_node(node, state))
                    try:
                        return fut.result(timeout=node.timeout)
                    except FutureTimeout as exc:
                        raise GraphTimeoutError(
                            f"节点 {node.name!r} 超时（>{node.timeout}s）"
                        ) from exc
                finally:
                    pool.shutdown(wait=False)
            except Interrupt:
                raise
            except Exception as exc:  # noqa: BLE001 - 统一转成 error 结果
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    # -------------------------------------------------------------- 主循环
    async def _adrive(self, rt: _Runtime, run_id: str, *, resuming: bool = False) -> GraphResult:
        while True:
            if resuming and rt.pending_batch:
                batch = list(rt.pending_batch)
                rt.pending_batch = []
                resuming = False
            else:
                batch = self._ready_nodes(rt)

            if not batch:
                if self._outstanding(rt):
                    return GraphResult(
                        status="error",
                        state=dict(rt.state),
                        steps=rt.steps,
                        error=(
                            "图无法继续：仍有待执行节点但没有可执行节点"
                            "（join 死锁或条件分支未覆盖）"
                        ),
                        run_id=run_id,
                    )
                return GraphResult(
                    status="completed",
                    state=dict(rt.state),
                    steps=rt.steps,
                    run_id=run_id,
                )

            if rt.steps >= self._max_steps:
                return GraphResult(
                    status="max_steps",
                    state=dict(rt.state),
                    steps=rt.steps,
                    error=f"超出全局 max_steps={self._max_steps}",
                    run_id=run_id,
                )

            for name in batch:
                limit = self._nodes[name].max_visits
                if limit is not None and rt.exec_count.get(name, 0) >= limit:
                    return GraphResult(
                        status="max_steps",
                        state=dict(rt.state),
                        steps=rt.steps,
                        error=f"节点 {name!r} 超过 max_visits={limit}",
                        run_id=run_id,
                    )

            before = copy.deepcopy(rt.state)
            deltas: list[tuple[str, dict]] = []
            try:
                for name in batch:
                    node = self._nodes[name]
                    delta = await self._invoke(node, rt.state)
                    rt.exec_count[name] = rt.exec_count.get(name, 0) + 1
                    deltas.append((name, delta))
            except Interrupt as exc:
                # 中断不是失败：已完成的兄弟节点增量照常提交（与 LangGraph 一致），
                # 中断节点及其之后的节点在 resume 时重跑（从该节点第一行）。
                for _, done_delta in deltas:
                    for k, v in done_delta.items():
                        rt.state[k] = copy.deepcopy(v)
                index = batch.index(name)
                rt.pending_batch = list(batch[index:])
                rt.interrupted_node = name
                rt.resume_value = exc.payload
                return GraphResult(
                    status="interrupted",
                    state=dict(rt.state),
                    payload=exc.payload,
                    steps=rt.steps,
                    error=None,
                    run_id=run_id,
                )
            except Exception as exc:  # noqa: BLE001
                # super-step 事务回滚：整步状态更新丢弃。
                rt.state = before
                return GraphResult(
                    status="error",
                    state=dict(rt.state),
                    steps=rt.steps,
                    error=f"{type(exc).__name__}: {exc}",
                    run_id=run_id,
                )

            # 合并本步增量。合并失败（reducer 抛错、delta 不是 dict 等）同样按 super-step 回滚 +
            # 以 error 结束，**不能穿透 arun/run**（§7.12「节点抛错 → 图以 error 结束」）。
            try:
                for name, delta in deltas:
                    self._merge(rt.state, name, delta)
            except Exception as exc:  # noqa: BLE001
                rt.state = before
                return GraphResult(
                    status="error",
                    state=dict(rt.state),
                    steps=rt.steps,
                    error=f"{type(exc).__name__}: {exc}",
                    run_id=run_id,
                )

            # 发射出边
            try:
                for name in batch:
                    self._fire(rt, name, rt.state)
                    rt.consumed[name] = rt.fired.get(name, 0)
            except Exception as exc:  # noqa: BLE001
                # 出边结算失败（如 router 返回未覆盖的键）→ 本步同样回滚
                rt.state = before
                return GraphResult(
                    status="error",
                    state=dict(rt.state),
                    steps=rt.steps,
                    error=f"{type(exc).__name__}: {exc}",
                    run_id=run_id,
                )

            rt.steps += 1
            self._write_snapshot(run_id, rt)

    # -------------------------------------------------------------- 合并
    def _merge(self, state: dict, name: str, delta: dict) -> None:
        for k, v in delta.items():
            reducer = self._reducers.get(k)
            if reducer is not None and k in state:
                state[k] = reducer(state[k], copy.deepcopy(v))
            else:
                state[k] = copy.deepcopy(v)

    def _outstanding(self, rt: _Runtime) -> bool:
        """是否还有「已触发但未消费」的节点（用于区分完成与死锁）。"""
        for name in self._nodes:
            if rt.fired.get(name, 0) > rt.consumed.get(name, 0):
                return True
        return False

    # -------------------------------------------------------------- 快照
    def _write_snapshot(self, run_id: str, rt: _Runtime) -> None:
        if self._snapshot_root is None:
            return
        path = self._snapshot_root / run_id / "states" / f"{rt.steps}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(rt.state, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except OSError:
            # 快照是可选能力，写失败不得影响主流程
            pass
