"""S2 StateGraph 单测（方案 §7.7 / §7.12）。

覆盖：节点/边/条件边、super-step 事务回滚、max_steps、max_visits、
并行分支字典序确定性、join 等待全部分支、interrupt → resume 往返、
async 节点、router 返回 END、path_map 缺 END 的编译期报错。
"""
from __future__ import annotations

import asyncio
import json

import pytest

from miniagent.graph import END, GraphCompileError, GraphResult, Interrupt, StateGraph


# ---------------------------------------------------------------- 基础结构
def test_linear_graph_merges_deltas():
    g = StateGraph()
    g.add_node("a", lambda s: {"x": 1})
    g.add_node("b", lambda s: {"y": s["x"] + 1})
    g.add_edge("a", "b")
    g.set_entry_point("a")

    res = g.compile().run({})
    assert res.status == "completed"
    assert res.state == {"x": 1, "y": 2}
    assert res.steps == 2
    assert res.error is None
    assert res.payload is None


def test_graph_result_shape():
    g = StateGraph()
    g.add_node("a", lambda s: {})
    g.set_entry_point("a")
    res = g.compile().run({}, run_id="r1")
    assert isinstance(res, GraphResult)
    assert res.run_id == "r1"
    assert res.status == "completed"


def test_conditional_edge_routes():
    g = StateGraph()
    g.add_node("start", lambda s: {"n": s["n"]})
    g.add_node("left", lambda s: {"side": "L"})
    g.add_node("right", lambda s: {"side": "R"})
    g.add_conditional_edges("start", lambda s: "go_left" if s["n"] > 0 else "go_right",
                            {"go_left": "left", "go_right": "right", END: END})
    g.add_edge("left", "right")
    g.set_entry_point("start")

    res = g.compile().run({"n": 1})
    assert res.status == "completed"
    assert res.state["side"] == "R"  # left 先跑，随后 right 覆盖


def test_router_returning_end_finishes():
    g = StateGraph()
    g.add_node("start", lambda s: {"seen": True})
    g.add_conditional_edges("start", lambda s: END, {END: END})
    g.set_entry_point("start")

    res = g.compile().run({})
    assert res.status == "completed"
    assert res.state["seen"] is True
    assert res.steps == 1


def test_path_map_missing_end_fails_at_compile_time():
    g = StateGraph()
    g.add_node("start", lambda s: {})
    g.add_node("nxt", lambda s: {})
    g.add_conditional_edges("start", lambda s: END, {"go": "nxt"})
    g.set_entry_point("start")

    with pytest.raises(GraphCompileError) as ei:
        g.compile()
    assert END in str(ei.value)


def test_unknown_router_key_is_runtime_error():
    g = StateGraph()
    g.add_node("start", lambda s: {})
    g.add_conditional_edges("start", lambda s: "missing", {"go": "start", END: END})
    g.set_entry_point("start")

    res = g.compile().run({})
    assert res.status == "error"
    assert "missing" in (res.error or "")


def test_compile_rejects_unreachable_node():
    g = StateGraph()
    g.add_node("a", lambda s: {})
    g.add_node("b", lambda s: {})
    g.set_entry_point("a")
    with pytest.raises(GraphCompileError):
        g.compile()


def test_compile_rejects_bad_path_map_target():
    g = StateGraph()
    g.add_node("a", lambda s: {})
    g.add_conditional_edges("a", lambda s: "x", {"x": "nope", END: END})
    g.set_entry_point("a")
    with pytest.raises(GraphCompileError):
        g.compile()


# ---------------------------------------------------------------- 事务语义
def test_node_error_rolls_back_whole_superstep():
    g = StateGraph()
    g.add_node("start", lambda s: {"kept": 1})
    g.add_node("bad", lambda s: (_ for _ in ()).throw(RuntimeError("boom")))
    g.add_edge("start", "bad")
    g.set_entry_point("start")

    res = g.compile().run({})
    assert res.status == "error"
    assert "boom" in (res.error or "")
    # 回滚是**按 super-step** 的：失败步的更新整体丢弃，先前成功步的增量保留
    assert res.state == {"kept": 1}


def test_superstep_rollback_discards_sibling_updates():
    """同一 super-step 内，一个节点失败 → 兄弟节点的增量也一起丢弃。"""
    order = []

    def ok_node(state):
        order.append("ok")
        return {"from_ok": True}

    def bad_node(state):
        order.append("bad")
        raise ValueError("nope")

    g = StateGraph()
    g.add_node("start", lambda s: {"seed": 1})
    g.add_node("a_ok", ok_node)
    g.add_node("b_bad", bad_node)
    g.add_edge("start", "a_ok")
    g.add_edge("start", "b_bad")
    g.set_entry_point("start")

    res = g.compile().run({})
    assert res.status == "error"
    assert order == ["ok", "bad"]  # 字典序
    # start 的增量在第 1 步已提交；失败步（第 2 步）里兄弟节点的增量被一起丢弃
    assert res.state == {"seed": 1}


def test_node_retry_reruns_and_succeeds():
    calls = {"n": 0}

    def flaky(state):
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("transient")
        return {"ok": calls["n"]}

    g = StateGraph()
    g.add_node("a", flaky, retry=1)
    g.set_entry_point("a")
    res = g.compile().run({})
    assert res.status == "completed"
    assert calls["n"] == 2


# ---------------------------------------------------------------- 步数/访问上限
def test_max_steps_triggers():
    g = StateGraph()
    g.add_node("a", lambda s: {"n": s.get("n", 0) + 1})
    g.add_node("b", lambda s: {"n": s.get("n", 0) + 1})
    g.add_edge("a", "b")
    g.add_edge("b", "a")  # 环
    g.set_entry_point("a")
    g.set_max_steps(3)

    res = g.compile().run({})
    assert res.status == "max_steps"
    assert res.steps == 3
    assert "max_steps" in (res.error or "")


def test_default_max_steps_is_four_times_nodes():
    g = StateGraph()
    g.add_node("n0", lambda s: {})
    g.add_node("n1", lambda s: {})
    g.add_node("n2", lambda s: {})
    g.add_edge("n0", "n1")
    g.add_edge("n1", "n2")
    g.set_entry_point("n0")
    graph = g.compile()
    assert graph._max_steps == 12


def test_max_visits_triggers():
    g = StateGraph()
    g.add_node("a", lambda s: {"n": s.get("n", 0) + 1})
    g.add_node("b", lambda s: {"n": s.get("n", 0) + 1})
    g.add_edge("a", "b")
    g.add_edge("b", "a")
    g.set_entry_point("a")
    g.set_max_steps(50)

    # a 最多访问 2 次
    g2 = StateGraph()
    g2.add_node("a", lambda s: {"n": s.get("n", 0) + 1}, max_visits=2)
    g2.add_node("b", lambda s: {"n": s.get("n", 0) + 1})
    g2.add_edge("a", "b")
    g2.add_edge("b", "a")
    g2.set_entry_point("a")
    g2.set_max_steps(50)

    res = g2.compile().run({})
    assert res.status == "max_steps"
    assert "max_visits" in (res.error or "")


# ---------------------------------------------------------------- 并行与 join
def test_parallel_branches_run_in_lexicographic_order():
    order = []

    def mk(name):
        def fn(state):
            order.append(name)
            return {name: True}

        return fn

    g = StateGraph()
    g.add_node("start", lambda s: {})
    g.add_node("zeta", mk("zeta"))
    g.add_node("alpha", mk("alpha"))
    g.add_node("mid", mk("mid"))
    g.add_edge("start", "zeta")
    g.add_edge("start", "alpha")
    g.add_edge("start", "mid")
    g.set_entry_point("start")

    res = g.compile().run({})
    assert res.status == "completed"
    assert order == ["alpha", "mid", "zeta"]


def test_join_waits_for_all_branches():
    seen = []

    def branch(name):
        def fn(state):
            seen.append(name)
            return {name: name.upper()}

        return fn

    g = StateGraph()
    g.add_node("start", lambda s: {})
    g.add_node("b1", branch("b1"))
    g.add_node("b2", branch("b2"))
    g.add_node("join", lambda s: {"joined": s.get("b1", "") + s.get("b2", "")})
    g.add_parallel("start", ["b1", "b2"], "join")
    g.set_entry_point("start")

    res = g.compile().run({})
    assert res.status == "completed"
    assert seen == ["b1", "b2"]
    assert res.state["joined"] == "B1B2"
    assert res.steps == 3  # start 一步，两个并行分支一步，join 一步


def test_parallel_same_field_without_reducer_fails_compile():
    g = StateGraph()
    g.add_node("start", lambda s: {})
    g.add_node("b1", lambda s: {"x": 1}, writes=("x",))
    g.add_node("b2", lambda s: {"x": 2}, writes=("x",))
    g.add_node("join", lambda s: {})
    g.add_parallel("start", ["b1", "b2"], "join")
    g.set_entry_point("start")

    with pytest.raises(GraphCompileError) as ei:
        g.compile()
    assert "reducer" in str(ei.value)


def test_parallel_same_field_with_reducer_merges():
    g = StateGraph()
    g.add_node("start", lambda s: {})
    g.add_node("b1", lambda s: {"x": ["one"]}, writes=("x",))
    g.add_node("b2", lambda s: {"x": ["two"]}, writes=("x",))
    g.add_node("join", lambda s: {})
    g.add_parallel("start", ["b1", "b2"], "join")
    g.add_reducer("x", lambda old, new: list(old) + list(new))
    g.set_entry_point("start")

    res = g.compile().run({})
    assert res.status == "completed"
    assert res.state["x"] == ["one", "two"]


# ---------------------------------------------------------------- 中断与恢复
def test_interrupt_then_resume_roundtrip():
    hits = {"n": 0}

    def ask(state):
        hits["n"] += 1
        if hits["n"] == 1:
            raise Interrupt({"need": "human"})
        return {"answered": state.get("resume_value")}

    g = StateGraph()
    g.add_node("start", lambda s: {"seed": 1})
    g.add_node("ask", ask)
    g.add_node("after", lambda s: {"done": True})
    g.add_edge("start", "ask")
    g.add_edge("ask", "after")
    g.set_entry_point("start")

    graph = g.compile()
    res = graph.run({}, run_id="run-int")
    assert res.status == "interrupted"
    assert res.payload == {"need": "human"}
    assert res.state == {"seed": 1}  # 中断节点的增量被丢弃；start 的增量保留
    assert hits["n"] == 1

    res2 = graph.resume("run-int", "yes")
    assert res2.status == "completed"
    assert res2.state["answered"] == "yes"
    assert res2.state["done"] is True
    # 中断节点从第一行重跑（副作用幂等 → 这里计数变成 2）
    assert hits["n"] == 2


def test_resume_unknown_run_id_raises():
    g = StateGraph()
    g.add_node("a", lambda s: {})
    g.set_entry_point("a")
    graph = g.compile()
    with pytest.raises(Exception):
        graph.resume("nope", 1)


# ---------------------------------------------------------------- 异步
def test_async_nodes_run():
    async def a(state):
        await asyncio.sleep(0)
        return {"x": 1}

    async def b(state):
        await asyncio.sleep(0)
        return {"y": state["x"] + 1}

    g = StateGraph()
    g.add_node("a", a)
    g.add_node("b", b)
    g.add_edge("a", "b")
    g.set_entry_point("a")

    graph = g.compile()
    res = asyncio.run(graph.arun({}))
    assert res.status == "completed"
    assert res.state == {"x": 1, "y": 2}


def test_async_node_error_rolls_back_superstep():
    async def ok(state):
        await asyncio.sleep(0)
        return {"from_ok": True}

    async def bad(state):
        await asyncio.sleep(0)
        raise RuntimeError("async boom")

    g = StateGraph()
    g.add_node("start", lambda s: {"seed": 1})
    g.add_node("a_ok", ok)
    g.add_node("b_bad", bad)
    g.add_edge("start", "a_ok")
    g.add_edge("start", "b_bad")
    g.set_entry_point("start")

    res = asyncio.run(g.compile().arun({}))
    assert res.status == "error"
    assert "async boom" in (res.error or "")
    assert res.state == {"seed": 1}


def test_async_interrupt_then_aresume_roundtrip():
    hits = {"n": 0}

    async def ask(state):
        hits["n"] += 1
        if hits["n"] == 1:
            raise Interrupt({"need": "human"})
        return {"answered": state.get("resume_value")}

    g = StateGraph()
    g.add_node("start", lambda s: {"seed": 1})
    g.add_node("ask", ask)
    g.add_node("after", lambda s: {"done": True})
    g.add_edge("start", "ask")
    g.add_edge("ask", "after")
    g.set_entry_point("start")

    graph = g.compile()

    async def scenario():
        r1 = await graph.arun({}, run_id="run-async")
        assert r1.status == "interrupted"
        assert r1.payload == {"need": "human"}
        r2 = await graph.aresume("run-async", "ok")
        return r2

    res = asyncio.run(scenario())
    assert res.status == "completed"
    assert res.state["answered"] == "ok"
    assert res.state["done"] is True
    assert hits["n"] == 2


def test_async_parallel_branches_are_ordered():
    order = []

    def mk(name):
        async def fn(state):
            await asyncio.sleep(0)
            order.append(name)
            return {name: True}

        return fn

    g = StateGraph()
    g.add_node("start", lambda s: {})
    g.add_node("zeta", mk("zeta"))
    g.add_node("alpha", mk("alpha"))
    g.add_edge("start", "zeta")
    g.add_edge("start", "alpha")
    g.set_entry_point("start")

    res = asyncio.run(g.compile().arun({}))
    assert res.status == "completed"
    assert order == ["alpha", "zeta"]


def test_async_max_visits_triggers():
    async def a(state):
        return {"n": state.get("n", 0) + 1}

    async def b(state):
        return {"n": state.get("n", 0) + 1}

    g = StateGraph()
    g.add_node("a", a, max_visits=2)
    g.add_node("b", b)
    g.add_edge("a", "b")
    g.add_edge("b", "a")
    g.set_entry_point("a")
    g.set_max_steps(50)

    res = asyncio.run(g.compile().arun({}))
    assert res.status == "max_steps"
    assert "max_visits" in (res.error or "")


def test_sync_run_drives_async_node():
    async def a(state):
        return {"x": 1}

    g = StateGraph()
    g.add_node("a", a)
    g.set_entry_point("a")
    res = g.compile().run({})
    assert res.status == "completed"
    assert res.state == {"x": 1}


# ---------------------------------------------------------------- 快照
def test_snapshot_written_per_step(tmp_path):
    g = StateGraph()
    g.add_node("a", lambda s: {"x": 1})
    g.add_node("b", lambda s: {"y": 2})
    g.add_edge("a", "b")
    g.set_entry_point("a")

    res = g.compile(snapshot_root=tmp_path).run({}, run_id="snap")
    assert res.status == "completed"
    p = tmp_path / "snap" / "states" / "2.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data == {"x": 1, "y": 2}
