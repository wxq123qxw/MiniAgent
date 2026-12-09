"""run_baseline 的 ``fewshot`` 开关回归（S4 实跑踩坑）。

背景：把「解析 resolved config」前移的重构把 prompt 前缀拼装搬进了
``baseline_resolved_config``，却**漏掉了** ``main_async`` 里的局部变量
``fewshot = args.config == "B1"``。``fill_task1(..., fewshot=fewshot)`` 于是抛
``NameError``，**B0/B1 的 task1 条目整轮崩掉**（矩阵里 6 条 B0 locked 全废）。

这里用 AST 做一次静态护栏：``main_async`` 必须给 ``fewshot`` 赋值。
"""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "miniagent" / "runners" / "run_baseline.py"


def _main_async() -> ast.AsyncFunctionDef:
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "main_async":
            return node
    raise AssertionError("run_baseline.py 里找不到 main_async")


def test_main_async_assigns_fewshot() -> None:
    fn = _main_async()
    assigned = {
        t.id
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    assert "fewshot" in assigned, "main_async 必须定义 fewshot（fill_task1 需要它）"


def test_fill_task1_call_passes_fewshot() -> None:
    """确认调用点仍然把 fewshot 传进去（防止「定义了但没传」）。"""
    fn = _main_async()
    calls = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "fill_task1"
    ]
    assert calls, "main_async 里应调用 fill_task1"
    for call in calls:
        kwargs = {kw.arg for kw in call.keywords}
        assert "fewshot" in kwargs
