"""vendor 副作用护栏的回归测试（S1 审计 P2-3）。

**为什么需要**：P1 的 ``common.py`` 在模块级无条件 mkdir 七个目录，import 还会写 ``.pyc``。
四个 vendor 加载点（``eval/p1_adapter``、``agents/loop``、``tools/builtin/validate_output``、
``runners/run_baseline``）只要有一处漏掉护栏，就会在 ``vendor/p1`` 下留下痕迹；
而 ``scripts/verify_vendor.py`` 过去只扫文件、并主动跳过 ``__pycache__``，对这两类完全盲视。

本测试把「加载后 vendor 不变」变成可执行断言：先快照 → 逐个触发加载点 → 比对。
为了让每次触发都真的重跑 P1 的模块级代码（否则 ``sys.modules`` 命中缓存、副作用不会重现），
每次触发前都会清掉 vendor 模块与各加载点自己的缓存。
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR = PROJECT_ROOT / "vendor" / "p1"

#: P1 侧会被 import 的顶层模块名（vendor/p1/src 下的文件名）。
_P1_MODULE_NAMES = ("common", "prompt_lib", "build_dev_sets", "score")


def _snapshot() -> set[str]:
    return {p.relative_to(VENDOR).as_posix() for p in VENDOR.rglob("*")}


def _purge() -> None:
    """清掉 vendor 模块与各加载点的私有缓存，强制下一次调用真的重新 import。"""
    for name in _P1_MODULE_NAMES:
        sys.modules.pop(name, None)
    for mod_name, attr in (
        ("miniagent.eval.p1_adapter", "_MODULES"),
        ("miniagent.agents.loop", "_P1_MODULES"),
        ("miniagent.tools.builtin.validate_output", "_P1_MODULES"),
    ):
        mod = sys.modules.get(mod_name)
        cache = getattr(mod, attr, None)
        if isinstance(cache, dict):
            cache.clear()


def test_vendor_stays_clean_after_every_loader() -> None:
    before = _snapshot()

    from miniagent.agents import loop
    from miniagent.eval import build_eval_sets, p1_adapter
    from miniagent.tools.builtin import validate_output

    loaders = (
        ("eval.p1_adapter.p1_common", p1_adapter.p1_common),
        ("agents.loop._p1_common", loop._p1_common),
        ("tools.validate_output.p1_common", validate_output.p1_common),
        ("eval.build_eval_sets.load_p1", build_eval_sets.load_p1),
    )
    for label, fn in loaders:
        _purge()
        fn()

    # 基线运行器是在**模块级** import vendor 的，所以要整个模块重新加载。
    _purge()
    sys.modules.pop("miniagent.runners.run_baseline", None)
    importlib.import_module("miniagent.runners.run_baseline")

    after = _snapshot()
    assert after == before, (
        f"vendor 被污染：新增 {sorted(after - before)}，消失 {sorted(before - after)}"
    )
