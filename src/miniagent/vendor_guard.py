"""加载 ``vendor/p1`` 时的副作用护栏（唯一真源）。

**为什么需要**

P1 的 ``common.py`` 在模块级无条件 ``mkdir`` 七个目录，import 时解释器还会写 ``.pyc``。
两者都会破坏「vendor/p1 逐字节未改」这个前提——而 P2 的评测口径与 P1 一致性完全建立在这个前提上。
更糟的是 ``scripts/verify_vendor.py`` 过去只扫文件、且主动跳过 ``__pycache__``，
于是这类污染可以长期不被发现（本次 S1 审计就查出 ``vendor/p1/{logs,reports,runs}`` 三个空目录
与 ``src/__pycache__`` 里的 4 个 ``.pyc``）。

**为什么集中在这里**

四个加载点（``eval/p1_adapter.py``、``agents/loop.py``、``tools/builtin/validate_output.py``、
``runners/run_baseline.py``）原本有三处各抄了一份 mkdir 重定向、其中 ``run_baseline`` 完全没有，
且没有一处禁写 ``.pyc``。抄三份必然漂移，漏一处就漏一块。本模块是唯一实现，四处只做薄封装。

本模块只依赖标准库，不 import 任何 ``miniagent.*``。
"""
from __future__ import annotations

import contextlib
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

#: 项目根（src/miniagent/vendor_guard.py → parents[2]）。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_P1_ROOT = PROJECT_ROOT / "vendor" / "p1"
VENDOR_P1_SRC = VENDOR_P1_ROOT / "src"


@contextlib.contextmanager
def vendor_import_guard() -> Iterator[None]:
    """import P1 模块期间：把 ``vendor/p1`` 下的 mkdir 重定向到临时目录，并禁止写 ``.pyc``。

    - ``Path.mkdir`` 只对落在 ``vendor/p1`` 内的路径改写目标（重定向到系统临时目录），
      其它路径原样执行，因此不会影响 P2 自己的写盘；
    - ``sys.dont_write_bytecode`` 在期间强制为 True，退出时恢复原值，
      这样 ``importlib.import_module`` 不会往 ``vendor/p1/src/__pycache__`` 里写字节码。

    退出时两者都会恢复（``finally``），因此异常路径同样安全。
    """
    original_mkdir = Path.mkdir
    original_flag = sys.dont_write_bytecode
    vendor_root = VENDOR_P1_ROOT.resolve()
    sink = Path(tempfile.gettempdir()) / "p2_p1_vendor_mkdir"

    def patched(self: Path, *args: Any, **kwargs: Any) -> Any:
        try:
            rel = self.resolve().relative_to(vendor_root)
        except (ValueError, OSError):
            return original_mkdir(self, *args, **kwargs)
        return original_mkdir(sink / rel, *args, **kwargs)

    Path.mkdir = patched  # type: ignore[method-assign]
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        Path.mkdir = original_mkdir  # type: ignore[method-assign]
        sys.dont_write_bytecode = original_flag
