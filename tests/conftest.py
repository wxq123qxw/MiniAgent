"""P2 测试根 conftest：只把 src/ 放进 sys.path。

**故意不**把 vendor/p1/src 加进来：P1 模块（common/score/prompt_lib）只应由
`miniagent.eval.p1_adapter` 显式导入，避免全局名字污染（例如 `common` 这类通用名）。
P1 自带测试有自己的 conftest（vendor/p1/tests/conftest.py），互不干扰。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
