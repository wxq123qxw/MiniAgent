"""P2 测试根 conftest：把 src/ 放进 sys.path，并给测试固定**单线程**数值环境。

**故意不**把 vendor/p1/src 加进来：P1 模块（common/score/prompt_lib）只应由
`miniagent.eval.p1_adapter` 显式导入，避免全局名字污染（例如 `common` 这类通用名）。
P1 自带测试有自己的 conftest（vendor/p1/tests/conftest.py），互不干扰。

**为什么固定单线程**：`tests/regression/test_p1_parity.py` 用 `bert_score`（torch + transformers
的 BERT 前向）复现 P1 报告的数字，容差 1e-9。多线程下归约顺序不固定，机器一有负载就可能
（a）数值漂移超出 1e-9 → 断言失败，或（b）直接在 BERT 前向里访问违例（0xC0000005）。
两者都实测出现过，且**单独跑该测试稳定通过**。这里在 torch 初始化之前把线程数钉成 1，
是「让门禁性质可重复」而不是「放宽容差」——断言强度不变。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# 必须在 torch / numpy 初始化之前设置（conftest 先于测试模块加载）
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
