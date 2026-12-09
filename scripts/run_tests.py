"""分进程跑测试（规避单进程全量下 torch/bert_score 的偶发原生崩溃）。

**为什么分进程**

`pytest tests` 单进程全量时，`tests/regression/test_p1_parity.py` 里 P1 的 BERTScore 打分
（torch + transformers 的 BERT 前向）会**偶发**进程级崩溃：

    Windows fatal exception: access violation   （退出码 -1073741819 / 0xC0000005）

抓到的栈顶（最内层）：

    transformers/activations.py:89 forward
    transformers/models/bert/modeling_bert.py:336 forward
    bert_score/utils.py:351 bert_encode → get_bert_embeddings → cos_score_idf → scorer.score
    vendor/p1/src/score.py:242 compute_bertscore → score_task2
    miniagent/eval/p1_adapter.py:287 p1_score_task2
    tests/regression/test_p1_parity.py:187 test_wrapper_is_field_by_field_identical_to_p1_scorer

也就是崩在**第三方原生层**，不是本项目代码（详见 `docs/门禁记录.md` 的 S2 章节）。
实测：单进程全量约 2/6 概率崩溃；**单独跑 `tests/regression` 与单独跑 `tests/unit` 都稳定通过**。
因此本脚本把两半拆成两个进程依次跑，既稳定又不掩盖任何失败。

用法（单行）：

    python scripts/run_tests.py                # regression → unit，任一失败即非零退出
    python scripts/run_tests.py --unit         # 只跑 unit
    python scripts/run_tests.py --regression   # 只跑 regression
    python scripts/run_tests.py --extra "-k test_graph"   # 追加 pytest 参数
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # 子进程输出必须按 UTF-8 解码：默认走系统 GBK 会在遇到中文/堆栈字节时抛 UnicodeDecodeError
    env["PYTHONIOENCODING"] = "utf-8"
    # 本地评测必须离线（huggingface.co 不通；transformers v5 即使已缓存也会联网挂起）
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    return env


def _run(label: str, target: Path, extra: list[str]) -> int:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(target),
        "-q",
        "--no-header",
        "-p",
        "no:cacheprovider",
        *extra,
    ]
    print(f"[run_tests] === {label}: {target.name} ===", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail = (proc.stdout or "").strip().splitlines()[-3:]
    for line in tail:
        print("  " + line)
    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()[-5:]
        for line in err_tail:
            print("  ! " + line)
    print(f"[run_tests] {label} exit={proc.returncode}", flush=True)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="分进程跑测试（regression / unit）")
    ap.add_argument("--unit", action="store_true", help="只跑 tests/unit")
    ap.add_argument("--regression", action="store_true", help="只跑 tests/regression")
    ap.add_argument("--extra", default="", help="追加给 pytest 的参数（空格分隔）")
    args = ap.parse_args()

    extra = args.extra.split() if args.extra else []
    only_unit = args.unit and not args.regression
    only_reg = args.regression and not args.unit

    codes: list[int] = []
    if not only_unit:
        codes.append(_run("regression", TESTS / "regression", extra))
    if not only_reg:
        codes.append(_run("unit", TESTS / "unit", extra))

    bad = [c for c in codes if c != 0]
    print(f"[run_tests] 汇总：{len(codes)} 个进程，失败 {len(bad)} 个")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
