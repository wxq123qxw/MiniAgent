"""校验（或重新生成）vendor/p1 的哈希清单。

用法（单行）：
    python scripts/verify_vendor.py                 # 只校验，任一文件被改动即非零退出
    python scripts/verify_vendor.py --write         # 重新生成 vendor/MANIFEST.json

为什么需要：P2 的评测口径必须与 P1 完全一致，而一致性的前提是 vendored 副本**逐字节未改**。
本脚本把「没被改坏」变成一个可执行的检查，而不是一句承诺。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "p1"
MANIFEST = ROOT / "vendor" / "MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan() -> list[dict]:
    items = []
    for p in sorted(VENDOR.rglob("*")):
        if not p.is_file():
            continue
        # .pyc / __pycache__ 是解释器产物，不属于「vendored 源码」，不纳入完整性校验
        if p.suffix == ".pyc" or "__pycache__" in p.parts:
            continue
        items.append(
            {
                "path": p.relative_to(ROOT).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )
    return items


def stray_artifacts(expected: list[dict]) -> tuple[list[str], list[str]]:
    """返回 (清单外的目录, 解释器产物)，两者都会破坏「vendor 逐字节未改」。

    过去本脚本只扫文件、并主动跳过 ``__pycache__``，于是 P1 ``common.py`` 模块级 mkdir
    留下的空目录、以及 import 写出的 ``.pyc`` 都完全不可见——S1 审计查出的正是这两类
    （``vendor/p1/{logs,reports,runs}`` 三个空目录 + ``src/__pycache__`` 里 4 个 ``.pyc``）。
    """
    expected_dirs: set[str] = set()
    for it in expected:
        parent = Path(it["path"]).parent
        while parent != Path(".") and parent.parts:
            expected_dirs.add(parent.as_posix())
            parent = parent.parent

    stray_dirs: list[str] = []
    interpreter_junk: list[str] = []
    for p in sorted(VENDOR.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            interpreter_junk.append(rel)
        elif p.is_dir() and rel not in expected_dirs:
            stray_dirs.append(rel)
    return stray_dirs, interpreter_junk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="重新生成 MANIFEST.json")
    args = ap.parse_args()

    current = scan()
    if args.write:
        MANIFEST.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[verify_vendor] 已写入 {MANIFEST}（{len(current)} 个文件）")
        return 0

    if not MANIFEST.exists():
        print("[verify_vendor] MANIFEST.json 不存在，先跑 --write", file=sys.stderr)
        return 2

    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    exp_map = {it["path"]: it for it in expected}
    cur_map = {it["path"]: it for it in current}

    problems: list[str] = []
    for path, it in cur_map.items():
        if path not in exp_map:
            problems.append(f"新增文件（清单里没有）：{path}")
        elif exp_map[path]["sha256"] != it["sha256"]:
            problems.append(f"内容被改动：{path}")
    for path in exp_map:
        if path not in cur_map:
            problems.append(f"文件缺失：{path}")

    stray_dirs, junk = stray_artifacts(expected)
    for d in stray_dirs:
        problems.append(f"清单外的目录（应为 import 副作用残留）：{d}")
    for f in junk:
        problems.append(f"解释器产物污染 vendor：{f}")

    if problems:
        print("[verify_vendor] 校验失败：", file=sys.stderr)
        for p in problems:
            print("  - " + p, file=sys.stderr)
        return 1

    total = sum(it["bytes"] for it in current)
    print(f"[verify_vendor] OK：{len(current)} 个文件、{total} 字节，与清单逐字节一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
