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
