"""探测 vLLM 是否暴露「重置前缀缓存」的运行期接口。

背景：B0 连续 4 次同 seed 采样出现单调漂移，而 `/metrics` 显示前缀缓存命中率约 91%。
若能在每个 run 之前把缓存清空，就能把「缓存冷热」这个隐状态从实验里消掉，
不必重启服务（重启需要 SSH 凭证）。

只做探测与打印，不修改任何配置；失败一律打印原因，不抛异常。
"""
from __future__ import annotations

import sys
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
CANDIDATES = ("/reset_prefix_cache", "/v1/reset_prefix_cache")


def probe(path: str) -> str:
    req = urllib.request.Request(BASE + path, method="POST", data=b"")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read()[:200]
            return f"OK status={resp.status} body={body!r}"
    except urllib.error.HTTPError as exc:
        return f"HTTP_ERROR status={exc.code} body={exc.read()[:200]!r}"
    except Exception as exc:  # noqa: BLE001
        return f"FAIL {type(exc).__name__}: {str(exc)[:200]}"


def main() -> int:
    for path in CANDIDATES:
        print(f"{path}: {probe(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
