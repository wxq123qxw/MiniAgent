"""``write_submission``：**仅 finalizer** 的写文件工具（方案 §7.5 / §7.4）。

两道保险（任一不满足 → ``PERMISSION_DENIED``）：

1. **权限**：工具声明 ``permission="finalizer"``，只有 finalizer 角色可见/可调；
2. **沙箱**：路径必须在沙箱目录内 —— ``Path(path).resolve().is_relative_to(sandbox)``
   （§7.4）。沙箱根目录取 ``ctx.sandbox``，没有就退回 ``registry.sandbox``；
   **两者都没有 = 拒绝一切写文件**（默认安全）。

由 runner 执行，不出现在任何模型的 tools 数组里。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["write_submission"]


def write_submission(path: str, payload: str, *, ctx: Any = None) -> dict[str, Any]:
    """把提交内容写进沙箱内的文件，返回 ``{ok, path, bytes}``。"""
    target = Path(str(path))
    root = getattr(ctx, "sandbox", None)
    if root is None:
        return {"ok": False, "path": str(target), "bytes": 0, "error": "未配置沙箱，拒绝写文件"}
    root = Path(root).resolve()
    resolved = target.resolve()
    if not resolved.is_relative_to(root):
        return {
            "ok": False,
            "path": str(resolved),
            "bytes": 0,
            "error": f"路径越界：不在沙箱 {root} 内",
        }
    data = "" if payload is None else str(payload)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(data, encoding="utf-8")
    return {"ok": True, "path": str(resolved), "bytes": len(data.encode("utf-8"))}
