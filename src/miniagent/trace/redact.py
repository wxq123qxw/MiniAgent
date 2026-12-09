"""脱敏：content sidecar 落盘前必须过这一层（方案 §7.10 / §1.4）。

**为什么**：trace 的 content sidecar 会存 prompt/response 全文，而 prompt 里可能带
API key、SSH 密码、`Authorization` 头。方案 §1.4 明确要求凭证不得写入任何日志/trace，
§14 的泄漏测试要求「`sk-` 与密码不出现在任何落盘文件」。

规则（保守优先，宁可多遮）：
- `sk-` 开头的 token（DeepSeek/OpenAI 风格）→ `[REDACTED_API_KEY]`
- `Authorization:` 头的值 → `[REDACTED_AUTH]`
- `password=...` / `"password": "..."` / `P2_SSH_PASSWORD=...` → `[REDACTED_SECRET]`
- 任何形如 `Bearer <token>` 的值 → `Bearer [REDACTED_TOKEN]`
"""
from __future__ import annotations

import re

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # sk-xxx / sk-ant-xxx 等
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "[REDACTED_API_KEY]"),
    # Authorization 头的值
    (re.compile(r"(?i)(authorization\s*:\s*)(?:bearer\s+)?[^\s,;\"']+"), r"\1[REDACTED_AUTH]"),
    # Bearer token
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"), "Bearer [REDACTED_TOKEN]"),
    # password=... / "password": "..." / P2_SSH_PASSWORD=... / "api_key": "..."
    # 注意键名后可能紧跟一个引号（JSON 写法），所以 `"?` 必须允许。
    (
        re.compile(
            r"(?i)((?:[A-Z0-9_]*password|passwd|secret|token|api[_-]?key)\"?\s*[=:]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;\"']+)"
        ),
        r"\1[REDACTED_SECRET]",
    ),
)


def redact(text: str) -> str:
    """对一段文本做脱敏。返回新字符串，不修改入参。"""
    if not text:
        return text
    out = text
    for pattern, repl in _PATTERNS:
        out = pattern.sub(repl, out)
    return out


def contains_secret(text: str) -> bool:
    """是否仍然含有疑似凭证（用于测试与落盘前自检）。"""
    return redact(text) != text
