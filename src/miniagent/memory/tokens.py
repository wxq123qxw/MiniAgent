"""Token 估算（方案 §7.9「token 计数」）。

**为什么不直接用 transformers/tiktoken**：主轨要求「Qwen2.5 本地分词器精确计数」，
但那需要一个离线分词器实例，而 ``memory/`` 只能依赖标准库 + ``miniagent.types``
（不得新增第三方依赖）。因此本模块给出**启发式估算**（方案 §7.9 明确允许的副轨口径：
「中文字符数 × 0.6 + 英文 × 0.3」），并允许调用方注入精确计数器：

- 注入 ``token_counter=fn`` 后，:class:`~miniagent.memory.context.ContextManager`
  用精确计数做裁剪决策；
- 未注入时用本模块的启发式，并在 :meth:`ContextManager.estimate` 里标明是估算值。

精确计数与真实用量的偏差由 LLM 侧 ``response.usage`` 校正（方案 §7.9），不在本模块。
"""

from __future__ import annotations

__all__ = ["estimate_tokens", "is_cjk"]

#: 启发式系数（方案 §7.9）。
CJK_WEIGHT = 0.6
OTHER_WEIGHT = 0.3


def is_cjk(ch: str) -> bool:
    """是否是中日韩表意文字（按常用汉字/日文假名/韩文音节粗判）。"""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0x3400 <= code <= 0x4DBF
    )


def estimate_tokens(text: str) -> int:
    """启发式 token 估算：中文字符 × 0.6 + 其它非空白字符 × 0.3。

    空串返回 0；非空串至少返回 1。
    """
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        if is_cjk(ch):
            cjk += 1
        elif not ch.isspace():
            other += 1
    return max(1, int(cjk * CJK_WEIGHT + other * OTHER_WEIGHT))
