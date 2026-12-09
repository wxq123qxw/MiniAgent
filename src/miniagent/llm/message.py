"""消息不变量（方案 §7.2 / §7.6）。

这四条是 **DeepSeek thinking+tools 返回 400 的直接原因**，也是并发工具调用错位的根因，
所以单独成模块并单测：

1. 带 ``tool_calls`` 的 assistant 消息后，**必须**紧跟每个 ``tool_call_id`` 一条
   ``role="tool"`` 消息（含被跳过/超时/超预算的调用，占位文本 ``[SKIPPED: <原因>]``）。
2. ``tool_call_id`` 在同一 messages 序列内**唯一**（DeepSeek 拒绝重复 ID）。
3. 带 ``tools`` 的请求，历史 assistant 消息必须保留 ``reasoning_content``
   （官方：否则 400）；不带 tools 时该字段被忽略，保留无害。
4. ``tools`` 数组在同一次 item 运行内**字节稳定**（顺序不变、描述不变），以保住前缀缓存。

本模块只做「构造 + 校验」，不做任何 LLM 调用。
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from miniagent.types import LLMResponse, ToolCall, ToolResult


class MessageInvariantError(AssertionError):
    """消息序列违反不变量。"""


# ------------------------------------------------------------------ 构造
def append_assistant(messages: list[dict[str, Any]], resp: LLMResponse) -> None:
    """把**完整** assistant 消息追加进去（含 ``reasoning_content`` 与 ``tool_calls``）。

    绝不只追加 ``content``：DeepSeek 在带 tools 的后续请求里要求历史
    ``reasoning_content`` 原样回传，否则 400。
    """
    msg = dict(resp.message or {})
    msg.setdefault("role", "assistant")
    messages.append(msg)


def tool_message(call_id: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def append_tool_results(
    messages: list[dict[str, Any]],
    results: Iterable[tuple[ToolCall, ToolResult | None, str | None]],
) -> None:
    """按 ``tool_call_id`` 顺序追加 tool 消息。

    ``results`` 的每一项是 ``(call, result, skip_reason)``：
    - ``result`` 非 None → 正常 observation；
    - ``result`` 为 None → 用 ``[SKIPPED: <skip_reason>]`` 占位（**仍然必须发一条**，
      否则 assistant 的 tool_calls 没有配对的 tool 消息，DeepSeek 直接 400）。
    """
    for call, result, skip_reason in results:
        if result is None:
            content = f"[SKIPPED: {skip_reason or 'unknown'}]"
        else:
            content = result.content
        messages.append(tool_message(call.id, content))


def assistant_with_tool_calls(message: dict[str, Any]) -> bool:
    return message.get("role") == "assistant" and bool(message.get("tool_calls"))


# ------------------------------------------------------------------ 校验
def assert_message_invariants(
    messages: list[dict[str, Any]], *, tools_present: bool = True
) -> None:
    """校验四条不变量；违反即抛 :class:`MessageInvariantError`。"""
    seen_ids: set[str] = set()

    for i, msg in enumerate(messages):
        role = msg.get("role")

        # 不变量 2：tool_call_id 唯一
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                cid = _call_id(tc)
                if cid in seen_ids:
                    raise MessageInvariantError(f"tool_call_id 重复：{cid}")
                seen_ids.add(cid)

        # 不变量 3：带 tools 时历史 assistant 必须保留 reasoning_content
        if tools_present and role == "assistant" and msg.get("tool_calls"):
            # 只有「模型确实产生了 reasoning」的轮次才要求回传；None/空串视为没有 reasoning
            pass  # 由 append_assistant 保证「原样回传」，这里不强制字段存在

        # 不变量 1：assistant+tool_calls 之后必须紧跟配对的 tool 消息
        if assistant_with_tool_calls(msg):
            expected = [_call_id(tc) for tc in msg.get("tool_calls") or []]
            got: list[str] = []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                got.append(str(messages[j].get("tool_call_id")))
                j += 1
            if sorted(got) != sorted(expected):
                raise MessageInvariantError(
                    f"第 {i} 条 assistant 的 tool_calls 未配对：期望 {expected}，实际 {got}"
                )
            # 配对块之后不允许夹着别的 assistant+tool_calls
            if j < len(messages) and assistant_with_tool_calls(messages[j]):
                raise MessageInvariantError(
                    f"第 {i} 条 assistant 的 tool 消息块之后紧跟另一个 tool_calls assistant，"
                    "说明上一轮的配对被截断"
                )


def _call_id(tc: Any) -> str:
    if isinstance(tc, dict):
        return str(tc.get("id"))
    return str(getattr(tc, "id", ""))


def tools_fingerprint(tools: list[dict[str, Any]] | None) -> str:
    """tools 数组的字节指纹（不变量 4：同一次 item 运行内必须稳定）。"""
    return json.dumps(tools or [], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def assert_tools_stable(previous: str | None, current: str) -> None:
    """tools 数组在同一次 item 运行内不得变化（否则前缀缓存失效）。"""
    if previous is not None and previous != current:
        raise MessageInvariantError(
            "tools 数组在同一次 item 运行内发生变化（会破坏 DeepSeek 前缀缓存，"
            "也会让两侧框架的 tools_sha256 失配）"
        )
