"""上下文构建器（方案 §7.9「ContextManager 裁剪优先级」）。

职责：**system + 记忆 + 一条 user 任务消息** 拼成最终消息序列，并按方案 §7.9 的
裁剪优先级处理：

1. system prompt（**不可裁**）；
2. 当前轮工具结果（**不可裁**；超长则截断 + 标注 ``[已截断]``）；
3. 最近 K 轮对话（K=4，保底保留）；
4. 更早的对话 → 摘要成一条 ``summary_note``（摘要 ≤300 字；摘要失败则按
   「保留每轮首尾各 200 字」降级）；
5. 长期记忆（主轨=经验规则表**整段注入 system prompt**，天然不可裁）。

**system 字节稳定**：本类只把调用方给的 ``system``（可选地拼接长期记忆块）原样放进
第一条消息，**不改写、不追加运行期信息**，因此同一次 item 运行内 system 消息字节恒定
（方案 §8.4 的两套框架对齐前提）。预算提示只能作为 ``role="user"`` 消息追加，
那是 ``agents/loop.py`` 的职责，不在本模块。

依赖：只用标准库 + ``miniagent.memory.tokens``；不 import ``miniagent.agents`` /
``miniagent.tools`` / ``miniagent.eval``。
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from miniagent.memory.tokens import estimate_tokens

__all__ = ["ContextManager", "SUMMARY_TAG", "TRUNCATION_MARK", "DEFAULT_MAX_TURNS"]

#: 摘要消息的固定前缀（便于 P3 提取与断言）。
SUMMARY_TAG = "[EARLIER_CONTEXT_SUMMARY]"
#: 截断标记（方案 §7.9 第 2 项 / §7.4 的 observation 截断）。
TRUNCATION_MARK = "[已截断]"
#: 最近保留的对话轮数（方案 §7.9 第 3 项，K=4）。
DEFAULT_MAX_TURNS = 4
#: 单条工具结果的最大字符数（超长截断并标注）。
DEFAULT_MAX_TOOL_CHARS = 2000


def _content_of(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return str(content)


def _group_turns(messages: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
    """把消息序列切成「轮」。

    一轮 = 一条 assistant 消息 + 它后面紧跟的所有 ``role="tool"`` 消息
    （方案 §7.2 不变量 1：tool 消息必须紧跟对应的 assistant 消息，因此裁剪必须
    以轮为单位，不能把 tool 消息与它的 assistant 消息拆开）。
    """
    turns: list[list[dict[str, Any]]] = []
    index = 0
    total = len(messages)
    while index < total:
        message = messages[index]
        turn = [dict(message)]
        index += 1
        if message.get("role") == "assistant" and message.get("tool_calls"):
            while index < total and messages[index].get("role") == "tool":
                turn.append(dict(messages[index]))
                index += 1
        turns.append(turn)
    return turns


class ContextManager:
    """把 system + 记忆 + 一条 user 任务消息拼成最终消息序列。

    满足 ``agents.loop.ContextManagerProtocol``（``build(*, system, memory, task, tools)``），
    可直接注入 :class:`~miniagent.agents.loop.AgentLoop`，**不需要改 loop.py**。
    """

    def __init__(
        self,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_prompt_tokens: int | None = None,
        summarizer: Callable[[Sequence[Mapping[str, Any]]], str] | None = None,
        long_term: str | None = None,
        token_counter: Callable[[str], int] | None = None,
        summary_max_chars: int = 300,
        head_chars: int = 200,
        tail_chars: int = 200,
        max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
        enable_compression: bool = True,
    ) -> None:
        """构造上下文构建器。

        Args:
            max_turns: 最近保留的对话轮数（K=4）。
            max_prompt_tokens: prompt token 预检上限；超了就先压缩再发（§7.9）。
                ``None`` 表示不预检。
            summarizer: 摘要回调 ``(messages) -> str``；``None`` 时用「首尾各 200 字」
                的降级摘要（不调 LLM——``memory/`` 不得依赖 ``llm/``）。
            long_term: 长期记忆文本（主轨=经验规则表整段）。拼接进 system，
                **确定性拼接**，因此不破坏 system 字节稳定。
            token_counter: 精确 token 计数回调；``None`` 时用启发式估算。
            summary_max_chars: 摘要字数上限（300）。
            head_chars / tail_chars: 降级摘要每轮保留的头/尾字符数（200/200）。
            max_tool_chars: 单条工具结果的最大字符数（超长截断 + 标注）。
            enable_compression: 消融 ``ABL_NO_CONTEXT_COMPRESSION``：置 False 时
                **关闭全部压缩/裁剪路径**（不裁轮、不摘要、不截断工具结果、
                不做 token 预检），历史消息原样进入上下文。
        """
        self.max_turns = int(max_turns)
        self.max_prompt_tokens = max_prompt_tokens
        self.summarizer = summarizer
        self.long_term = long_term
        self.token_counter = token_counter
        self.summary_max_chars = int(summary_max_chars)
        self.head_chars = int(head_chars)
        self.tail_chars = int(tail_chars)
        self.max_tool_chars = int(max_tool_chars)
        self.enable_compression = bool(enable_compression)

    # ------------------------------------------------------------------ 对外 API
    def build(
        self, *, system: str, memory: Any, task: Any, tools: Any
    ) -> list[dict[str, Any]]:
        """构建最终消息序列。

        Args:
            system: system prompt 正文（逐字节参与 §8.4 的对齐断言）。
            memory: 满足 ``MemoryProtocol`` 的对象；``None`` 表示无记忆。
            task: ``TaskSpec``（用 ``task.render()`` 渲染 user 任务消息）。
            tools: 工具注册表（本类不依赖它的内部结构，仅为满足协议签名）。

        Returns:
            ``[system, (summary), *最近 K 轮, user 任务消息]``。
        """
        system_text = self._system_text(system)
        head: list[dict[str, Any]] = [{"role": "system", "content": system_text}]

        memory_messages: list[dict[str, Any]] = []
        if memory is not None:
            memory_messages = [dict(m) for m in memory.build_messages(task)]

        turns = _group_turns(memory_messages)
        if not self.enable_compression:
            # 消融 ``ABL_NO_CONTEXT_COMPRESSION``：关闭全部压缩/裁剪路径——
            # 历史轮次原样保留，不摘要、不裁轮、不做 token 预检、不截断工具结果。
            keep = list(turns)
            older: list[list[dict[str, Any]]] = []
            summary_message: dict[str, Any] | None = None
            user_message = {"role": "user", "content": self._task_text(task)}
            messages = list(head)
            for turn in keep:
                messages.extend(self._prepare_turn(turn))
            messages.append(user_message)
            return messages
        if self.max_turns > 0:
            keep = turns[-self.max_turns :]
        else:
            keep = []
        older = turns[: len(turns) - len(keep)]

        user_message = {"role": "user", "content": self._task_text(task)}

        # ---- token 预检（§7.9）：超预算就先压缩再发。
        # 优先级 2 要求「当前轮工具结果不可裁」，因此**至少保留最后一轮**：
        # 只把更早的轮次挪进摘要；仍然超预算时靠 _prepare_turn 的截断 + [已截断] 标注兜底。
        while len(keep) > 1 and self._over_budget(head, older, keep, user_message):
            dropped = keep.pop(0)
            older.append(dropped)

        summary_message = self._summary_message(older)

        messages: list[dict[str, Any]] = list(head)
        if summary_message is not None:
            messages.append(summary_message)
        for turn in keep:
            messages.extend(self._prepare_turn(turn))
        messages.append(user_message)
        return messages

    # ------------------------------------------------------------------ 内部
    def _system_text(self, system: str) -> str:
        """system 正文（可确定性地拼接长期记忆块）。"""
        text = system if isinstance(system, str) else str(system)
        if self.long_term:
            return text + "\n\n" + self.long_term
        return text

    def _task_text(self, task: Any) -> str:
        render = getattr(task, "render", None)
        if callable(render):
            return str(render())
        return str(task)

    def _prepare_turn(self, turn: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """轮内消息：tool 结果超长则截断并标注（§7.9 第 2 项）。

        消融 ``ABL_NO_CONTEXT_COMPRESSION``：关闭压缩时**不截断**工具结果。
        """
        prepared: list[dict[str, Any]] = []
        for message in turn:
            item = dict(message)
            content = _content_of(item)
            if (
                self.enable_compression
                and item.get("role") == "tool"
                and len(content) > self.max_tool_chars
            ):
                item["content"] = (
                    content[: self.max_tool_chars] + "…" + TRUNCATION_MARK
                )
            prepared.append(item)
        return prepared

    def _summary_message(
        self, older: Sequence[Sequence[Mapping[str, Any]]]
    ) -> dict[str, Any] | None:
        """把更早的对话摘要成一条消息；没有可摘要的轮返回 None。"""
        if not older:
            return None
        flat: list[dict[str, Any]] = []
        for turn in older:
            flat.extend(dict(m) for m in turn)
        text: str
        if self.summarizer is not None:
            try:
                text = str(self.summarizer(flat))
            except Exception:  # noqa: BLE001 - 摘要失败必须降级，不能炸掉整轮
                text = self._fallback_summary(older)
        else:
            text = self._fallback_summary(older)
        if len(text) > self.summary_max_chars:
            text = text[: self.summary_max_chars] + "…" + TRUNCATION_MARK
        return {"role": "user", "content": f"{SUMMARY_TAG}\n{text}"}

    def _fallback_summary(
        self, older: Sequence[Sequence[Mapping[str, Any]]]
    ) -> str:
        """降级摘要：每轮保留首尾各 200 字（方案 §7.9 第 4 项）。"""
        parts: list[str] = []
        for turn in older:
            text = "\n".join(_content_of(m) for m in turn)
            if len(text) <= self.head_chars + self.tail_chars:
                parts.append(text)
                continue
            head = text[: self.head_chars]
            tail = text[-self.tail_chars :]
            parts.append(f"{head}…{TRUNCATION_MARK}…{tail}")
        return "\n".join(p for p in parts if p)

    def _over_budget(
        self,
        head: Sequence[Mapping[str, Any]],
        older: Sequence[Sequence[Mapping[str, Any]]],
        keep: Sequence[Sequence[Mapping[str, Any]]],
        user_message: Mapping[str, Any],
    ) -> bool:
        if self.max_prompt_tokens is None:
            return False
        messages: list[dict[str, Any]] = list(head)
        summary = self._summary_message(older)
        if summary is not None:
            messages.append(summary)
        for turn in keep:
            messages.extend(dict(m) for m in turn)
        messages.append(dict(user_message))
        return self.estimate(messages) > self.max_prompt_tokens

    # ------------------------------------------------------------------ 计数
    def count_tokens(self, text: str) -> int:
        """单段文本的 token 计数（注入计数器优先，否则启发式）。"""
        if self.token_counter is not None:
            return int(self.token_counter(text))
        return estimate_tokens(text)

    def estimate(self, messages: Sequence[Mapping[str, Any]]) -> int:
        """整条消息序列的 token 估算（只数 content，不数 tools 数组）。"""
        return sum(self.count_tokens(_content_of(m)) for m in messages)
