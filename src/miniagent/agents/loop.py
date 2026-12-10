"""AgentLoop（方案 §7.6）：MiniAgent 的 ReAct 单角色运行时。

单步逻辑严格按方案 §7.6 的 7 步顺序：

1. 构建 messages（system + 记忆 + 任务数据）；
2. 调 LLM → **原样** append 完整 assistant 消息（含 ``reasoning_content`` / ``tool_calls``）；
3. 有 ``tool_calls`` → 并发执行 → **按 tool_call_id 顺序**逐条 append ``role="tool"`` 消息
   （被跳过/超时的调用也必须有一条，占位文案 ``[SKIPPED: <原因>]``）→ 若含
   ``submit_answer``：``accepted=true`` 立即以 ``ok`` 终止；``accepted=false`` 把
   violations 作为该条 tool 消息的内容回灌；
4. 无 ``tool_calls`` → 走 P1 的 6 级 JSON 修复链取候选 record → 用与 ``submit_answer``
   相同的段内规则校验 → 通过则 ``ok`` 结束；失败则 append 一条 ``role="user"`` 的
   ``[VALIDATION_ERROR]`` 反馈并累加 ``validator_retries``；
5. **终止前强制收敛**：``budget.llm_calls_left <= 1`` 时，下一次调用把 ``tool_choice``
   换成具名 ``submit_answer``，预算提示**只能**作为 ``role="user"`` 消息追加
   （**不得**改写 system prompt，否则破坏 §8.4 的 system 字节对齐）；
6. 循环检测：连续 2 次相同 ``(tool_name, args)`` 指纹 → 下一次调用禁用该工具；
   连续 3 次 → ``termination="loop_detected"``；
7. 每个 LLM 调用一个 ``chat {model}`` span、每次工具调用一个 ``execute_tool {tool}`` span，
   整轮一个 ``invoke_agent {role}`` span（父 span）。

S1 阶段的两个「未实现」依赖
--------------------------
``memory``（S2 的 ``memory/``）与 ``ctx``（S2 的 ContextManager）在本分片里**没有实现**，
因此这里用**空对象（null object）**顶替，保证 S1 能独立跑通：

- :class:`NullMemory`：不注入任何消息；
- :class:`NullContextManager`：「system + 一条 user 任务消息」的最简上下文。

S2 落地后由调用方注入真实现，**不需要改本类的签名**。

另外本模块**不 import** ``miniagent.tools``（并行分片，尚未就绪），只对着
:class:`miniagent.interfaces.ToolRegistryProtocol` 编程；
也**不 import** ``miniagent.eval``（harness 契约的 ``gold_import_guard`` 要求
「agent 侧 import 图禁止出现 miniagent.eval」），P1 的 JSON 修复链因此在本地
按文件位置安全加载（见 :func:`_p1_common`）。
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator, Protocol, Sequence, runtime_checkable

from miniagent.agents.roles import RoleSpec, TaskSpec
from miniagent.interfaces import (
    LLMClientProtocol,
    SpanProtocol,
    ToolContextProtocol,
    ToolRegistryProtocol,
    TraceWriterProtocol,
)
from miniagent.segments import validate_segment
from miniagent.tools.schema import normalize_key_value_pairs
from miniagent.trace.context import current_span
from miniagent.vendor_guard import vendor_import_guard
from miniagent.types import (
    AgentResult,
    Budget,
    LLMResponse,
    Termination,
    ToolCall,
    ToolResult,
    Usage,
)

__all__ = [
    "AgentLoop",
    "LoopToolContext",
    "MemoryProtocol",
    "ContextManagerProtocol",
    "NullMemory",
    "NullContextManager",
    "NullTraceWriter",
    "MessageInvariantError",
    "assert_message_invariants",
    "canonical_tools_bytes",
    "validate_record",
    "SUBMIT_TOOL_NAME",
    "SUBMIT_TOOL_CHOICE",
    "BUDGET_HINT",
    "TOOL_ERROR_SUPPRESSED",
    "VALIDATION_ERROR_TAG",
    "SKIPPED_TEMPLATE",
    "DEFAULT_MAX_TOKENS",
]


# ------------------------------------------------------------------ 常量
SUBMIT_TOOL_NAME = "submit_answer"
#: 强制收敛时用的具名 tool_choice（方案 §7.3 / §7.6 第 5 步、契约 ``tool_choice.final_step``）。
SUBMIT_TOOL_CHOICE: dict[str, Any] = {
    "type": "function",
    "function": {"name": SUBMIT_TOOL_NAME},
}
#: 预算耗尽提示（**只能**作为 user 消息追加，禁止改写 system prompt）。
BUDGET_HINT = (
    "[BUDGET] 预算已尽：请立即调用 submit_answer 提交当前最优答案，不要再调用其它工具。"
)
VALIDATION_ERROR_TAG = "[VALIDATION_ERROR]"
SKIPPED_TEMPLATE = "[SKIPPED: {reason}]"
#: ``submit_answer`` 被拒时的回灌模板（固定文案，便于 P3 提取错误回灌通道）。
SUBMIT_REJECT_TEMPLATE = (
    "[VALIDATION_ERROR] submit_answer 未通过校验，未解决问题：\n"
    "{violations}\n"
    "请按上述问题修正参数后重新调用 submit_answer。"
)
#: 纯文本兜底路径的修复提示（方案 §7.6 第 4 步）。
TEXT_FALLBACK_HINT = "你必须调用 submit_answer 提交最终答案，或输出符合 schema 的 JSON 对象。"
#: 消融 ``ABL_NO_TOOL_ERROR_FEEDBACK``：工具失败时回灌给模型的**固定占位文案**
#: （不泄露错误类型与错误详情；消息槽位仍保留，以满足 §7.2 的 tool 消息配对不变量）。
TOOL_ERROR_SUPPRESSED = "[TOOL_ERROR:SUPPRESSED] 工具未返回结果。"
#: LLM 调用的默认 max_tokens（与 harness 契约 trackA 的 sampling.max_tokens 一致）。
DEFAULT_MAX_TOKENS = 512

#: 段内校验规则（角色 → 段、键集合/非空/字母/典故前缀）已下沉到
#: :mod:`miniagent.segments`，与 ``tools/builtin/submit_answer.py`` 共用同一份实现。
#: 本模块只保留薄封装 :func:`validate_record`（补上 idx 核对）。


# ------------------------------------------------------------------ memory / ctx 协议与空对象
@runtime_checkable
class MemoryProtocol(Protocol):
    """记忆（S2 的 ``memory/`` 分片实现）。

    S1 只需要一个「能给出附加消息」的最小形状；S2 落地后由调用方注入真实现。
    """

    def build_messages(self, task: TaskSpec) -> list[dict[str, Any]]: ...


@runtime_checkable
class ContextManagerProtocol(Protocol):
    """上下文构建器（S2 实现），签名与方案 §7.6 第 1 步一致。"""

    def build(
        self, *, system: str, memory: Any, task: TaskSpec, tools: Any
    ) -> list[dict[str, Any]]: ...


@dataclass
class NullMemory:
    """空记忆：不注入任何消息（S1 默认实现）。"""

    def build_messages(self, task: TaskSpec) -> list[dict[str, Any]]:
        return []


@dataclass
class NullContextManager:
    """最简上下文构建：system + 记忆消息 + 一条 user 任务消息。

    S2 的 ContextManager 需要实现方案 §7.9 的裁剪优先级（system 不可裁、
    当前工具结果不可裁、最近 K 轮、摘要压缩、长期记忆），S1 不做裁剪。
    """

    def build(
        self, *, system: str, memory: Any, task: TaskSpec, tools: Any
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        if memory is not None:
            messages.extend(memory.build_messages(task))
        messages.append({"role": "user", "content": task.render()})
        return messages


@dataclass
class NullSpan:
    """空 span：什么都不记录。"""

    span_id: str = "s_null"

    def set_attributes(self, **attrs: Any) -> None:
        return None

    def set_tokens(self, prompt: int, completion: int, cached: int = 0) -> None:
        return None

    def set_cost(self, cost_usd: float) -> None:
        return None

    def set_error(self, error_type: str, message: str) -> None:
        return None

    def set_refs(self, input_ref: str | None = None, output_ref: str | None = None) -> None:
        return None


class NullTraceWriter:
    """空 trace 写入器：不产生任何 span（未接 trace 时使用）。"""

    def start_span(
        self,
        *,
        type: str,
        name: str,
        parent_span_id: str | None = None,
        tags: Sequence[str] = (),
    ) -> NullSpan:
        return NullSpan()

    def end_span(self, span: SpanProtocol, *, status: str = "ok") -> None:
        return None

    def write_content(self, text: str) -> str:
        return ""


# ------------------------------------------------------------------ 工具执行上下文
@dataclass
class LoopToolContext:
    """实现 :class:`miniagent.interfaces.ToolContextProtocol` 的最小上下文。

    工具注册表（S1 的 ``tools/`` 分片）通过 ``ctx.fingerprint_hits`` 做 run 内去重，
    因此本类在每次工具调用**之后**把指纹计数写进来（调用方看到的是「本次之前的次数」）。
    """

    budget: Budget
    item_idx: int | None = None
    role: str = ""
    notes: dict[str, str] = field(default_factory=dict)
    trace_span_id: str | None = None
    fingerprints: dict[str, int] = field(default_factory=dict)
    #: 本题的字词 / 诗句问句：``submit_answer`` 用它做「键集合与问句完全一致」校验
    #: （§7.5 / §20.4）。必须由 harness 从题面注入——模型自己给不出题面，
    #: 缺了这两个字段，工具侧的键集合校验会整段空转。
    qa_words: list[str] = field(default_factory=list)
    qa_sents: list[str] = field(default_factory=list)

    def fingerprint_hits(self, name: str, canonical_args: str) -> int:
        return int(self.fingerprints.get(f"{name}|{canonical_args}", 0))

    def bump(self, name: str, canonical_args: str) -> int:
        """登记一次调用并返回累计次数。"""
        key = f"{name}|{canonical_args}"
        self.fingerprints[key] = self.fingerprints.get(key, 0) + 1
        return self.fingerprints[key]


# ------------------------------------------------------------------ 消息不变量（方案 §7.2）
class MessageInvariantError(AssertionError):
    """消息不变量被破坏（方案 §7.2）。"""


def canonical_tools_bytes(tools: Sequence[dict[str, Any]]) -> bytes:
    """tools 数组的规范化字节（用于断言「同一次 item 运行内字节稳定」）。"""
    return json.dumps(
        list(tools), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def assert_message_invariants(
    messages: Sequence[dict[str, Any]],
    *,
    tools_in_request: bool = False,
    observed_tools: Sequence[Sequence[dict[str, Any]]] | None = None,
) -> None:
    """断言方案 §7.2 的四条消息不变量，违反时抛 :class:`MessageInvariantError`。

    1. 带 ``tool_calls`` 的 assistant 消息后**必须紧跟**每个 ``tool_call_id`` 一条
       ``role="tool"`` 消息（顺序一致，含被跳过/超时的调用）；
    2. ``tool_call_id`` 在同一 messages 序列内唯一；
    3. 带 ``tools`` 的请求里，历史 assistant 消息的 ``reasoning_content`` 不得被置空
       （DeepSeek thinking + tools 会因此 400）；
    4. ``tools`` 数组在同一次 item 运行内字节稳定（``observed_tools`` 传入多次采样）。

    Args:
        messages: 待检查的消息序列。
        tools_in_request: 这次请求是否带 ``tools``（带 tools 时才检查不变量 3）。
        observed_tools: 本次运行里**每一次** LLM 调用实际发送的 tools 数组。

    Raises:
        MessageInvariantError: 任一不变量被破坏。
    """
    seen_ids: set[str] = set()

    # ---- 不变量 2：tool_call_id 全局唯一（逐条扫，不跳过分组）
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise MessageInvariantError(
                f"messages[{index}] 不是 dict：{type(message).__name__}"
            )
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if not call_id:
            raise MessageInvariantError(
                f"messages[{index}] 是 tool 消息但缺少 tool_call_id"
            )
        if call_id in seen_ids:
            raise MessageInvariantError(f"tool_call_id 重复：{call_id!r}（不变量 2）")
        seen_ids.add(call_id)

    # ---- 不变量 1 与 3：配对 + reasoning_content
    for index, message in enumerate(messages):
        role = message.get("role")
        if role != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if calls:
            expected = [str(call.get("id")) for call in calls]
            got: list[str] = []
            cursor = index + 1
            while cursor < len(messages) and messages[cursor].get("role") == "tool":
                got.append(str(messages[cursor].get("tool_call_id")))
                cursor += 1
            if got != expected:
                raise MessageInvariantError(
                    "assistant 的 tool_calls 与后续 tool 消息不配对"
                    f"（不变量 1）：期望 {expected}，实际 {got}"
                )
            continue

        if tools_in_request and "reasoning_content" in message:
            value = message.get("reasoning_content")
            if value is None or not isinstance(value, str):
                raise MessageInvariantError(
                    "带 tools 的请求里 assistant 消息的 reasoning_content 被置空"
                    f"（不变量 3）：{value!r}"
                )

    if observed_tools:
        first = canonical_tools_bytes(observed_tools[0])
        for position, tools in enumerate(observed_tools[1:], start=1):
            if canonical_tools_bytes(tools) != first:
                raise MessageInvariantError(
                    f"tools 数组在第 {position} 次调用时字节不稳定（不变量 4）"
                )


# ------------------------------------------------------------------ 段内校验规则
# 段内规则（原 ``_check_keys`` / ``_validate_task1`` / ``_validate_task2``）已全部下沉到
# :mod:`miniagent.segments`，与 ``tools/builtin/submit_answer.py`` 共用同一份实现，
# 不再在本模块保留副本（副本漂移会让「调了终端工具」与「纯文本兜底」两条路径判定不一致）。


def validate_record(
    record: Any, *, role: str, task: TaskSpec | None = None
) -> list[str]:
    """``submit_answer`` 的**段内** schema 级校验（方案 §7.5 / §7.6 第 4 步）。

    返回 violations 列表；空列表表示通过。

    规则来自 :func:`miniagent.segments.validate_segment`（唯一真源，与
    ``tools/builtin/submit_answer.py`` 共用同一份实现）；本函数只补上 idx 核对。

    Args:
        record: 候选答案对象。
        role: 角色名，决定「本段必须提交哪个字段」。
        task: 题目（用于核对 idx 与键集合）。
    """
    return validate_segment(
        record,
        role=role,
        item=task.item if task is not None else {},
        task_kind=task.task_kind if task is not None else "task1",
        check_idx=True,
    )


# ------------------------------------------------------------------ P1 JSON 修复链（安全加载）
_VENDOR_P1_SRC = Path(__file__).resolve().parents[3] / "vendor" / "p1" / "src"
_P1_MODULES: dict[str, ModuleType] = {}


@contextlib.contextmanager
def _redirect_vendor_mkdir() -> Iterator[None]:
    """import P1 ``common.py`` 期间把副作用关进笼子（mkdir 重定向 + 禁写 ``.pyc``）。

    实现已下沉到 :mod:`miniagent.vendor_guard`（四个加载点共用同一份护栏）；
    本函数只保留名字，避免改动调用点。
    """
    with vendor_import_guard():
        yield


def _p1_common() -> ModuleType:
    """按文件位置加载 P1 的 ``common.py``（只用它的 ``extract_json_object``）。

    为什么不走 ``miniagent.eval.p1_adapter``：harness 契约的 ``gold_import_guard``
    要求「agent 侧 import 图禁止出现 miniagent.eval」。这里复用同一套安全加载
    手法（按文件位置加载 + mkdir 重定向），但不经过 ``miniagent.eval``。
    """
    if "common" in _P1_MODULES:
        return _P1_MODULES["common"]

    src = str(_VENDOR_P1_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)

    cached = sys.modules.get("common")
    if cached is not None:
        file = getattr(cached, "__file__", None)
        if not file or Path(file).resolve().parent != _VENDOR_P1_SRC.resolve():
            # 同名模块来自别处（例如别的包也叫 common）——不能拿它当 P1 用。
            del sys.modules["common"]

    with _redirect_vendor_mkdir():
        module = importlib.import_module("common")

    _P1_MODULES["common"] = module
    return module


def extract_json_object(text: str | None) -> dict[str, Any] | None:
    """P1 的 6 级 JSON 修复链（直接解析 → 去 fence → 去尾逗号 → 中文引号 → 括号切片 → 正则兜底）。

    vendor 缺失或解析失败时返回 ``None``（不抛异常，让上层走校验回灌路径）。
    """
    if not text:
        return None
    try:
        func = _p1_common().extract_json_object
    except Exception:  # pragma: no cover - vendor 缺失时的兜底
        return None
    try:
        obj = func(text)
    except Exception:  # pragma: no cover - P1 修复链自身异常时的兜底
        return None
    return obj if isinstance(obj, dict) else None


# ------------------------------------------------------------------ 运行期状态
@dataclass
class _LoopState:
    """一次 ``run()`` 的可变状态（AgentLoop 实例可复用，故不放实例属性）。"""

    validator_retries: int = 0
    steps: int = 0
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    notes: list[str] = field(default_factory=list)
    last_record: dict[str, Any] | None = None
    disabled_tools: set[str] = field(default_factory=set)
    fingerprint_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    last_fingerprint: tuple[str, str] | None = None
    repeat: int = 0


# ------------------------------------------------------------------ AgentLoop
class AgentLoop:
    """ReAct 单角色运行时（方案 §7.6）。

    构造签名与方案一致；``memory`` / ``ctx`` / ``trace`` 允许省略
    （S1 用空对象实现，S2 注入真实现后**不需要改本类签名**）。
    """

    #: LLM 调用的 max_tokens；可由调用方在实例上覆盖（harness 契约按轨区分）。
    max_tokens: int = DEFAULT_MAX_TOKENS
    #: 是否启用「预算只剩最后 1 次调用时强制 ``tool_choice=submit_answer``」（§7.6 第 5 步）。
    #: 消融 ``ABL_TOOL_CHOICE_AUTO_FINAL`` 把它设为 False。
    force_convergence: bool = True
    #: 消融 ``ABL_TOOL_CHOICE_REQUIRED``：把每次 LLM 调用的 ``tool_choice`` 强制成
    #: ``required``（模型必须发起工具调用）。
    #:
    #: **与强制收敛不互相踩**：预算只剩 1 次调用时，**具名** ``submit_answer``
    #: （契约 ``tool_choice.final_step``）优先级更高——它是契约的硬要求，
    #: ``required`` 只作用于「还不该收敛」的常规调用。
    require_tool_call: bool = False
    #: 消融 ``ABL_NO_TOOL_ERROR_FEEDBACK``：关掉「工具错误结果回灌给模型」。
    #: 关掉后工具失败只回灌固定占位文案（:data:`TOOL_ERROR_SUPPRESSED`），
    #: 不带错误类型与错误详情。``submit_answer`` 的**校验回灌**是另一条通道
    #: （段内校验 / Verifier），**不受**本开关影响。
    feed_tool_errors: bool = True
    #: 消融 ``ABL_STRICT_TOOLS``：tools 数组改用 **strict schema 形态**
    #: （``configs/schemas/submit_answer_taskN.strict.json``），并让客户端走
    #: DeepSeek 的 beta base_url（``tracks.yaml`` 的 ``strict_base_url``）。
    #:
    #: **只影响本臂**：默认 False ⇒ tools 数组与既有 run 逐字节相同。
    strict_tools: bool = False

    def __init__(
        self,
        *,
        llm: LLMClientProtocol,
        tools: ToolRegistryProtocol,
        role: RoleSpec,
        memory: MemoryProtocol | None = None,
        ctx: ContextManagerProtocol | None = None,
        trace: TraceWriterProtocol | None = None,
        budget: Budget,
        parent_span_id: str | None = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._role = role
        self._memory: Any = memory if memory is not None else NullMemory()
        self._ctx: Any = ctx if ctx is not None else NullContextManager()
        self._trace: Any = trace if trace is not None else NullTraceWriter()
        self._budget = budget
        #: ``invoke_agent {role}`` span 的**兜底** parent（通常是 item 级根 span）。
        #:
        #: 若当前 task 里正好在跑某个 Supervisor 图节点（``invoke_workflow {node}``），
        #: 那条节点 span 更精确，会**优先**于本值（见 ``miniagent.trace.context``）。
        self._parent_span_id = parent_span_id
        #: 最近一次 ``run()`` 的完整消息序列（调试与 §8.4 的 LG2 对照用）。
        #: 实例可并发跑多条 item，因此这只是「最近一次」的快照，不是并发安全的容器。
        self.last_messages: list[dict[str, Any]] = []
        #: 最近一次 ``run()`` 里**本轮新增**的消息（= 本轮初始构建之后追加的那些）。
        #:
        #: 写回短期记忆时**只**用它：``last_messages`` 含有 memory 注入的历史，
        #: 直接回写会让角色桶在「回灌重试」时**每重试一次就翻一倍**（重复内容把
        #: ContextManager 的 K=4 窗口占满、挤掉本该保留的不同轮次）。
        #: LG2 侧用同一口径记账（见 ``lgbaseline/lg2.py`` 的 ``_run_react``）。
        self.last_new_messages: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ 对外 API
    async def run(self, task: TaskSpec, *, max_llm_calls: int) -> AgentResult:
        """跑完一个角色。

        Args:
            task: 本次运行的输入。
            max_llm_calls: 本次运行的 LLM 调用上限（与 role / budget 的上限取最小值）。

        Returns:
            AgentResult：``termination`` 取值见模块文档；失败时 ``degraded=True``
            并保留最后候选（``record``）。
        """
        role = self._role
        budget = self._budget
        limit = self._effective_limit(max_llm_calls)

        messages = self._build_messages(task)
        #: 本轮初始构建之后新增的消息的起点（写回记忆时只回写 ``messages[base_len:]``）。
        base_len = len(messages)
        tool_specs = self._tool_specs()
        tool_ctx = self._make_tool_context(task)
        state = _LoopState()

        agent_span = self._trace.start_span(
            type="agent",
            name=f"invoke_agent {role.name}",
            # parent 优先取「当前正在跑的 Supervisor 节点 span」，否则退回调用方给的
            # 兜底 parent（item 级根 span）。两者都没有 → 顶层 span（不报错）。
            parent_span_id=current_span() or self._parent_span_id,
            tags=("miniagent",),
        )
        agent_span.set_attributes(
            **{
                "miniagent.role": role.name,
                "miniagent.toolset_id": role.toolset_id,
                "miniagent.task_id": task.task_id,
            }
        )

        try:
            while True:
                # ---- 预算前置检查（§7.11）
                exceeded = budget.exceeded()
                if exceeded is not None:
                    state.notes.append(f"预算超限终止：{exceeded}")
                    return self._finish(
                        agent_span, state, ok=False, termination=exceeded, status="error"
                    )
                if budget.llm_calls >= limit:
                    state.notes.append(
                        f"达到 LLM 调用上限：{budget.llm_calls}/{limit}"
                    )
                    return self._finish(
                        agent_span,
                        state,
                        ok=False,
                        termination="max_llm_calls",
                        status="error",
                    )

                # ---- 强制收敛（§7.6 第 5 步）：预算提示只能是 user 消息
                llm_calls_left = min(budget.llm_calls_left, limit - budget.llm_calls)
                forced = llm_calls_left <= 1 and bool(getattr(self, "force_convergence", True))
                if forced:
                    # 契约 ``tool_choice.final_step``：预算只剩 1 次时用具名 submit_answer。
                    tool_choice: str | dict[str, Any] = SUBMIT_TOOL_CHOICE
                elif bool(getattr(self, "require_tool_call", False)):
                    tool_choice = "required"
                else:
                    tool_choice = "auto"
                if forced:
                    messages.append({"role": "user", "content": BUDGET_HINT})
                    state.notes.append(
                        "强制收敛：预算只剩最后 1 次 LLM 调用，已切换 tool_choice=submit_answer"
                    )

                # ---- 调 LLM
                state.steps += 1
                llm_span = self._start_llm_span(agent_span, state.steps)
                # prompt / response 全文外置到 content sidecar（§7.10）。
                #
                # **llm span 去重的取舍（重要）**：``LLMClient`` 内部也有一份
                # 「``chat {model}``」span 的代码路径，但运行器**不**把真实
                # ``TraceWriter`` 交给客户端（客户端拿的是 ``NullTraceWriter``），
                # 因此**只有本类这一条 llm span 落盘**。若将来把真实 writer 传给
                # 客户端，一次 LLM 调用会出现**两条** llm span（重复计数）。
                # 本类这条 span 额外负责写 content sidecar：``input_ref`` = 实际
                # 发出去的 messages + tools + tool_choice + max_tokens，
                # ``output_ref`` = 模型返回的 assistant 消息。
                llm_span.set_refs(
                    input_ref=self._write_content(
                        json.dumps(
                            {
                                "messages": messages,
                                "tools": tool_specs,
                                "tool_choice": tool_choice,
                                "max_tokens": self.max_tokens,
                            },
                            ensure_ascii=False,
                            default=str,
                        )
                    )
                )
                budget.llm_calls += 1
                try:
                    response = await self._llm.complete(
                        messages,
                        tools=tool_specs,
                        tool_choice=tool_choice,
                        max_tokens=self.max_tokens,
                        # 消融 ``ABL_STRICT_TOOLS``：让客户端把 tools 换成 strict 形态
                        # 并走 beta base_url。默认不传（既有 run 的请求体逐字节不变）。
                        **({"strict_tools": True} if getattr(self, "strict_tools", False) else {}),
                    )
                except asyncio.CancelledError:
                    self._trace.end_span(llm_span, status="cancelled")
                    raise
                except Exception as exc:  # noqa: BLE001 - 归一化成 llm_error
                    llm_span.set_error(type(exc).__name__, str(exc))
                    self._trace.end_span(llm_span, status="error")
                    state.notes.append(f"llm_error: {type(exc).__name__}: {exc}")
                    return self._finish(
                        agent_span, state, ok=False, termination="llm_error", status="error"
                    )
                self._end_llm_span(llm_span, response, state.steps)
                budget.add_usage(response.usage)
                state.usage = state.usage + response.usage

                # ---- 原样回灌完整 assistant 消息（含 reasoning_content / tool_calls）
                messages.append(response.message)

                if response.tool_calls:
                    results = await self._execute_tools(
                        response.tool_calls, tool_ctx, agent_span, state
                    )
                    state.tool_calls += len(response.tool_calls)
                    budget.tool_calls += len(response.tool_calls)

                    tool_messages = [
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": self._tool_content(result),
                        }
                        for call, result in zip(response.tool_calls, results)
                    ]

                    # ---- submit_answer 判定（§7.6 第 3 步）
                    submit_index: int | None = None
                    for index, (call, result) in enumerate(
                        zip(response.tool_calls, results)
                    ):
                        if call.name != SUBMIT_TOOL_NAME:
                            continue
                        accepted, violations = self._extract_accepted(result)
                        if accepted:
                            messages.extend(tool_messages)
                            record = self._record_from_call(call)
                            state.last_record = record
                            return self._finish(
                                agent_span,
                                state,
                                ok=True,
                                termination="ok",
                                record=record,
                            )
                        submit_index = index
                    if submit_index is not None:
                        # accepted=false → violations 作为该条 tool 消息的内容回灌
                        tool_messages[submit_index]["content"] = self._submit_reject_content(
                            violations, results[submit_index]
                        )
                    messages.extend(tool_messages)

                    # ---- 循环检测（§7.6 第 6 步）
                    if self._track_fingerprints(response.tool_calls, tool_ctx, state):
                        state.notes.append("循环检测：连续 3 次相同工具调用，终止")
                        return self._finish(
                            agent_span,
                            state,
                            ok=False,
                            termination="loop_detected",
                            record=state.last_record,
                            status="error",
                        )
                    continue

                # ---- 无 tool_calls：纯文本 JSON 兜底（§7.6 第 4 步）
                record = extract_json_object(response.content)
                if record is None:
                    violations = ["回复中找不到可解析的 JSON 对象。"]
                    unparsable = True
                else:
                    violations = validate_record(record, role=role.name, task=task)
                    unparsable = False
                    state.last_record = record

                if not violations:
                    return self._finish(
                        agent_span,
                        state,
                        ok=True,
                        termination="ok",
                        record=record,
                    )

                state.validator_retries += 1
                if state.validator_retries > role.max_validator_retries:
                    state.notes.append(
                        f"校验重试耗尽：{state.validator_retries} 次"
                    )
                    return self._finish(
                        agent_span,
                        state,
                        ok=False,
                        termination="validator_exhausted",
                        record=state.last_record,
                        status="error",
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": self._validation_feedback(
                            violations, unparsable=unparsable
                        ),
                    }
                )
        except asyncio.CancelledError:
            self._trace.end_span(agent_span, status="cancelled")
            raise
        finally:
            self.last_messages = list(messages)
            # 本轮**新增**的消息（不含 memory 注入的历史）：写回短期记忆只用它，
            # 否则回灌重试时角色桶会重复膨胀（见 supervisor 的调用点）。
            self.last_new_messages = list(messages[base_len:])
            # 不变量自检：带 tools 的请求里消息结构必须合法（否则下一次请求会被后端 400）
            assert_message_invariants(messages, tools_in_request=bool(tool_specs))

    # ------------------------------------------------------------------ 内部工具
    def _effective_limit(self, max_llm_calls: int) -> int:
        """本次运行的 LLM 调用上限：run 参数、角色上限、预算上限三者取最小。"""
        candidates = [
            int(max_llm_calls),
            int(self._role.max_llm_calls),
            int(self._budget.max_llm_calls),
        ]
        return max(1, min(candidates))

    def _build_messages(self, task: TaskSpec) -> list[dict[str, Any]]:
        """第 1 步：构建 messages。"""
        built = self._ctx.build(
            system=self._role.system_prompt,
            memory=self._memory,
            task=task,
            tools=self._tools,
        )
        return list(built)

    def _tool_specs(self) -> list[dict[str, Any]]:
        """发给模型的 tools 数组（按角色过滤；**整轮只算一次**，保证字节稳定）。

        消融 ``ABL_STRICT_TOOLS``：改用 strict 形态（``openai_specs(strict=True)``）。
        """
        strict = bool(getattr(self, "strict_tools", False))
        specs = list(self._tools.openai_specs(role=self._role.name, strict=strict))
        allowed = set(self._role.allowed_tools)
        if allowed:
            specs = [spec for spec in specs if _spec_name(spec) in allowed]
        return specs

    def _make_tool_context(self, task: TaskSpec) -> LoopToolContext:
        item = task.item if isinstance(task.item, dict) else {}
        return LoopToolContext(
            budget=self._budget,
            item_idx=task.item_idx,
            role=self._role.name,
            notes={},
            trace_span_id=None,
            qa_words=[str(x) for x in (item.get("qa_words") or [])],
            qa_sents=[str(x) for x in (item.get("qa_sents") or [])],
        )

    # ------------------------------------------------------------------ span
    def _write_content(self, text: str) -> str:
        """把全文写进 content sidecar，返回引用（trace 不支持时返回空串）。

        ``NullTraceWriter`` 与单测里的假 trace 都实现了 ``write_content``，
        这里再兜一层 ``getattr``：没有该方法的 trace 不得让整轮跑挂。
        """
        writer = getattr(self._trace, "write_content", None)
        if writer is None:
            return ""
        try:
            return str(writer(text))
        except Exception:  # noqa: BLE001 - 落盘失败不得影响推理结果
            return ""

    def _start_llm_span(self, agent_span: SpanProtocol, step: int) -> SpanProtocol:
        model = str(getattr(self._llm, "model", "") or "unknown")
        span = self._trace.start_span(
            type="llm",
            name=f"chat {model}",
            parent_span_id=getattr(agent_span, "span_id", None),
            tags=("miniagent",),
        )
        span.set_attributes(
            **{
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model,
                "miniagent.role": self._role.name,
                "miniagent.step": step,
            }
        )
        provider = getattr(self._llm, "provider", None)
        if provider:
            span.set_attributes(**{"gen_ai.provider.name": str(provider)})
        return span

    def _end_llm_span(self, span: SpanProtocol, response: LLMResponse, step: int) -> None:
        model = str(getattr(self._llm, "model", "") or "unknown")
        if response.model and response.model != model:
            # 具体实现里 span.name 可变；协议没保证，失败就保留 hint 名字
            with contextlib.suppress(Exception):
                span.name = f"chat {response.model}"  # type: ignore[attr-defined]
        span.set_attributes(
            **{
                "gen_ai.response.model": response.model,
                "gen_ai.response.id": response.response_id or "",
                "gen_ai.response.finish_reasons": [response.finish_reason],
                "miniagent.step": step,
            }
        )
        span.set_tokens(
            prompt=response.usage.prompt_tokens,
            completion=response.usage.completion_tokens,
            cached=response.usage.cached_tokens,
        )
        span.set_cost(response.usage.cost_usd)
        # response 全文外置（与 input_ref 配对；面板的「查看 prompt/输出」用它）。
        span.set_refs(
            output_ref=self._write_content(
                json.dumps(response.message, ensure_ascii=False, default=str)
            )
        )
        self._trace.end_span(span, status="ok")

    # ------------------------------------------------------------------ 工具执行
    async def _execute_tools(
        self,
        calls: Sequence[ToolCall],
        ctx: LoopToolContext,
        agent_span: SpanProtocol,
        state: _LoopState,
    ) -> list[ToolResult]:
        """并发执行工具调用；**结果按调用顺序**返回（对齐 tool_call_id 顺序）。"""

        async def run_one(call: ToolCall) -> ToolResult:
            span = self._trace.start_span(
                type="tool",
                name=f"execute_tool {call.name}",
                parent_span_id=getattr(agent_span, "span_id", None),
                tags=("miniagent",),
            )
            span.set_attributes(
                **{
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": call.name,
                    "gen_ai.tool.call.id": call.id,
                    "miniagent.role": self._role.name,
                }
            )
            raw_args = call.arguments if call.arguments is not None else call.arguments_raw
            if call.name in state.disabled_tools:
                # 被禁用的工具：不执行，但仍记一条 span 与一条配对的 tool 消息
                reason = f"工具 {call.name} 因重复调用被禁用"
                result = ToolResult(
                    ok=False,
                    content=reason,
                    error_kind="SKIPPED",
                    meta={"reason": reason},
                )
                span.set_attributes(**{"miniagent.tool.error_kind": result.error_kind})
                self._trace.end_span(span, status="ok")
                return result
            try:
                result = await self._tools.run(call.name, raw_args, ctx=ctx)
            except asyncio.CancelledError:
                self._trace.end_span(span, status="cancelled")
                raise
            except asyncio.TimeoutError as exc:
                result = ToolResult(
                    ok=False,
                    content=(
                        f"[TOOL_ERROR:TIMEOUT] 工具 {call.name} 超时：{exc}。"
                        "该工具未完成，请换策略。"
                    ),
                    error_kind="TIMEOUT",
                )
            except Exception as exc:  # noqa: BLE001 - 注册表理论上不抛，这里兜底
                result = ToolResult(
                    ok=False,
                    content=(
                        f"[TOOL_ERROR:RUNTIME_ERROR] 工具 {call.name} 执行失败："
                        f"{type(exc).__name__}: {exc}"
                    ),
                    error_kind="RUNTIME_ERROR",
                )
            span.set_attributes(**{"miniagent.tool.error_kind": result.error_kind})
            failed = not result.ok and result.error_kind != "SKIPPED"
            if failed:
                span.set_error(result.error_kind, result.content)
            self._trace.end_span(span, status="error" if failed else "ok")
            return result

        # gather 保序：并发执行但按 tool_call 顺序回填（§7.6「并发乱序」边界）
        return list(await asyncio.gather(*(run_one(call) for call in calls)))

    def _track_fingerprints(
        self,
        calls: Sequence[ToolCall],
        ctx: LoopToolContext,
        state: _LoopState,
    ) -> bool:
        """更新指纹计数；返回是否触发 ``loop_detected``。

        规则（§7.6 第 6 步）：**连续** 2 次相同 ``(tool_name, args)`` → 禁用该工具
        （下一次调用不再执行，只回灌 ``[SKIPPED: ...]``）；连续 3 次 → 终止。

        注：禁用**不**改 tools 数组（方案 §7.2 不变量 4 要求同一次 item 运行内
        tools 字节稳定），只在执行层跳过。
        """
        loop_hit = False
        for call in calls:
            fingerprint = (
                call.name,
                canonical_args(
                    call.arguments if call.arguments is not None else call.arguments_raw
                ),
            )
            state.fingerprint_counts[fingerprint] = (
                state.fingerprint_counts.get(fingerprint, 0) + 1
            )
            ctx.bump(fingerprint[0], fingerprint[1])

            if fingerprint == state.last_fingerprint:
                state.repeat += 1
            else:
                state.last_fingerprint = fingerprint
                state.repeat = 1

            if state.repeat == 2 and call.name not in state.disabled_tools:
                state.disabled_tools.add(call.name)
                state.notes.append(
                    f"工具 {call.name} 连续 2 次相同调用：下一次调用禁用该工具"
                )
            elif state.repeat >= 3:
                loop_hit = True
        return loop_hit

    # ------------------------------------------------------------------ 结果装配
    def _tool_content(self, result: ToolResult) -> str:
        """tool 消息正文；被跳过的调用用 ``[SKIPPED: <原因>]`` 占位。

        消融 ``ABL_NO_TOOL_ERROR_FEEDBACK``：工具执行失败时**不回灌错误结果**，
        只给固定占位文案 :data:`TOOL_ERROR_SUPPRESSED`（消息槽位保留，
        以满足 §7.2 的 tool 消息配对不变量）。
        """
        if result.error_kind == "SKIPPED":
            reason = str(result.meta.get("reason") or result.content or "工具被跳过").strip()
            if reason.startswith("[SKIPPED:"):
                return reason
            return SKIPPED_TEMPLATE.format(reason=reason)
        if not bool(getattr(self, "feed_tool_errors", True)) and not result.ok:
            return TOOL_ERROR_SUPPRESSED
        return result.content

    @staticmethod
    def _submit_reject_content(violations: Sequence[str], result: ToolResult) -> str:
        items = [str(item).strip() for item in violations if str(item).strip()]
        if not items:
            items = [
                f"error_kind={result.error_kind}",
                str(result.content)[:200],
            ]
        body = "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1))
        return SUBMIT_REJECT_TEMPLATE.format(violations=body)

    @staticmethod
    def _extract_accepted(result: ToolResult) -> tuple[bool, list[str]]:
        """从 ``submit_answer`` 的结果里取 ``(accepted, violations)``。

        兼容三种形态：``meta`` 里带 ``accepted``；``content`` 是 JSON；
        兜底用 ``result.ok``。
        """
        meta = result.meta or {}
        if "accepted" in meta:
            violations = meta.get("violations") or []
            return bool(meta["accepted"]), [str(item) for item in violations]

        payload = extract_json_object(result.content)
        if isinstance(payload, dict) and "accepted" in payload:
            violations = payload.get("violations") or []
            return bool(payload.get("accepted")), [str(item) for item in violations]

        if result.ok:
            return True, []
        return False, [f"error_kind={result.error_kind}", str(result.content)[:200]]

    @staticmethod
    def _record_from_call(call: ToolCall) -> dict[str, Any] | None:
        record: dict[str, Any] | None = None
        if isinstance(call.arguments, dict):
            record = dict(call.arguments)
        else:
            try:
                parsed = json.loads(call.arguments_raw)
            except (TypeError, ValueError):
                return None
            record = parsed if isinstance(parsed, dict) else None
        if record is None:
            return None
        # 消融 ``ABL_STRICT_TOOLS``：strict 形态下「问句→释义」映射是
        # ``[{key,value}]`` 数组（§20.4），必须归一化回 dict，否则整条记录
        # 会被 Verifier 判成「不是对象」并一路重试到预算耗尽。
        #
        # **只处理 list**：LLM-facing 形态（既有全部 run）本来就是 dict，
        # 原样保留 → 既有 run 的记录逐字节不变。
        for key in ("ans_qa_words", "ans_qa_sents"):
            value = record.get(key)
            if isinstance(value, list):
                record[key] = normalize_key_value_pairs(value)
        return record

    @staticmethod
    def _validation_feedback(violations: Sequence[str], *, unparsable: bool) -> str:
        body = "\n".join(
            f"{index}. {item}" for index, item in enumerate(violations, 1)
        )
        hint = TEXT_FALLBACK_HINT if unparsable else "请按上述问题修正后重新提交。"
        return (
            f"{VALIDATION_ERROR_TAG} 提交的答案未通过校验，未解决问题：\n{body}\n"
            f"修复提示：{hint}"
        )

    def _finish(
        self,
        agent_span: SpanProtocol,
        state: _LoopState,
        *,
        ok: bool,
        termination: Termination,
        record: dict[str, Any] | None = None,
        status: str = "ok",
    ) -> AgentResult:
        self._trace.end_span(agent_span, status=status)
        return AgentResult(
            ok=ok,
            record=record,
            termination=termination,
            degraded=not ok,
            steps=state.steps,
            tool_calls=state.tool_calls,
            usage=state.usage,
            notes=list(state.notes),
        )


# ------------------------------------------------------------------ 小工具
def _spec_name(spec: dict[str, Any]) -> str:
    """OpenAI function spec 的工具名。"""
    function = spec.get("function") or {}
    return str(function.get("name") or spec.get("name") or "")


def canonical_args(args: Any) -> str:
    """工具参数的规范化形式（用于指纹比较）。"""
    try:
        return json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - 极端参数
        return str(args)
