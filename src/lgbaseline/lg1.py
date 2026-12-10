"""LG1：**LangChain 预置 agent 工厂**对照实现（方案 §8.2 / §8.4）。

LG1 回答的问题是「**用现成 agent 工厂能拿到什么**」：直接用
``langchain.agents.create_agent``（**不是** ``create_deep_agent``——后者预装摘要/记忆/
子 agent，会污染对照），把 MiniAgent 的同一份 system prompt 与同一批工具接进去，
然后在**同一套 harness 契约**下跑。

**已知的不对称（必须如实记录）**
--------------------------------
``create_agent`` 会**自己**把 tool 对象绑给模型（``model.bind_tools(tools)``），
因此**模型侧 tools 数组是由 LangChain 从 tool 对象派生的**（``convert_to_openai_tool``），
而 MiniAgent 发的模型侧数组是 :func:`lgbaseline.base.openai_tools`（注册表里的
``llm_schema`` 原样）。两者**不逐字节相同** → **LG1 的 ``tools_sha256`` 与 MiniAgent 不同**。

这不是 bug，而是「用现成工厂」的固有代价：
:func:`derived_tools_fingerprint` 把两份哈希都算出来写进结果记录，报告里必须引用它。
**LG2 才是拓扑受控的公平对照**（§8.2），LG1 只回答「现成工厂能给什么」。

其它对齐点（§8.4）：

- **采样**：从 ``configs/harness_contract.json`` 的 ``sampling.trackA`` 读
  （temperature 0.2 / max_tokens 512 / seed per-run），两侧只读这一份文件。
- **预算**：「最大步数」= **LLM 调用次数**。用 item 级**全局 LLM 调用计数器**
  （:class:`_BudgetMiddleware`）在第 ``max_llm_calls`` 次之后跳到 END；
  ``recursion_limit`` 只是兜底（``4 * max_llm_calls``），不当作预算。
- **工具错误**：:class:`_ToolErrorMiddleware` 把意外异常渲染成与 MiniAgent
  **逐字节相同**的 ``[TOOL_ERROR:<kind>]`` 模板（复用
  :func:`lgbaseline.base.tool_error_renderer`），绝不出现 LangGraph 默认的 ``"Error: ..."``。
- **终止工具**：``submit_answer`` 仍是唯一的正规提交路径（**不用**
  ``create_agent`` 的 ``response_format``——它可能多一次 LLM 调用）。
- **观测**：复用 :mod:`lgbaseline.observability`，LangChain 回调事件被翻译成
  与 MiniAgent **同构**的 span，写进同一个 ``TraceWriter``。

依赖方向：只依赖 ``lgbaseline.base`` / ``lgbaseline.observability`` /
``miniagent.tools`` / ``miniagent.agents.roles`` / ``miniagent.agents.loop``（**仅纯常量**：
``SUBMIT_TOOL_NAME`` / ``SUBMIT_TOOL_CHOICE`` / ``BUDGET_HINT``）/ ``miniagent.types`` /
``miniagent.trace``；**不得** import ``miniagent.eval``（金标隔离）。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from lgbaseline.base import (
    LGRunResult,
    langchain_tools,
    openai_tools,
    system_prompt,
    tool_error_renderer,
)
from lgbaseline.observability import LGTraceCallbackHandler
from miniagent.agents.loop import BUDGET_HINT, SUBMIT_TOOL_CHOICE, SUBMIT_TOOL_NAME
from miniagent.agents.roles import TaskSpec
from miniagent.tools.context import ToolContext
from miniagent.tools.registry import ToolRegistry
from miniagent.trace import NullTraceWriter, TraceWriter
from miniagent.types import Budget

__all__ = [
    "LG1Config",
    "LG_CONTRACT_PATH",
    "SUBMIT_TOOL_NAME",
    "build_lg1_agent",
    "build_chat_model",
    "config_from_contract",
    "derived_tools_fingerprint",
    "load_contract",
    "resolve_track_endpoint",
    "run_lg1",
]

#: harness 契约文件（方案 §8.3：两套框架都只能读这一份）。
LG_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "configs" / "harness_contract.json"

#: 终端工具名与最后一步的 ``tool_choice`` 都直接取自 MiniAgent（单一真源）。
#: 与 ``lg2`` 一样允许 import ``miniagent.agents`` 的纯常量/纯函数：它们决定**发给模型的字节**，
#: 各自硬编码一份必然漂移，漂移会让 §8.4 的「prompt token ≤2%」契约失效。
#: 这些模块都不 import ``miniagent.eval``，不违反金标隔离。
SUBMIT_TOOL_NAME = SUBMIT_TOOL_NAME


# ------------------------------------------------------------------ 契约与配置
def load_contract(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """读 harness 契约（§8.3）。"""
    target = Path(path) if path is not None else LG_CONTRACT_PATH
    return json.loads(target.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class LG1Config:
    """LG1 的一次运行配置（字段口径与 harness 契约一致）。"""

    role: str
    task_kind: str = "task1"
    model: str = "qwen2.5-7b"
    provider: str = "vllm"
    base_url: str = ""
    api_key_env: str | None = None
    temperature: float = 0.2
    max_tokens: int = 512
    seed: int | None = None
    max_llm_calls: int = 12
    max_tool_calls: int = 24
    max_prompt_tokens: int = 200_000
    max_cost_usd: float = 1.0
    max_wall_seconds: int = 300
    #: 最后一步追加的**用户消息**预算提示（契约 ``tool_choice.final_step_rule``：
    #: 「预算提示只能作为 role=user 消息追加，禁止改写 system prompt」）。
    #: 缺省直接用 MiniAgent 的同一句常量 :data:`miniagent.agents.loop.BUDGET_HINT`，
    #: 保证两侧最后一步的消息逐字节一致（此前缺省是 ``None``，会导致 LG1 少一条提示）。
    budget_hint: str | None = BUDGET_HINT
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def recursion_limit(self) -> int:
        """``recursion_limit`` 只是**兜底**，不是预算（§8.4：``4 * max_llm_calls``）。"""
        return 4 * int(self.max_llm_calls)


def resolve_track_endpoint(
    *,
    track: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
) -> tuple[str, str, str | None]:
    """解出 ``(base_url, model, api_key_env)``——**凭证只给环境变量名**（§1.4）。

    **副轨 B 不再需要 ``DEEPSEEK_BASE_URL``**：base_url / model / api_key_env 全部
    取自 :func:`miniagent.llm.client.backend_from_tracks`（``configs/tracks.yaml`` 的
    语义），与 MiniAgent 自己的 B 轨后端**同源**——此前 LG1/LG2 只认
    ``DEEPSEEK_BASE_URL``，缺该变量时 ``base_url`` 为空 → ``ChatOpenAI`` 落到
    OpenAI 官方端点 → 每次调用 ``llm_error``（45/45 全灭）。

    轨 A 的行为**完全不变**：仍读 ``P2_VLLM_BASE_URL`` / ``P2_VLLM_MODEL`` /
    ``P2_VLLM_API_KEY``（缺省留空 → 由 vLLM 侧的约定补齐）。

    优先级：显式入参 > 环境变量 > ``tracks.yaml`` 语义（仅 B 轨有默认值）。
    """
    if track == "trackA":
        return (
            base_url or os.environ.get("P2_VLLM_BASE_URL", ""),
            model or os.environ.get("P2_VLLM_MODEL", "qwen2.5-7b"),
            api_key_env or "P2_VLLM_API_KEY",
        )

    from miniagent.llm.client import backend_from_tracks

    resolved_model = model or "deepseek-v4-pro"
    backend = backend_from_tracks("B", model=resolved_model)
    return (
        base_url or os.environ.get("DEEPSEEK_BASE_URL", "") or backend.base_url,
        resolved_model,
        api_key_env or backend.api_key_env,
    )


def config_from_contract(
    *,
    role: str,
    task_kind: str = "task1",
    seed: int | None = None,
    track: str = "trackA",
    contract: dict[str, Any] | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
) -> LG1Config:
    """按 harness 契约生成 :class:`LG1Config`（采样与预算都来自契约，不硬编码）。

    **凭证只从环境变量读**（§1.4）：这里只记录**环境变量名**，不读值、更不落盘。
    轨 A 的环境变量名与 :mod:`miniagent.llm.client` 一致（``P2_VLLM_*``），
    轨 B 用 ``DEEPSEEK_API_KEY``；B 轨的 ``base_url`` / ``model`` 也与 MiniAgent
    **同源**（见 :func:`resolve_track_endpoint`），**不再要求** ``DEEPSEEK_BASE_URL``。
    """
    data = contract if contract is not None else load_contract()
    sampling = (data.get("sampling") or {}).get(track) or {}
    limits = data.get("max_llm_calls") or {}
    budget = data.get("budget") or {}
    is_track_a = track == "trackA"
    resolved_base_url, resolved_model, resolved_key_env = resolve_track_endpoint(
        track=track,
        model=model or (data.get("model") or {}).get(track, None),
        base_url=base_url,
        api_key_env=api_key_env,
    )
    return LG1Config(
        role=role,
        task_kind=task_kind,
        model=resolved_model,
        provider="vllm" if is_track_a else "deepseek",
        base_url=resolved_base_url,
        api_key_env=resolved_key_env,
        temperature=float(sampling.get("temperature", 0.2)),
        max_tokens=int(sampling.get("max_tokens", 512)),
        seed=seed,
        max_llm_calls=int(limits.get(task_kind, 12)),
        max_tool_calls=int(budget.get("max_tool_calls", 24)),
        max_prompt_tokens=int(budget.get("max_prompt_tokens", 200_000)),
        max_cost_usd=float(budget.get("max_cost_usd", 1.0)),
        max_wall_seconds=int(budget.get("max_wall_seconds", 300)),
    )


# ------------------------------------------------------------------ 模型
def build_chat_model(config: LG1Config) -> Any:
    """按契约的采样参数造 ``ChatOpenAI``。

    **凭证只从环境变量读**（方案 §1.4）：``config.api_key_env`` 指向的环境变量没有值时，
    沿用 vLLM 的 ``EMPTY`` 约定；代码与文档里不出现任何凭证。
    """
    from langchain_openai import ChatOpenAI

    api_key = os.environ.get(config.api_key_env or "", "") or "EMPTY"
    kwargs: dict[str, Any] = {
        "model": config.model,
        "api_key": api_key,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.base_url:
        kwargs["base_url"] = config.base_url
    if config.seed is not None:
        kwargs["seed"] = int(config.seed)
    return ChatOpenAI(**kwargs)


# ------------------------------------------------------------------ 工具指纹
def _canonical(tools: Sequence[dict[str, Any]]) -> bytes:
    """tools 数组的规范化字节（与 MiniAgent 的 ``canonical_tools_bytes`` 同口径）。"""
    return json.dumps(
        list(tools), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def derived_tools_fingerprint(
    registry: ToolRegistry, *, role: str, ctx_factory: Any
) -> dict[str, Any]:
    """算出**两份**模型侧 tools 数组的指纹——这是 LG1 已知不对称的证据。

    - ``miniagent_sha256``：:func:`lgbaseline.base.openai_tools`（注册表 ``llm_schema`` 原样）；
    - ``langchain_derived_sha256``：LangChain 从 tool 对象派生的那份
      （``convert_to_openai_tool``，与 ``ChatOpenAI.bind_tools`` 内部一致）。

    两者**必然不同**（派生源不同：注册表 schema vs pydantic 参数模型），
    报告里必须写明这一点。
    """
    mini = openai_tools(registry, role=role)
    derived = [
        convert_to_openai_tool(tool)
        for tool in langchain_tools(registry, role=role, ctx_factory=ctx_factory)
    ]
    return {
        "miniagent_sha256": hashlib.sha256(_canonical(mini)).hexdigest(),
        "langchain_derived_sha256": hashlib.sha256(_canonical(derived)).hexdigest(),
        "identical": _canonical(mini) == _canonical(derived),
        "miniagent_tools": mini,
        "langchain_derived_tools": derived,
    }


# ------------------------------------------------------------------ 中间件
class _ControlMiddleware(AgentMiddleware):
    """LG1 的**终止与预算**控制（把 ``create_agent`` 的默认循环对齐到 MiniAgent 的语义）。

    两件事：

    1. **item 级全局 LLM 调用计数器**（§8.4：两侧都必须有，不能拿 ``recursion_limit``
       当预算）。第 ``limit`` 次调用之后跳到 END——因此**恰好**在第 ``limit`` 次
       LLM 调用后停止（契约测试：两侧都在第 12 次 / 第 8 次 LLM 调用后停下）。
    2. **终端工具立即收敛**：MiniAgent 在 ``submit_answer`` 被接受（``accepted: true``）
       时**立刻**终止；``create_agent`` 没有「终端工具」概念，会再问一次模型。
       这里在下一次模型调用前检查消息里有没有被接受的 ``submit_answer``，有就跳到 END，
       否则 LG1 会比 MiniAgent 多花一次 LLM 调用（对照就不公平了）。
    """

    def __init__(self, limit: int, *, budget_hint: str | None = None) -> None:
        super().__init__()
        self.limit = int(limit)
        self.budget_hint = budget_hint
        self.calls = 0
        self.exhausted = False
        self.submitted = False
        #: 下一次模型调用是否是「最后一次允许的调用」→ 需要具名 ``submit_answer``。
        self.final_step = False

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """在下一次模型调用**之前**做预算与终止检查。

        计数放在这里（而不是 ``after_model``）：LangGraph 的**异步**执行路径调用的是
        ``abefore_model``，只实现 ``after_model`` 会让计数器在异步下永远不增长
        （预算失效 → 撞 ``recursion_limit``）。这里同时提供同步/异步两个实现。
        """
        messages = list((state or {}).get("messages") or [])
        if _submit_accepted(messages):
            self.submitted = True
            return {"jump_to": "end"}
        if self.calls >= self.limit:
            self.exhausted = True
            return {"jump_to": "end"}
        # 契约 ``tool_choice.final_step``：只剩最后一次调用时强制具名 submit_answer。
        self.final_step = (self.limit - self.calls) <= 1
        self.calls += 1
        return None

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    def _apply_final_step(self, request: Any) -> Any:
        """最后一步：把 ``tool_choice`` 改成具名 ``submit_answer``（契约要求）。

        同时按契约 ``tool_choice.final_step_rule`` 追加一条 **user 消息**预算提示
        （``config.budget_hint``）——预算提示**只能**作为 user 消息，**禁止**改写
        system prompt（§8.4）。
        """
        if not self.final_step:
            return request
        names = {
            str(getattr(t, "name", "") or "")
            for t in (request.tools or [])
            if not isinstance(t, dict)
        }
        overrides: dict[str, Any] = {}
        if SUBMIT_TOOL_NAME in names:
            overrides["tool_choice"] = SUBMIT_TOOL_CHOICE
        if self.budget_hint:
            overrides["messages"] = [
                *request.messages,
                HumanMessage(content=self.budget_hint),
            ]
        if overrides:
            request = request.override(**overrides)
        return request

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        """**同步**路径（``agent.invoke()``）同样要生效——否则最后一步的具名 ``tool_choice``
        与预算提示会全部失效（早期实现只有 ``awrap_model_call``）。"""
        return handler(self._apply_final_step(request))

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        return await handler(self._apply_final_step(request))


class _ToolErrorMiddleware(AgentMiddleware):
    """工具异常 → 与 MiniAgent **逐字节相同**的 ``[TOOL_ERROR:<kind>]`` 模板。

    正常路径上 :class:`miniagent.tools.registry.ToolRegistry` 永不抛异常；
    这里只是**兜底**：拦住 LangGraph 默认的 ``"Error: ..."`` / ``"Error invoking tool ..."``
    文本（§8.4 要求 observation 逐字节一致，否则模型的自纠行为与 token 成本都不可比）。
    """

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        try:
            return handler(request)
        except Exception as exc:  # noqa: BLE001 - 统一渲染，不让异常穿到模型面前
            return ToolMessage(
                content=tool_error_renderer(exc, _call_of(request)),
                name=str(_call_of(request).get("name") or "unknown"),
                tool_call_id=str(_call_of(request).get("id") or ""),
                status="error",
            )

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        try:
            return await handler(request)
        except Exception as exc:  # noqa: BLE001 - 统一渲染，不让异常穿到模型面前
            call = _call_of(request)
            return ToolMessage(
                content=tool_error_renderer(exc, call),
                name=str(call.get("name") or "unknown"),
                tool_call_id=str(call.get("id") or ""),
                status="error",
            )


def _call_of(request: Any) -> dict[str, Any]:
    """从 ``ToolCallRequest`` 里取 ``tool_call`` 字典。"""
    call = getattr(request, "tool_call", None)
    return dict(call) if isinstance(call, dict) else {}


# ------------------------------------------------------------------ 建图
def build_lg1_agent(
    registry: ToolRegistry,
    *,
    role: str,
    ctx_factory: Any,
    config: LG1Config,
    model: Any = None,
    prompts_dir: str | os.PathLike[str] | None = None,
) -> Any:
    """用 ``create_agent`` 造 LG1 的图。

    - ``system_prompt``：:func:`lgbaseline.base.system_prompt`（与 MiniAgent 同一份文件）；
    - ``tools``：:func:`lgbaseline.base.langchain_tools`（执行侧；**模型侧由 LangChain 派生**，
      这就是 §8.2 已知的不对称）；
    - **不用** ``create_deep_agent``（预装摘要/记忆/子 agent，会污染对照）；
    - **不用** ``response_format``（可能多一次 LLM 调用；结构化输出走 ``submit_answer``）。
    """
    tools: list[BaseTool] = langchain_tools(registry, role=role, ctx_factory=ctx_factory)
    chat_model = model if model is not None else build_chat_model(config)
    return create_agent(
        model=chat_model,
        tools=tools,
        system_prompt=system_prompt(role, prompts_dir=prompts_dir),
        middleware=[
            _ControlMiddleware(config.max_llm_calls, budget_hint=config.budget_hint),
            _ToolErrorMiddleware(),
        ],
    )


# ------------------------------------------------------------------ 记录提取
def _submit_records(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """从消息序列里抽出 ``submit_answer`` 的调用参数（按出现顺序）。

    与 MiniAgent 的 ``AgentLoop._record_from_call`` 同口径：**提交内容就是工具调用的参数**。
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if str(call.get("name")) != SUBMIT_TOOL_NAME:
                continue
            args = call.get("args")
            if isinstance(args, dict):
                out.append(dict(args))
    return out


def _accepted_submit_records(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """只取**被接受**（``accepted: true``）的 ``submit_answer`` 参数。

    与 MiniAgent 同口径：``AgentLoop`` 只在提交被接受时更新 ``state.last_record``，
    失败时返回 ``None``；若把被拒的提交也当成 record，失败路径的落盘结果就与 MiniAgent
    不可比（S3 verifier 的 P2）。
    """
    accepted_ids = {
        str(getattr(m, "tool_call_id", "") or "")
        for m in messages
        if isinstance(m, ToolMessage)
        and str(getattr(m, "name", "") or "") == SUBMIT_TOOL_NAME
        and "accepted: true" in str(getattr(m, "content", "") or "")
    }
    out: list[dict[str, Any]] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if str(call.get("name")) != SUBMIT_TOOL_NAME:
                continue
            if str(call.get("id") or "") not in accepted_ids:
                continue
            args = call.get("args")
            if isinstance(args, dict):
                out.append(dict(args))
    return out


def _submit_accepted(messages: Sequence[Any]) -> bool:
    """是否出现过被接受（``accepted: true``）的 ``submit_answer``。

    工具回灌文本是 :func:`miniagent.tools.registry.render_observation` 的紧凑渲染，
    其中 ``accepted: true`` 一行即可判定。
    """
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if str(getattr(message, "name", "") or "") != SUBMIT_TOOL_NAME:
            continue
        if "accepted: true" in str(message.content or ""):
            return True
    return False


# ------------------------------------------------------------------ 运行
async def run_lg1(
    registry: ToolRegistry,
    *,
    task: TaskSpec,
    config: LG1Config,
    role: str | None = None,
    model: Any = None,
    trace: TraceWriter | None = None,
    ctx_factory: Any = None,
    prompts_dir: str | os.PathLike[str] | None = None,
) -> LGRunResult:
    """跑完一条 item 的 LG1，返回与 MiniAgent 口径对齐的 :class:`LGRunResult`。

    Args:
        registry: 工具注册表（与 MiniAgent 同一个）。
        task: 本次 item 的输入（``TaskSpec.render()`` 决定 user 消息字节）。
        config: 采样与预算（来自 harness 契约）。
        role: 角色名；缺省用 ``config.role``。
        model: 注入的 chat model（单测用假模型；缺省按契约造 ``ChatOpenAI``）。
        trace: 目标 ``TraceWriter``（与 MiniAgent 同一个）。
        ctx_factory: 工具执行上下文工厂；缺省按 role/task 造一个（带 item 级 Budget）。
    """
    the_role = role or config.role
    writer = trace if trace is not None else NullTraceWriter("null")
    budget = Budget(
        max_llm_calls=config.max_llm_calls,
        max_tool_calls=config.max_tool_calls,
        max_prompt_tokens=config.max_prompt_tokens,
        max_cost_usd=config.max_cost_usd,
        max_wall_seconds=config.max_wall_seconds,
    )
    item = task.item if isinstance(task.item, dict) else {}

    if ctx_factory is None:
        def ctx_factory() -> ToolContext:  # noqa: ANN202 - 局部闭包
            return ToolContext(
                budget=budget,
                item_idx=task.item_idx,
                role=the_role,
                notes={},
                qa_words=[str(x) for x in (item.get("qa_words") or [])],
                qa_sents=[str(x) for x in (item.get("qa_sents") or [])],
                que=str(item.get("que") or ""),
            )

    handler = LGTraceCallbackHandler(
        trace=writer,
        role=the_role,
        provider=config.provider,
        model_name=config.model,
    )
    agent = build_lg1_agent(
        registry,
        role=the_role,
        ctx_factory=ctx_factory,
        config=config,
        model=model,
        prompts_dir=prompts_dir,
    )

    fingerprint = derived_tools_fingerprint(registry, role=the_role, ctx_factory=ctx_factory)
    notes: list[str] = []
    notes.append(
        "已知不对称：create_agent 自行 bind_tools，模型侧 tools 数组由 LangChain 派生，"
        "与 MiniAgent 的 tools_sha256 不同（LG2 才是拓扑受控对照）"
    )

    termination = "validator_exhausted"
    degraded = False
    record: dict[str, Any] = {}
    try:
        state = await agent.ainvoke(
            {"messages": [{"role": "user", "content": task.render()}]},
            config={
                "recursion_limit": config.recursion_limit,
                "callbacks": [handler],
            },
        )
        messages = list(state.get("messages") or [])
        submits = _accepted_submit_records(messages)
        if submits:
            record = submits[-1]
        if _submit_accepted(messages):
            termination = "ok"
        elif handler.llm_calls >= config.max_llm_calls:
            termination = "max_llm_calls"
            degraded = True
        elif handler.tool_calls >= config.max_tool_calls:
            termination = "max_tool_calls"
            degraded = True
        else:
            degraded = True
    except Exception as exc:  # noqa: BLE001 - 归一化成 llm_error，与 MiniAgent 同口径
        termination = "llm_error"
        degraded = True
        notes.append(f"llm_error: {type(exc).__name__}: {exc}")

    record = {
        **record,
        "role": the_role,
        "framework": "LG1",
        "task_id": task.task_id,
        "task_kind": task.task_kind,
        "tools_sha256_miniagent": fingerprint["miniagent_sha256"],
        "tools_sha256_langchain_derived": fingerprint["langchain_derived_sha256"],
        "tools_identical_to_miniagent": fingerprint["identical"],
    }

    return LGRunResult(
        record=record,
        llm_calls=handler.llm_calls,
        tool_calls=handler.tool_calls,
        prompt_tokens=handler.prompt_tokens,
        completion_tokens=handler.completion_tokens,
        cached_tokens=handler.cached_tokens,
        termination=termination,
        degraded=degraded,
        notes=notes,
    )
