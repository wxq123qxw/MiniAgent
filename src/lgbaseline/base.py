"""LangGraph 对照基线的共享适配层（方案 §8.2 / §8.3）。

**为什么需要这一层**：对照实验要成立，两套框架必须在**同一 harness** 下跑——同样的 system
prompt 字节、同样的 tools 数组、同样的工具执行与错误回灌文案。本模块把这些「必须与 MiniAgent
一致」的部分集中在一处，LG1 / LG2 只负责各自的编排实现。

**关键区分：模型侧 vs 执行侧**

- **模型侧**（:func:`openai_tools`）：发给模型的那份 tools 数组必须与 MiniAgent **逐字节相同**
  ——§8.3 的 ``tools_sha256_by_role`` 就是对这份数组求哈希。因此 LG2 必须
  ``model.bind(tools=openai_tools(...))``，**不要**让 LangChain 从 tool 对象自己派生 schema。
- **执行侧**（:func:`tool_callables` / :func:`langchain_tools`）：给 ``ToolNode`` /
  ``create_agent`` 用的工具对象只负责**执行**。它们派生出来的 schema 不发给模型——
  除非用 ``create_agent`` 这种会自己 bind 的工厂（LG1 的已知不对称，必须在报告里写明）。

**错误回灌**：``ToolNode`` 的 ``handle_tool_errors`` 绝不能用 LangChain 默认的 ``"Error: ..."``，
必须输出与 MiniAgent 逐字节相同的 ``[TOOL_ERROR:<kind>]`` 模板（§8.3 ``langgraph_guardrails``）。
本模块的 :func:`tool_error_renderer` 直接复用 ``tools.registry.ERROR_TEMPLATES``。

**依赖方向**：本模块只依赖 ``miniagent.tools`` / ``miniagent.agents.roles`` / ``miniagent.types``
与 langchain-core；**不得** import ``miniagent.eval``（金标隔离）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, create_model

from miniagent.agents.roles import load_role_prompt
from miniagent.tools.registry import ERROR_TEMPLATES, ToolRegistry


@dataclass
class LGRunResult:
    """LG1 / LG2 跑完一条 item 的结果（字段与 MiniAgent 的 item 记录口径对齐）。"""

    record: dict[str, Any]
    llm_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    termination: str = "ok"
    degraded: bool = False
    notes: list[str] = field(default_factory=list)


def openai_tools(registry: ToolRegistry, *, role: str, strict: bool = False) -> list[dict[str, Any]]:
    """**模型侧** tools 数组：与 MiniAgent 发给模型的那份逐字节相同（§8.3）。"""
    return registry.openai_specs(role=role, strict=strict)


def system_prompt(role: str, *, prompts_dir: Any | None = None) -> str:
    """角色 system prompt 正文（与 MiniAgent 同一份文件 → 逐字节相同，§8.4）。"""
    return load_role_prompt(role, prompts_dir=prompts_dir)


#: 声明字段的哨兵默认值：LangChain 会把「模型没给的声明字段」用默认值补上再传给协程。
#: 若默认值是 ``None``，缺必填参数时注册表会报「Input should be a valid string」，
#: 而 MiniAgent 那边是「Field required」——错误文案就不逐字节一致了。
#: 用哨兵并在执行前剔除，才能让「模型到底给了什么」原样到达 ``ToolRegistry.run``。
_MISSING = "__LG_ARG_MISSING__"


class _AnyArgs(BaseModel):
    """兜底参数模型：只声明一个可选字段 + ``extra="allow"``。

    实测（langchain-core 1.9.2）：``args_schema`` **不声明任何字段**时，StructuredTool 会把
    模型给的参数**全部丢掉**（协程收到空 kwargs）；声明字段 + ``extra="allow"`` 之后，
    声明字段与未知键都会原样透传。
    """

    model_config = ConfigDict(extra="allow")
    placeholder: Any = _MISSING


def _args_model(name: str, parameters: dict[str, Any] | None) -> type[BaseModel]:
    """按工具的 JSON schema 生成**只声明字段名、不做类型校验**的参数模型。

    三条硬要求：

    1. **必须声明字段名**——否则 LangChain 不会把参数传给协程（实测）。
    2. **必须全部 ``Any`` + ``extra="allow"``**——任何校验失败都会变成 LangChain 自己的
       报错文本，而不是 MiniAgent 的 ``[TOOL_ERROR:ARG_SCHEMA_ERROR]`` 固定模板；
       参数校验**只**能由 ``ToolRegistry.run`` 做，否则两套框架的 observation 就不再逐字节一致。
    3. **默认值用 :data:`_MISSING` 哨兵**并在执行前剔除——否则缺必填参数时 LangChain 会补
       ``None``，错误文案与 MiniAgent 不一致。
    """
    props = (parameters or {}).get("properties") or {}
    fields: dict[str, Any] = {key: (Any, _MISSING) for key in props}
    if not fields:
        return _AnyArgs
    return create_model(  # type: ignore[call-overload]
        f"{name}_Args",
        __config__=ConfigDict(extra="allow"),
        **fields,
    )


def _make_executor(
    registry: ToolRegistry, name: str, ctx_factory: Callable[[], Any]
) -> Callable[..., Any]:
    async def _call(*args: Any, **kwargs: Any) -> str:
        payload: dict[str, Any] = {
            key: value
            for key, value in kwargs.items()
            if not (isinstance(value, str) and value == _MISSING)
        }
        for arg in args:
            if isinstance(arg, dict):
                payload.update(
                    {k: v for k, v in arg.items() if not (isinstance(v, str) and v == _MISSING)}
                )
            elif hasattr(arg, "model_dump"):
                payload.update(
                    {
                        k: v
                        for k, v in arg.model_dump().items()
                        if not (isinstance(v, str) and v == _MISSING)
                    }
                )
        result = await registry.run(name, payload, ctx=ctx_factory())
        # 工具永不抛异常：失败已经是带 [TOOL_ERROR:<kind>] 的 observation。
        return result.content

    _call.__name__ = name
    _call.__qualname__ = name
    return _call


def langchain_tools(
    registry: ToolRegistry, *, role: str, ctx_factory: Callable[[], Any]
) -> list[BaseTool]:
    """**执行侧** ``StructuredTool`` 列表（给 ``ToolNode`` / ``create_agent`` 用）。

    ``args_schema`` 由工具的 JSON schema 生成，但**只声明字段名、全部 ``Any``**：
    参数校验与错误文案全部交给 ``ToolRegistry.run``，保证与 MiniAgent 逐字节一致。
    模型侧数组仍应由 :func:`openai_tools` 提供（``model.bind(tools=...)``）。
    """
    tools: list[BaseTool] = []
    for spec in registry.openai_specs(role=role):
        fn = spec["function"]
        name = fn["name"]
        tools.append(
            StructuredTool.from_function(
                coroutine=_make_executor(registry, name, ctx_factory),
                name=name,
                description=fn.get("description", ""),
                args_schema=_args_model(name, fn.get("parameters")),
            )
        )
    return tools


def tool_error_renderer(exc: BaseException, *args: Any, **kwargs: Any) -> str:
    """``ToolNode(handle_tool_errors=...)``：输出与 MiniAgent 逐字节相同的固定模板。

    正常路径上 ``ToolRegistry.run`` 永不抛异常，所以这里只是**兜底**：把 LangGraph 侧
    意外抛出的异常统一渲染成 ``RUNTIME_ERROR`` 模板，绝不出现 LangChain 默认的 ``"Error: ..."``。
    """
    name = ""
    for arg in args:
        if isinstance(arg, dict) and arg.get("name"):
            name = str(arg["name"])
            break
        if hasattr(arg, "name") and getattr(arg, "name"):
            name = str(getattr(arg, "name"))
            break
    if not name:
        name = str(kwargs.get("name") or "unknown")
    err = f"{type(exc).__name__}: {exc}"[:200]
    return ERROR_TEMPLATES["RUNTIME_ERROR"].format(name=name, err=err)


def tool_names(registry: ToolRegistry, *, role: str) -> Sequence[str]:
    """该角色可见的工具名（调试与契约测试用）。"""
    return [spec["function"]["name"] for spec in registry.openai_specs(role=role)]
