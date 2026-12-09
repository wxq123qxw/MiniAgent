"""工具注册表与执行器（方案 §7.4）。

本模块是 ``miniagent.interfaces.ToolRegistryProtocol`` 的实现，落地 §7.4 的全部要点：

1. **两套 schema 分离**：``llm_schema``（给模型看，描述 ≤120 字 + 1 个最小示例）与
   ``strict_schema``（``to_strict_schema()`` 生成，全 required + additionalProperties:false）。
2. **错误分类 + 固定回灌模板**：见 :data:`ERROR_TEMPLATES`；文案固定，P3 要挖模板。
3. **永不抛异常**：``run()`` 捕获一切普通异常，只让 ``asyncio.CancelledError`` 向上传播。
4. **幂等与去重**：指纹 = ``sha1(name + canonical_json(args))``；``idempotent=True`` 的工具
   在 run 内缓存结果；**连续**两次相同指纹 → ``DUPLICATE_CALL``；第 3 次由
   ``ctx.fingerprint_hits()`` 报给调用方（AgentLoop 据此以 ``loop_detected`` 终止）。
5. **超时** ``asyncio.wait_for``；**并发** ``run_many()`` 并发执行、结果按 ``tool_call_id``
   对齐回填（设计文档踩坑 #4）。
6. **权限**：按 ``configs/toolsets/*.json`` 的「角色 → 工具」过滤；越权调用 →
   ``PERMISSION_DENIED``；``side_effects="write"`` 的工具必须 ``permission="finalizer"``
   且路径落在沙箱内（``Path.resolve().is_relative_to(sandbox)``）。
7. **observation 渲染**：紧凑键值（不是整块 JSON），>2000 字截断并附
   ``[已截断, 全文见 trace span {span_id}]``。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from miniagent.types import ToolResult

from .schema import (
    LLM_DESCRIPTION_LIMIT,
    build_llm_description,
    build_llm_parameters,
    canonical_json,
    fingerprint,
    normalize_key_value_pairs,
    schema_summary,
    to_strict_schema,
)

__all__ = [
    "ERROR_TEMPLATES",
    "RegisteredTool",
    "ToolRegistry",
    "load_toolset",
    "render_observation",
    "OBSERVATION_LIMIT",
    "PROJECT_ROOT",
]


#: 项目根目录（``src/miniagent/tools/registry.py`` 往上三层）。内置工具用它定位
#: ``configs/`` / ``data/`` / ``vendor/`` 下的只读资产。
PROJECT_ROOT = Path(__file__).resolve().parents[3]


#: 单条 observation 的字符上限（§7.4：>2000 字截断）。
OBSERVATION_LIMIT = 2000

#: 工具权限档位（§7.4 的 ``permission`` 字段）。
PERMISSIONS = ("always", "solver", "verifier", "finalizer")

#: 工具副作用档位。
SIDE_EFFECTS = ("none", "read", "write")

#: **固定**的错误回灌模板（§7.4）。P3 会按这些稳定文案做模板挖掘，因此**不要**改写。
ERROR_TEMPLATES: dict[str, str] = {
    "TOOL_NOT_FOUND": (
        "[TOOL_ERROR:TOOL_NOT_FOUND] 工具 {name} 不存在。可用工具: {tools}。请从可用工具中选择。"
    ),
    "ARG_JSON_ERROR": (
        "[TOOL_ERROR:ARG_JSON_ERROR] 参数字符串不是合法 JSON：{err}。"
        "原始串（前 200 字）：{raw}。请重新给出合法 JSON。"
    ),
    "ARG_SCHEMA_ERROR": (
        "[TOOL_ERROR:ARG_SCHEMA_ERROR] 参数不符合 schema：{errors}。schema 摘要：{schema}。"
    ),
    "RUNTIME_ERROR": (
        "[TOOL_ERROR:RUNTIME_ERROR] 工具 {name} 执行失败：{err}。请调整参数后重试或换用其它工具。"
    ),
    "TIMEOUT": (
        "[TOOL_ERROR:TIMEOUT] 工具 {name} 执行超时（超过 {timeout}s），该工具未完成，请换策略。"
    ),
    "PERMISSION_DENIED": (
        "[TOOL_ERROR:PERMISSION_DENIED] 当前角色 {role} 无权调用工具 {name}。可用工具: {tools}。"
    ),
    "BUDGET_EXCEEDED": (
        "[TOOL_ERROR:BUDGET_EXCEEDED] 预算已用尽（{reason}），工具 {name} 未执行。"
        "请直接提交当前最优答案。"
    ),
    "DUPLICATE_CALL": (
        "[TOOL_ERROR:DUPLICATE_CALL] 工具 {name} 的相同参数已连续调用 {count} 次，本次未执行。"
        "请更换参数或改用其它工具。"
    ),
    "SKIPPED": "[TOOL_ERROR:SKIPPED] 工具 {name} 已被跳过（{reason}）。",
}


# ------------------------------------------------------------------ 工具集加载


def load_toolset(path: Path | str) -> dict[str, Any]:
    """加载 ``configs/toolsets/*.json``（角色 → 工具的唯一真源，§7.5）。"""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or "roles" not in obj:
        raise ValueError(f"toolset 文件格式不对（缺少 roles）：{path}")
    return obj


def _infer_role_kind(role: str) -> str:
    """没有 toolset 时的角色档位推断（未知角色按 ``other`` → 默认只放行 always）。"""
    name = (role or "").strip()
    if name.startswith("solver"):
        return "solver"
    if name.startswith("verifier"):
        return "verifier"
    if name in {"finalizer", "harness", "runner"}:
        return "finalizer"
    return "other"


#: 权限档位 → 允许的角色档位（toolset 里 finalizer 的 ``role_kind`` 是 ``harness``）。
_PERMISSION_KINDS: dict[str, frozenset[str]] = {
    "always": frozenset({"solver", "verifier", "finalizer", "harness", "other"}),
    "solver": frozenset({"solver"}),
    "verifier": frozenset({"verifier"}),
    "finalizer": frozenset({"finalizer", "harness"}),
}


# ------------------------------------------------------------------ 注册表条目


@dataclass
class RegisteredTool:
    """一个已注册的工具（方案 §7.4 的 ``RegisteredTool``）。"""

    name: str
    fn: Callable[..., Any]
    arg_model: type[BaseModel]
    llm_schema: dict[str, Any]
    strict_schema: dict[str, Any]
    timeout: float = 10.0
    idempotent: bool = True
    side_effects: str = "none"
    permission: str = "solver"
    takes_ctx: bool = False
    example: dict[str, Any] | None = None

    @property
    def is_terminal(self) -> bool:
        """终端工具（``submit_answer``）—— AgentLoop 据此立即终止。"""
        return self.name == "submit_answer"


# ------------------------------------------------------------------ observation 渲染


def _fmt_value(value: Any, *, depth: int = 0) -> str:
    """把一个值渲染成紧凑的一行（不是 JSON blob）。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        text = value.replace("\r", " ").replace("\n", " ").strip()
        # 单值上限放宽：整条 observation 的 2000 字截断（带「已截断」提示）才是
        # 对模型可见的那一刀，这里再截一刀会把截断提示吃掉。
        return text if len(text) <= 4000 else text[:4000] + "…"
    if isinstance(value, Mapping):
        if depth >= 2:
            return "{…}"
        inner = ", ".join(f"{k}={_fmt_value(v, depth=depth + 1)}" for k, v in list(value.items())[:6])
        return "{" + inner + "}"
    if isinstance(value, (list, tuple)):
        items = list(value)
        if not items:
            return "[]"
        shown = ", ".join(_fmt_value(v, depth=depth + 1) for v in items[:5])
        if len(items) > 5:
            shown += f", …(+{len(items) - 5})"
        return "[" + shown + "]"
    return str(value)


def render_observation(value: Any, *, span_id: str | None = None, limit: int = OBSERVATION_LIMIT) -> str:
    """把工具返回值渲染成紧凑 observation，并按 2000 字截断（§7.4）。

    截断时追加 ``[已截断, 全文见 trace span {span_id}]``（span_id 缺省用 ``n/a``）。
    """
    if isinstance(value, Mapping):
        lines = [f"{k}: {_fmt_value(v)}" for k, v in value.items()]
        text = "\n".join(lines)
    elif isinstance(value, (list, tuple)):
        lines = []
        for item in value:
            if isinstance(item, Mapping):
                lines.append("- " + ", ".join(f"{k}={_fmt_value(v, depth=1)}" for k, v in item.items()))
            else:
                lines.append("- " + _fmt_value(item))
        text = "\n".join(lines)
    elif value is None:
        text = ""
    else:
        text = str(value)

    if len(text) > limit:
        text = text[:limit] + f"\n[已截断, 全文见 trace span {span_id or 'n/a'}]"
    return text


def _id_sort_key(call_id: str) -> tuple[tuple[int, str], ...]:
    """``tool_call_id`` 的自然序排序键（``call_2`` 排在 ``call_10`` 前面）。"""
    parts = re.split(r"(\d+)", str(call_id))
    key: list[tuple[int, str]] = []
    for part in parts:
        if part.isdigit():
            key.append((int(part), ""))
        elif part:
            key.append((-1, part))
    return tuple(key)


# ------------------------------------------------------------------ 注册表


class ToolRegistry:
    """工具注册表与执行器（§7.4）。

    参数
    ----
    toolset:
        ``configs/toolsets/*.json`` 解析出来的字典（角色 → 工具的唯一真源）。
    toolset_path:
        直接给文件路径（与 ``toolset`` 二选一）。
    sandbox:
        写副作用工具的沙箱根目录；``None`` 表示**禁止任何写文件**。
    variants:
        显式开启的 toolset 变体名（``configs/toolsets/*.json`` 的 ``variants``）。
        变体默认全部关闭（``default:false``），开启的变体名要写进 ``summary.json``
        （§20.2）；带 ``flagged_ablation`` 的变体必须在报告里单列。
    """

    def __init__(
        self,
        *,
        toolset: Mapping[str, Any] | None = None,
        toolset_path: Path | str | None = None,
        sandbox: Path | str | None = None,
        variants: Sequence[str] | None = None,
    ) -> None:
        if toolset is not None and toolset_path is not None:
            raise ValueError("toolset 与 toolset_path 只能给一个")
        if toolset_path is not None:
            toolset = load_toolset(toolset_path)
        self._toolset: dict[str, Any] = dict(toolset or {})
        self._tools: dict[str, RegisteredTool] = {}
        self._cache: dict[str, ToolResult] = {}
        self._fingerprint_total: dict[str, int] = {}
        self._fingerprint_consecutive: dict[str, int] = {}
        self._last_fingerprint_key: str | None = None
        self._disabled: dict[str, str] = {}
        self.sandbox = Path(sandbox).resolve() if sandbox is not None else None
        #: 显式开启的变体（``configs/toolsets/*.json`` 的 ``variants``；默认全部关闭）。
        self.variants: tuple[str, ...] = tuple(str(x) for x in (variants or ()))
        self._role_tools = self._build_role_tools()
        self.toolset_id = str(self._toolset.get("toolset_id") or "")

    # ---------------------------------------------------------------- 注册
    def tool(
        self,
        name: str | None = None,
        *,
        desc: str = "",
        timeout: float = 10.0,
        idempotent: bool = True,
        side_effects: str = "none",
        permission: str = "solver",
        example: Mapping[str, Any] | None = None,
        arg_model: type[BaseModel] | None = None,
        llm_schema: Mapping[str, Any] | None = None,
        strict_schema: Mapping[str, Any] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """注册一个工具的装饰器（§7.4）。

        ``desc`` 是给模型看的描述（自动裁到 ≤120 字并附 1 个最小示例）；
        ``arg_model`` 不给时按函数签名自动生成 pydantic 模型；
        ``llm_schema`` / ``strict_schema`` 给了就**原样**采用（用于终端工具 ——
        它的 schema 来自 ``configs/schemas/*.json``，是逐字节不可改的）。
        """
        if permission not in PERMISSIONS:
            raise ValueError(f"permission 必须是 {PERMISSIONS} 之一：{permission!r}")
        if side_effects not in SIDE_EFFECTS:
            raise ValueError(f"side_effects 必须是 {SIDE_EFFECTS} 之一：{side_effects!r}")
        if side_effects == "write" and permission != "finalizer":
            raise ValueError(
                f"写副作用工具必须是 permission='finalizer'（§7.4）：{name or '<未命名>'}"
            )

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or getattr(fn, "__name__", "tool")
            if tool_name in self._tools:
                raise ValueError(f"工具 {tool_name!r} 已注册，不能重复注册")
            model = arg_model or build_arg_model(fn, tool_name)
            llm_body: dict[str, Any] = (
                dict(llm_schema)
                if llm_schema is not None
                else {
                    "name": tool_name,
                    "description": build_llm_description(desc, example, limit=LLM_DESCRIPTION_LIMIT),
                    "parameters": build_llm_parameters(model.model_json_schema()),
                }
            )
            strict_body: dict[str, Any] = (
                dict(strict_schema)
                if strict_schema is not None
                else {
                    "name": tool_name,
                    "strict": True,
                    "description": build_llm_description(desc, example, limit=LLM_DESCRIPTION_LIMIT),
                    "parameters": to_strict_schema(model.model_json_schema()),
                }
            )
            tool = RegisteredTool(
                name=tool_name,
                fn=fn,
                arg_model=model,
                llm_schema=llm_body,
                strict_schema=strict_body,
                timeout=float(timeout),
                idempotent=bool(idempotent),
                side_effects=side_effects,
                permission=permission,
                takes_ctx=accepts_ctx(fn),
                example=dict(example) if example else None,
            )
            self._tools[tool_name] = tool
            return fn

        return decorator

    def register(self, tool: RegisteredTool) -> None:
        """直接登记一个已构造好的 :class:`RegisteredTool`（用于加载配置文件里的 schema）。"""
        if tool.name in self._tools:
            raise ValueError(f"工具 {tool.name!r} 已注册，不能重复注册")
        if tool.side_effects == "write" and tool.permission != "finalizer":
            raise ValueError(f"写副作用工具必须是 permission='finalizer'：{tool.name!r}")
        self._tools[tool.name] = tool

    # ---------------------------------------------------------------- 查询
    def get(self, name: str) -> RegisteredTool | None:
        """按名字取工具；不存在返回 ``None``。"""
        return self._tools.get(name)

    def names(self) -> list[str]:
        """全部已注册工具名（注册顺序）。"""
        return list(self._tools.keys())

    def roles(self) -> Sequence[str]:
        """toolset 里定义的角色名（排序）。"""
        return tuple(sorted(self._toolset.get("roles", {}).keys()))

    # ---------------------------------------------------------------- 禁用 / 恢复
    def disable_tool(self, name: str, reason: str = "循环检测") -> None:
        """禁用一个工具（§7.6 step 6：连续 2 次相同指纹后禁用该工具）。

        被禁用的工具再被调用 → ``SKIPPED`` observation（模型能看到原因并换策略）。
        """
        self._disabled[str(name)] = str(reason)

    def enable_tool(self, name: str) -> None:
        """恢复一个被禁用的工具。"""
        self._disabled.pop(str(name), None)

    def disabled_tools(self) -> dict[str, str]:
        """当前被禁用的工具 → 原因。"""
        return dict(self._disabled)

    def role_kind(self, role: str) -> str:
        """角色档位（toolset 为准，缺失时按名字推断）。"""
        roles = self._toolset.get("roles") or {}
        entry = roles.get(role)
        if isinstance(entry, Mapping) and entry.get("role_kind"):
            return str(entry["role_kind"])
        return _infer_role_kind(role)

    def _role_tool_names(self, role: str) -> set[str] | None:
        """toolset 里该角色可见的工具名集合。

        返回 ``None`` 表示**没有加载 toolset** —— 此时不按名单过滤，只按工具自己的
        ``permission`` 判断；角色不在 toolset 里则返回空集合（默认拒绝）。
        """
        if not self._role_tools:
            return None
        return set(self._role_tools.get(role, ()))

    def _build_role_tools(self) -> dict[str, set[str]]:
        """由 toolset 的 ``roles`` + 已开启的 ``variants`` 算出「角色 → 工具」。"""
        roles = self._toolset.get("roles") or {}
        out: dict[str, set[str]] = {}
        for name, entry in roles.items():
            if isinstance(entry, Mapping):
                out[str(name)] = {str(x) for x in (entry.get("tools") or [])}
        all_variants = self._toolset.get("variants") or {}
        for variant in self.variants:
            spec = all_variants.get(variant)
            if not isinstance(spec, Mapping):
                continue
            adds = spec.get("adds") or {}
            for role, tools in adds.items():
                out.setdefault(str(role), set()).update(str(x) for x in (tools or []))
        return out

    def enabled_variants(self) -> tuple[str, ...]:
        """当前显式开启的变体名（写进 ``summary.json``，§20.2）。"""
        return self.variants

    def visible_tools(self, role: str | None = None) -> list[RegisteredTool]:
        """某角色可见的工具（``role=None`` → 全部，调试/哈希用）。"""
        if role is None:
            return list(self._tools.values())
        allowed = self._role_tool_names(role)
        kind = self.role_kind(role)
        out: list[RegisteredTool] = []
        for tool in self._tools.values():
            if allowed is not None and tool.name not in allowed:
                continue
            if kind not in _PERMISSION_KINDS.get(tool.permission, frozenset()):
                continue
            out.append(tool)
        return out

    def _allowed(self, tool: RegisteredTool, role: str | None) -> bool:
        if role is None or role == "":
            return tool.permission == "always"
        return tool in self.visible_tools(role)

    # ---------------------------------------------------------------- specs
    def openai_specs(self, *, role: str | None = None, strict: bool = False) -> list[dict[str, Any]]:
        """发给模型的 tools 数组（OpenAI 兼容）。

        - ``role`` 给定时按 toolset 过滤；``role=None`` 表示不过滤（仅调试/哈希用）。
        - ``strict=True`` 时返回 strict 形态（DeepSeek Beta）。
        - 顺序恒为注册顺序 —— 保证同一次 item 运行内 tools 数组**字节稳定**（保前缀缓存）。
        """
        specs: list[dict[str, Any]] = []
        for tool in self.visible_tools(role):
            body = tool.strict_schema if strict else tool.llm_schema
            specs.append({"type": "function", "function": json.loads(json.dumps(body, ensure_ascii=False))})
        return specs

    # ---------------------------------------------------------------- 执行
    async def run(
        self,
        name: str,
        raw_args: Mapping[str, Any] | str | None = None,
        *,
        ctx: Any,
    ) -> ToolResult:
        """执行一个工具。**永不抛异常**（除 ``asyncio.CancelledError``）。"""
        try:
            tool = self._tools.get(name)
            if tool is None:
                return self._failure(
                    "TOOL_NOT_FOUND",
                    name=name,
                    tools=self._available_names(getattr(ctx, "role", None)),
                    tool=name,
                )

            budget = getattr(ctx, "budget", None)
            if budget is not None and budget.tool_calls_left <= 0:
                return self._failure(
                    "BUDGET_EXCEEDED", name=name, reason="tool_calls", tool=name
                )
            if budget is not None:
                budget.tool_calls += 1

            if name in self._disabled:
                return self._failure(
                    "SKIPPED", name=name, reason=self._disabled[name], tool=name
                )

            role = getattr(ctx, "role", None)
            if not self._allowed(tool, role):
                return self._failure(
                    "PERMISSION_DENIED",
                    name=name,
                    role=role or "(未设置)",
                    tools=self._available_names(role),
                    tool=name,
                )

            args, failure = self._parse_args(tool, raw_args)
            if failure is not None:
                return failure

            if tool.side_effects == "write":
                denial = self._sandbox_check(tool, args, ctx)
                if denial is not None:
                    return denial

            canonical = canonical_json(args)
            total, consecutive = self._bump_fingerprint(ctx, name, canonical)
            # 连续相同指纹 → DUPLICATE_CALL（循环保护，对**所有**工具生效：
            # §7.6 step 6 靠 ctx.fingerprint_hits 达到 3 次时以 loop_detected 终止）。
            if consecutive >= 2:
                return self._failure("DUPLICATE_CALL", name=name, count=consecutive, tool=name)
            if tool.idempotent:
                # 幂等工具在 run 内缓存结果（非常 consecutive 的重复调用不再执行）
                cached = self._cache.get(fingerprint(name, args))
                if cached is not None:
                    hit = cached.model_copy(deep=True)
                    hit.meta = {**hit.meta, "cache_hit": True, "fingerprint_hits": total}
                    return hit

            started = time.monotonic()
            try:
                value = await asyncio.wait_for(
                    self._invoke(tool, args, ctx), timeout=tool.timeout
                )
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError):
                return self._failure(
                    "TIMEOUT",
                    name=name,
                    timeout=tool.timeout,
                    tool=name,
                    duration_ms=int((time.monotonic() - started) * 1000),
                )
            except Exception as exc:  # noqa: BLE001 —— 工具内部任何异常都变成 RUNTIME_ERROR
                return self._failure(
                    "RUNTIME_ERROR",
                    name=name,
                    err=f"{type(exc).__name__}: {exc}",
                    tool=name,
                    duration_ms=int((time.monotonic() - started) * 1000),
                )

            duration_ms = int((time.monotonic() - started) * 1000)
            result = ToolResult(
                ok=True,
                content=render_observation(value, span_id=getattr(ctx, "trace_span_id", None)),
                error_kind="NONE",
                meta={
                    "tool": name,
                    "duration_ms": duration_ms,
                    "fingerprint": fingerprint(name, args),
                    "fingerprint_hits": total,
                    "span_id": getattr(ctx, "trace_span_id", None),
                    "value": value,
                },
            )
            if isinstance(value, Mapping):
                if "accepted" in value:
                    result.meta["accepted"] = bool(value.get("accepted"))
                if "violations" in value:
                    result.meta["violations"] = list(value.get("violations") or [])
            if tool.idempotent:
                self._cache[fingerprint(name, args)] = result.model_copy(deep=True)
            return result
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 —— 最后一道兜底，绝不把异常抛给 AgentLoop
            return self._failure("RUNTIME_ERROR", name=str(name), err=f"{type(exc).__name__}: {exc}")

    async def run_many(self, calls: Sequence[Any], *, ctx: Any) -> list[ToolResult]:
        """并发执行一批工具调用，结果**按 ``tool_call_id`` 顺序**返回（踩坑 #4）。

        ``calls`` 接受 ``miniagent.types.ToolCall`` 或
        ``{"id": ..., "name": ..., "arguments_raw": ...}`` 形式的字典。
        """
        items = list(calls)
        ids: list[str] = []
        coros = []
        for index, call in enumerate(items):
            call_id, name, raw = _unpack_call(call, index)
            ids.append(call_id)
            coros.append(self.run(name, raw, ctx=ctx))
        results = await asyncio.gather(*coros)
        paired = sorted(zip(ids, results), key=lambda pair: _id_sort_key(pair[0]))
        out: list[ToolResult] = []
        for call_id, result in paired:
            result.meta = {**result.meta, "tool_call_id": call_id}
            out.append(result)
        return out

    # ---------------------------------------------------------------- 内部工具
    async def _invoke(self, tool: RegisteredTool, args: Mapping[str, Any], ctx: Any) -> Any:
        """真正调用工具函数。

        同步函数放到线程里跑（``asyncio.to_thread``），否则 ``asyncio.wait_for``
        根本没法给同步代码加超时（它会直接阻塞事件循环）。
        """
        call_kwargs = dict(args)
        if tool.takes_ctx:
            call_kwargs["ctx"] = ctx
        if inspect.iscoroutinefunction(tool.fn):
            return await tool.fn(**call_kwargs)
        return await asyncio.to_thread(tool.fn, **call_kwargs)

    def _available_names(self, role: str | None) -> str:
        if role is None:
            return ", ".join(self.names()) or "(无)"
        return ", ".join(t.name for t in self.visible_tools(role)) or "(无)"

    def _failure(self, kind: str, **kwargs: Any) -> ToolResult:
        """按固定模板生成失败 observation。"""
        template = ERROR_TEMPLATES.get(kind)
        if template is None:  # pragma: no cover - 防御性
            template = "[TOOL_ERROR:{kind}] {err}"
        fmt = dict(kwargs)
        fmt.setdefault("tools", "")
        fmt.setdefault("err", "")
        fmt.setdefault("raw", "")
        fmt.setdefault("errors", "")
        fmt.setdefault("schema", "")
        fmt.setdefault("reason", "")
        fmt.setdefault("count", "")
        fmt.setdefault("role", "")
        fmt.setdefault("timeout", "")
        try:
            content = template.format(**fmt)
        except (KeyError, IndexError):  # pragma: no cover - 模板与参数不匹配的兜底
            content = f"[TOOL_ERROR:{kind}] {fmt}"
        meta = {"error_kind": kind}
        tool_name = fmt.get("tool")
        if tool_name:
            meta["tool"] = tool_name
        if "duration_ms" in fmt:
            meta["duration_ms"] = fmt["duration_ms"]
        detail = fmt.get("detail")
        if detail:
            meta["detail"] = detail
        return ToolResult(ok=False, content=content, error_kind=kind, meta=meta)

    def _parse_args(
        self, tool: RegisteredTool, raw_args: Mapping[str, Any] | str | None
    ) -> tuple[dict[str, Any], ToolResult | None]:
        """解析并校验参数；失败返回 ``ARG_JSON_ERROR`` / ``ARG_SCHEMA_ERROR``。"""
        if raw_args is None:
            data: Any = {}
        elif isinstance(raw_args, _ParseError):
            return {}, self._failure(
                "ARG_JSON_ERROR",
                err=raw_args.error,
                raw=raw_args.raw[:200],
                tool=tool.name,
            )
        elif isinstance(raw_args, str):
            text = raw_args.strip()
            if not text:
                data = {}
            else:
                try:
                    data = json.loads(text)
                except Exception as exc:  # noqa: BLE001
                    return {}, self._failure(
                        "ARG_JSON_ERROR",
                        err=f"{type(exc).__name__}: {exc}",
                        raw=text[:200],
                        tool=tool.name,
                    )
        elif isinstance(raw_args, Mapping):
            data = dict(raw_args)
        else:
            return {}, self._failure(
                "ARG_JSON_ERROR",
                err=f"参数类型不支持：{type(raw_args).__name__}",
                raw=str(raw_args)[:200],
                tool=tool.name,
            )

        if not isinstance(data, Mapping):
            return {}, self._failure(
                "ARG_JSON_ERROR",
                err="JSON 解析结果不是对象",
                raw=json.dumps(data, ensure_ascii=False)[:200],
                tool=tool.name,
            )

        data = self._normalize_map_fields(tool.arg_model, data)
        try:
            validated = tool.arg_model.model_validate(data)
        except ValidationError as exc:
            errors = "; ".join(
                f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg', '')}"
                for err in exc.errors()[:5]
            )
            return {}, self._failure(
                "ARG_SCHEMA_ERROR",
                errors=errors or "参数校验失败",
                schema=schema_summary(tool.arg_model),
                tool=tool.name,
            )
        except Exception as exc:  # noqa: BLE001 —— 自定义校验器抛异常也归为 schema 错误
            return {}, self._failure(
                "ARG_SCHEMA_ERROR",
                errors=f"{type(exc).__name__}: {exc}",
                schema=schema_summary(tool.arg_model),
                tool=tool.name,
            )
        return dict(validated.model_dump()), None

    def _normalize_map_fields(self, model: type[BaseModel], data: dict[str, Any]) -> dict[str, Any]:
        """把 ``[{key,value}]`` 数组归一化回 dict（strict 形态 ↔ LLM-facing 形态互通）。"""
        out = dict(data)
        for fname, field in model.model_fields.items():
            if fname not in out:
                continue
            annotation = field.annotation
            targets = [annotation]
            args = getattr(annotation, "__args__", ())
            targets.extend(list(args))
            is_map = any(
                (t is dict) or (getattr(t, "__origin__", None) is dict) for t in targets
            )
            if is_map and isinstance(out[fname], (list, tuple)):
                out[fname] = normalize_key_value_pairs(out[fname])
        return out

    def _bump_fingerprint(self, ctx: Any, name: str, canonical: str) -> tuple[int, int]:
        """指纹计数 +1，返回 ``(总次数, 连续次数)``。

        **registry 自己的计数**决定「连续重复 → DUPLICATE_CALL」；因此即使调用方
        （AgentLoop）自己也维护了一套指纹计数，两边也不会互相干扰。

        若 ctx 自带 ``bump_fingerprint``（``miniagent.tools.ToolContext``），
        这里**额外**同步一次，让 ``ctx.fingerprint_hits()`` 能报出「本次运行内
        该指纹已出现几次」——AgentLoop 靠它在连续 3 次时以 ``loop_detected`` 终止。
        """
        key = f"{name}\x1f{canonical}"
        total = self._fingerprint_total.get(key, 0) + 1
        self._fingerprint_total[key] = total
        if self._last_fingerprint_key == key:
            consecutive = self._fingerprint_consecutive.get(key, 0) + 1
        else:
            consecutive = 1
            self._fingerprint_consecutive = {key: 1}
        self._fingerprint_consecutive[key] = consecutive
        self._last_fingerprint_key = key

        bump = getattr(ctx, "bump_fingerprint", None)
        if callable(bump):
            try:
                bump(name, canonical)
            except Exception:  # pragma: no cover - ctx 实现异常时的兜底
                pass
        return total, consecutive

    def _sandbox_check(
        self, tool: RegisteredTool, args: Mapping[str, Any], ctx: Any
    ) -> ToolResult | None:
        """写副作用工具的沙箱检查（越界 → PERMISSION_DENIED）。"""
        sandbox = getattr(ctx, "sandbox", None) or self.sandbox
        raw_path = args.get("path")
        if not raw_path:
            return self._failure(
                "PERMISSION_DENIED",
                name=tool.name,
                role=getattr(ctx, "role", "") or "(未设置)",
                tools=self._available_names(getattr(ctx, "role", None)),
                tool=tool.name,
                detail="写副作用工具必须提供 path 参数",
            )
        if sandbox is None:
            return self._failure(
                "PERMISSION_DENIED",
                name=tool.name,
                role=getattr(ctx, "role", "") or "(未设置)",
                tools="(无)",
                tool=tool.name,
                detail="未配置沙箱根目录，拒绝一切写文件",
            )
        try:
            resolved = Path(str(raw_path)).resolve()
            root = Path(sandbox).resolve()
        except OSError:
            resolved, root = None, Path(sandbox).resolve()
        if resolved is None or not resolved.is_relative_to(root):
            return self._failure(
                "PERMISSION_DENIED",
                name=tool.name,
                role=getattr(ctx, "role", "") or "(未设置)",
                tools=self._available_names(getattr(ctx, "role", None)),
                tool=tool.name,
                detail=f"路径越界：{raw_path} 不在沙箱 {root} 内",
            )
        return None


# ------------------------------------------------------------------ 辅助


def accepts_ctx(fn: Callable[..., Any]) -> bool:
    """函数是否接受 ``ctx`` 关键字参数。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - 内建函数的兜底
        return False
    for pname, param in sig.parameters.items():
        if pname == "ctx" and param.kind in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return True
    return False


def build_arg_model(fn: Callable[..., Any], tool_name: str) -> type[BaseModel]:
    """按函数签名生成 pydantic 参数模型（``ctx`` 除外）。

    用 ``typing.get_type_hints`` 解析注解：模块里写了 ``from __future__ import
    annotations`` 时，注解是字符串，必须在**函数自己的模块命名空间**里求值，
    否则 ``Literal`` 之类的名字解析不到（pydantic 会报「not fully defined」）。
    """
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception:  # pragma: no cover - 注解不可解析时的兜底
        hints = {}
    fields: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if pname == "ctx":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(pname)
        if annotation is None:
            annotation = param.annotation if param.annotation is not inspect.Parameter.empty else Any
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[pname] = (annotation, default)
    model = create_model(  # type: ignore[call-overload]
        f"{tool_name}Args",
        __config__=ConfigDict(protected_namespaces=(), extra="forbid"),
        **fields,
    )
    return model


def _unpack_call(call: Any, index: int) -> tuple[str, str, Any]:
    """从 ``ToolCall`` / dict 里取出 ``(tool_call_id, name, raw_args)``。"""
    if isinstance(call, Mapping):
        call_id = str(call.get("id") or call.get("tool_call_id") or f"call_{index}")
        name = str(call.get("name") or "")
        raw = call.get("arguments")
        if raw is None:
            raw = call.get("arguments_raw")
        if isinstance(raw, Mapping):
            raw = dict(raw)
        return call_id, name, raw
    call_id = str(getattr(call, "id", None) or f"call_{index}")
    name = str(getattr(call, "name", "") or "")
    arguments = getattr(call, "arguments", None)
    if arguments is not None:
        raw: Any = dict(arguments)
    else:
        raw = getattr(call, "arguments_raw", None)
    parse_error = getattr(call, "parse_error", None)
    if parse_error:
        raw = _ParseError(str(parse_error), str(raw or ""))
    return call_id, name, raw


@dataclass(frozen=True)
class _ParseError:
    """上游 LLM 客户端已经报过的 JSON 解析错误（``ToolCall.parse_error``）。"""

    error: str
    raw: str
