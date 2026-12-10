"""LG2：LangGraph **同拓扑自建图** 对照基线（方案 §8.2 / §8.4）。

**LG2 要回答的问题**：把「编排拓扑」固定住，只换运行时（LangGraph vs 自研 MiniAgent），
差异到底来自哪里。因此它必须与 MiniAgent 的 A2（Supervisor 多智能体）**逐项对齐**：

1. **同拓扑**（§7.8）：task1 ``planner → solver_words → solver_sents → solver_emotion
   → assembler → verifier → router → {回灌某段(≤2 次/段) | END}``；
   task2 ``planner → solver_task2 → verifier → router → {solver_task2(≤2) | END}``。
   路由是**确定性规则函数**（不调 LLM、无副作用）。
2. **同上下文策略**（§8.2 硬对齐）：MiniAgent 每角色一份独立 messages（§7.9），
   因此 LG2 **不得**用单一共享的全局历史；本实现用**按角色分桶的子状态**
   ``state["role_messages"][role]``，assembler / verifier **不读**任何 solver 历史。
3. **同 ReAct 语义**（§7.6）：每个 solver 节点内部跑一个与 MiniAgent 等价的 ReAct 子循环
   （``ToolNode`` + ``tools_condition`` + 终端工具 ``submit_answer`` + 纯文本 JSON 兜底
   + 循环检测 + 强制收敛）。
4. **同字节**：system prompt 走 ``base.system_prompt``，模型侧 tools 数组走
   ``base.openai_tools``（因此 ``tools_sha256`` 对得上），工具错误回灌走
   ``base.tool_error_renderer``。
5. **同预算**（§8.4）：item 级全局 LLM 调用计数器（task1=12 / task2=8），
   ``recursion_limit = 4 * max_llm_calls`` **只是兜底**，不是预算。

**明确不做**：不使用 ``create_deep_agent``（预装摘要/记忆/子 agent 会污染对照）；
不 import ``miniagent.eval``（金标隔离）。

**依赖说明**：本模块 import 了 ``miniagent.agents.supervisor`` / ``miniagent.agents.loop``
的**纯函数**（``section_item`` / ``_instruction`` / ``violation_section`` /
``extract_json_object`` / ``validate_record`` / 固定文案常量）。这是**有意的偏离**：
这些函数直接决定**发给模型的用户消息字节**（段指令 + 该段题面 JSON）与
**回灌文案**，复制一份必然漂移，漂移会让 §8.4 的「prompt token 相差 ≤2%」契约测试失效。
两者都不 import ``miniagent.eval``。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import Annotated

from lgbaseline.base import (
    LGRunResult,
    langchain_tools,
    openai_tools,
    system_prompt,
    tool_error_renderer,
)
from miniagent.agents.budget import BudgetGuard
from miniagent.agents.loop import (
    BUDGET_HINT,
    SKIPPED_TEMPLATE,
    SUBMIT_REJECT_TEMPLATE,
    SUBMIT_TOOL_NAME,
    TEXT_FALLBACK_HINT,
    VALIDATION_ERROR_TAG,
    canonical_args,
    extract_json_object,
    validate_record,
)
from miniagent.agents.roles import PROJECT_ROOT, TaskSpec
from miniagent.agents.supervisor import _instruction as section_instruction
from miniagent.agents.supervisor import (
    effective_max_tokens,
    effective_run_limit,
    section_item,
    violation_section,
)
from miniagent.segments import ROLE_SECTIONS, validate_segment
from miniagent.tools.builtin.validate_output import validate_task1_output, validate_task2_output
from miniagent.tools.context import ToolContext
from miniagent.types import Budget

__all__ = [
    "LG2Config",
    "LG2Runner",
    "LG2State",
    "TASK1_ROLES",
    "TASK2_ROLES",
    "DEFAULT_MAX_SECTION_RETRIES",
    "DEFAULT_MAX_VALIDATOR_RETRIES",
    "SUMMARY_TAG",
    "TRUNCATION_MARK",
    "roles_for",
    "build_role_context",
]

# ------------------------------------------------------------------ 常量

#: task1 / task2 的 solver 角色顺序（与 MiniAgent ``agents/supervisor.py`` 一致）。
TASK1_ROLES: tuple[str, ...] = ("solver_words", "solver_sents", "solver_emotion")
TASK2_ROLES: tuple[str, ...] = ("solver_task2",)

#: 每段最多修订次数（§7.8：≤2 次/段；首次运行不计入修订）。
DEFAULT_MAX_SECTION_RETRIES = 2

#: 纯文本 JSON 兜底路径的最大校验重试次数（与 MiniAgent ``RoleSpec`` 默认一致）。
DEFAULT_MAX_VALIDATOR_RETRIES = 2

#: 上下文裁剪参数（与 ``miniagent.memory.context.ContextManager`` 默认一致）。
SUMMARY_TAG = "[EARLIER_CONTEXT_SUMMARY]"
TRUNCATION_MARK = "[已截断]"
DEFAULT_MAX_TURNS = 4
DEFAULT_MAX_TOOL_CHARS = 2000
SUMMARY_MAX_CHARS = 300
HEAD_CHARS = 200
TAIL_CHARS = 200


def roles_for(task_kind: str) -> tuple[str, ...]:
    """task1 / task2 的 solver 角色序列。"""
    return TASK2_ROLES if task_kind == "task2" else TASK1_ROLES


# ------------------------------------------------------------------ 状态 schema


def _merge_dicts(
    left: Mapping[str, Any] | None, right: Mapping[str, Any] | None
) -> dict[str, Any]:
    """字典合并 reducer（右侧覆盖同名键）。"""
    out = dict(left or {})
    out.update(dict(right or {}))
    return out


class LG2State(TypedDict, total=False):
    """LG2 的图状态。

    **上下文按角色分桶**（§8.2 硬对齐）：``role_messages`` 是 ``role -> messages`` 的字典，
    每个 solver 只读**自己**那一桶；assembler / verifier **不碰**它。
    绝不使用单一的全局 ``Annotated[list, add_messages]`` 历史。
    """

    item: dict[str, Any]
    task_kind: str
    task_id: str
    role_messages: Annotated[dict[str, list[BaseMessage]], _merge_dicts]
    role_usage: Annotated[dict[str, dict[str, Any]], _merge_dicts]
    sections: Annotated[dict[str, dict[str, Any]], _merge_dicts]
    attempts: Annotated[dict[str, int], _merge_dicts]
    feedback: Annotated[dict[str, str], _merge_dicts]
    routed_violations: Annotated[dict[str, list[str]], _merge_dicts]
    pending_roles: list[str]
    record: dict[str, Any]
    missing_parts: list[str]
    violations: list[str]
    unmapped_violations: list[str]
    coverage: dict[str, Any]
    verified_ok: bool
    degraded: bool
    termination: str
    node_visits: int


# ------------------------------------------------------------------ 上下文构建（对齐 §7.9）


def _content_of(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return str(content)


def _group_turns(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    """把消息序列切成「轮」：assistant（带 tool_calls）+ 其后所有 tool 消息算一轮。"""
    turns: list[list[BaseMessage]] = []
    index = 0
    total = len(messages)
    while index < total:
        message = messages[index]
        turn: list[BaseMessage] = [message]
        index += 1
        if getattr(message, "type", "") == "ai" and getattr(message, "tool_calls", None):
            while index < total and getattr(messages[index], "type", "") == "tool":
                turn.append(messages[index])
                index += 1
        turns.append(turn)
    return turns


def _fallback_summary(older: Sequence[Sequence[BaseMessage]]) -> str:
    """降级摘要：每轮保留首尾各 200 字（§7.9 第 4 项，不调 LLM）。"""
    parts: list[str] = []
    for turn in older:
        text = "\n".join(_content_of(m) for m in turn)
        if len(text) <= HEAD_CHARS + TAIL_CHARS:
            parts.append(text)
            continue
        head = text[:HEAD_CHARS]
        tail = text[-TAIL_CHARS:]
        parts.append(f"{head}…{TRUNCATION_MARK}…{tail}")
    return "\n".join(p for p in parts if p)


def _prepare_turn(turn: Sequence[BaseMessage]) -> list[BaseMessage]:
    """轮内消息：tool 结果超长则截断并标注（§7.9 第 2 项）。"""
    prepared: list[BaseMessage] = []
    for message in turn:
        content = _content_of(message)
        if getattr(message, "type", "") == "tool" and len(content) > DEFAULT_MAX_TOOL_CHARS:
            prepared.append(
                ToolMessage(
                    content=content[:DEFAULT_MAX_TOOL_CHARS] + "…" + TRUNCATION_MARK,
                    tool_call_id=getattr(message, "tool_call_id", "") or "",
                    name=getattr(message, "name", None),
                )
            )
            continue
        prepared.append(message)
    return prepared


def _kept_history(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """按 ContextManager 的裁剪规则挑出「保留在上下文里的那几轮」的**原始**消息。

    与 :func:`build_role_context` 的裁剪口径一致，但返回**未被截断**的原对象
    （MiniAgent 的 ``Memory.record`` 存的是原始消息，截断只发生在发送时）。
    """
    turns = _group_turns(list(history))
    keep = turns[-DEFAULT_MAX_TURNS:] if DEFAULT_MAX_TURNS > 0 else []
    return [message for turn in keep for message in turn]


def build_role_context(
    *,
    system: str,
    history: Sequence[BaseMessage],
    task: TaskSpec,
    long_term: str | None = None,
) -> list[BaseMessage]:
    """构建某个角色这一轮的消息序列（与 MiniAgent 的 ContextManager 同构）。

    顺序固定为：``system`` → （可选的摘要 user 消息）→ 最近 K 轮历史 → user 任务消息。
    ``history`` 只应包含**该角色自己**的 assistant / tool 消息。
    """
    system_text = system if isinstance(system, str) else str(system)
    if long_term:
        system_text = system + "\n\n" + long_term

    turns = _group_turns(list(history))
    keep = turns[-DEFAULT_MAX_TURNS:] if DEFAULT_MAX_TURNS > 0 else []
    older = turns[: len(turns) - len(keep)]

    messages: list[BaseMessage] = [SystemMessage(content=system_text)]
    if older:
        summary = _fallback_summary(older)
        if len(summary) > SUMMARY_MAX_CHARS:
            summary = summary[:SUMMARY_MAX_CHARS] + "…" + TRUNCATION_MARK
        messages.append(HumanMessage(content=f"{SUMMARY_TAG}\n{summary}"))
    for turn in keep:
        messages.extend(_prepare_turn(turn))
    messages.append(HumanMessage(content=str(task.render())))
    return messages


# ------------------------------------------------------------------ 配置


@dataclass
class LG2Config:
    """LG2 的运行配置（全部来自 ``configs/harness_contract.json``）。

    **模型端点**：LG2 自身不发请求，chat model 由运行器用
    :func:`lgbaseline.lg1.build_chat_model` 造，而那份配置的端点来自
    :func:`lgbaseline.lg1.resolve_track_endpoint`——**副轨 B 不需要**
    ``DEEPSEEK_BASE_URL``（base_url / model / api_key_env 与 MiniAgent 同源）。
    """

    task_kind: str = "task1"
    toolset_id: str = "task1_trackA"
    track: str = "trackA"
    #: item 级全局 LLM 调用上限（§8.4：task1=12 / task2=8）。
    max_llm_calls: int = 12
    max_tool_calls: int = 24
    max_prompt_tokens: int = 200_000
    max_cost_usd: float = 1.0
    max_wall_seconds: int = 300
    max_section_retries: int = DEFAULT_MAX_SECTION_RETRIES
    max_validator_retries: int = DEFAULT_MAX_VALIDATOR_RETRIES
    #: 超限时是否保留「最后一次候选」（§7.8：超限 → 用最后一次候选 + degraded=true）。
    keep_last_candidate: bool = True
    #: 采样（trackA：temperature 0.2 / max_tokens 512；seed 按 run 传入）。
    temperature: float = 0.2
    max_tokens: int = 512
    seed: int | None = None
    #: 长期记忆块（经验规则表），拼在 system 之后（与 MiniAgent 同口径）。
    long_term: str | None = None
    prompts_dir: Path | None = None
    configs_dir: Path | None = None
    #: 兜底用的图步数上限（§8.4：``4 * max_llm_calls``，**不是预算**）。
    recursion_limit: int | None = None

    @classmethod
    def from_contract(
        cls,
        *,
        task_kind: str = "task1",
        track: str = "trackA",
        toolset_id: str | None = None,
        contract_path: Path | str | None = None,
        seed: int | None = None,
        long_term: str | None = None,
        **overrides: Any,
    ) -> "LG2Config":
        """从 harness 契约构造配置（两套框架读同一份契约）。"""
        path = (
            Path(contract_path)
            if contract_path is not None
            else PROJECT_ROOT / "configs" / "harness_contract.json"
        )
        contract = json.loads(path.read_text(encoding="utf-8"))
        sampling = (contract.get("sampling") or {}).get(track) or {}
        budget = contract.get("budget") or {}
        limits = contract.get("max_llm_calls") or {}
        cfg = cls(
            task_kind=task_kind,
            toolset_id=toolset_id or f"{task_kind}_{track}",
            track=track,
            max_llm_calls=int(limits.get(task_kind, 12)),
            max_tool_calls=int(budget.get("max_tool_calls", 24)),
            max_prompt_tokens=int(budget.get("max_prompt_tokens", 200_000)),
            max_cost_usd=float(budget.get("max_cost_usd", 1.0)),
            max_wall_seconds=int(budget.get("max_wall_seconds", 300)),
            max_validator_retries=int(
                contract.get("max_validator_retries", DEFAULT_MAX_VALIDATOR_RETRIES)
            ),
            temperature=float(sampling.get("temperature", 0.2)),
            max_tokens=int(sampling.get("max_tokens", 512)),
            seed=seed,
            long_term=long_term,
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(cfg, key, value)
        return cfg

    def effective_recursion_limit(self) -> int:
        """``recursion_limit`` = ``4 * max_llm_calls``（§8.4：仅兜底，不是预算）。"""
        if self.recursion_limit is not None:
            return int(self.recursion_limit)
        return 4 * int(self.max_llm_calls)


# ------------------------------------------------------------------ 工具执行细节


def _tool_error_kind(content: str) -> str:
    """从 ``[TOOL_ERROR:<kind>]`` 开头里取 kind（不是该前缀则返回空串）。"""
    if not content.startswith("[TOOL_ERROR:"):
        return ""
    end = content.find("]")
    if end < 0:
        return ""
    return content[len("[TOOL_ERROR:") : end]


def _submit_violations(
    args: Mapping[str, Any],
    *,
    role: str,
    task_kind: str,
    qa_words: Sequence[str],
    qa_sents: Sequence[str],
) -> list[str]:
    """复算 ``submit_answer`` 的段内校验结果。

    与 ``miniagent.tools.builtin.submit_answer`` **同一份规则**
    （``miniagent.segments.validate_segment``），因此与 MiniAgent 的判定逐字节一致。
    """
    if task_kind == "task2" or role == "solver_task2":
        record: dict[str, Any] = {
            "idx": args.get("idx"),
            "flag": args.get("flag"),
            "answer": args.get("answer", ""),
        }
    else:
        record = {
            "idx": args.get("idx"),
            "ans_qa_words": args.get("ans_qa_words") or {},
            "ans_qa_sents": args.get("ans_qa_sents") or {},
            "choose_id": args.get("choose_id") or "",
        }
    return validate_segment(
        record,
        role=role,
        item={"qa_words": list(qa_words), "qa_sents": list(qa_sents)},
        task_kind=task_kind,
    )


def _reject_content(violations: Sequence[str], content: str) -> str:
    """``submit_answer`` 未通过时的回灌文案（与 MiniAgent 逐字节一致）。"""
    items = [str(item).strip() for item in violations if str(item).strip()]
    if not items:
        kind = _tool_error_kind(content) or "NONE"
        items = [f"error_kind={kind}", str(content)[:200]]
    body = "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1))
    return SUBMIT_REJECT_TEMPLATE.format(violations=body)


def _validation_feedback(violations: Sequence[str], *, unparsable: bool) -> str:
    """纯文本兜底路径的修复提示（与 MiniAgent 逐字节一致）。"""
    body = "\n".join(f"{index}. {item}" for index, item in enumerate(violations, 1))
    hint = TEXT_FALLBACK_HINT if unparsable else "请按上述问题修正后重新提交。"
    return (
        f"{VALIDATION_ERROR_TAG} 提交的答案未通过校验，未解决问题：\n{body}\n"
        f"修复提示：{hint}"
    )


# ------------------------------------------------------------------ 运行器


class LG2Runner:
    """LG2 的运行器：手写 ``StateGraph``，跑一条 item。

    **每条 item 一套全新对象**（Budget / BudgetGuard / 图），因此实例本身可以并发复用。
    """

    def __init__(
        self,
        *,
        model: Any,
        registry: Any,
        config: LG2Config | None = None,
    ) -> None:
        self._model = model
        self._registry = registry
        self._config = config or LG2Config()

    # ------------------------------------------------------------------ 对外 API
    @property
    def config(self) -> LG2Config:
        return self._config

    async def run_item(self, item: Mapping[str, Any]) -> LGRunResult:
        """跑完一条 item，返回 :class:`lgbaseline.base.LGRunResult`。"""
        cfg = self._config
        task_kind = cfg.task_kind
        roles = roles_for(task_kind)
        budget = Budget(
            max_llm_calls=int(cfg.max_llm_calls),
            max_tool_calls=int(cfg.max_tool_calls),
            max_prompt_tokens=int(cfg.max_prompt_tokens),
            max_cost_usd=float(cfg.max_cost_usd),
            max_wall_seconds=int(cfg.max_wall_seconds),
        )
        guard = BudgetGuard(budget)

        state: dict[str, Any] = {
            "item": dict(item),
            "task_kind": task_kind,
            "task_id": f"item-{item.get('idx')}",
            "role_messages": {},
            "role_usage": {},
            "sections": {},
            "attempts": {role: 0 for role in roles},
            "feedback": {},
            "routed_violations": {},
            "pending_roles": list(roles),
            "record": {},
            "missing_parts": [],
            "violations": [],
            "unmapped_violations": [],
            "coverage": {},
            "verified_ok": False,
            "degraded": False,
            "termination": "ok",
            "node_visits": 0,
        }

        graph = self._build_graph(roles=roles, budget=budget, guard=guard)
        final = await graph.ainvoke(
            state,
            config={"recursion_limit": cfg.effective_recursion_limit()},
        )

        result = LGRunResult(
            record=dict(final.get("record") or {}),
            llm_calls=int(budget.llm_calls),
            tool_calls=int(budget.tool_calls),
            prompt_tokens=int(budget.prompt_tokens),
            completion_tokens=int(budget.completion_tokens),
            cached_tokens=int(budget.cached_tokens),
            termination=str(final.get("termination") or "ok"),
            degraded=bool(final.get("degraded")),
            notes=self._collect_notes(final),
        )
        # 契约测试要用：per-role 调用次数与 token 计数（§8.2）。
        result.role_usage = dict(final.get("role_usage") or {})  # type: ignore[attr-defined]
        # 角色分桶的历史（契约/对齐测试要用；与 MiniAgent 的 ``Memory`` 桶对应）。
        result.role_messages = dict(final.get("role_messages") or {})  # type: ignore[attr-defined]
        result.sections = dict(final.get("sections") or {})  # type: ignore[attr-defined]
        result.attempts = dict(final.get("attempts") or {})  # type: ignore[attr-defined]
        result.missing_parts = list(final.get("missing_parts") or [])  # type: ignore[attr-defined]
        result.violations = list(final.get("violations") or [])  # type: ignore[attr-defined]
        result.coverage = dict(final.get("coverage") or {})  # type: ignore[attr-defined]
        result.budget_snapshot = guard.snapshot()  # type: ignore[attr-defined]
        return result

    # ------------------------------------------------------------------ 图构建
    def _build_graph(self, *, roles: Sequence[str], budget: Budget, guard: BudgetGuard):
        g = StateGraph(LG2State)
        g.add_node("planner", self._planner_node)
        for role in roles:
            g.add_node(role, self._solver_node(role=role, budget=budget, guard=guard))
        g.add_node("assembler", self._assembler_node)
        g.add_node("verifier", self._verifier_node)
        g.add_node("router", self._router_node(budget=budget, guard=guard))

        g.add_edge(START, "planner")
        g.add_edge("planner", roles[0])
        for src, dst in zip(roles, roles[1:]):
            g.add_edge(src, dst)
        g.add_edge(roles[-1], "assembler")
        g.add_edge("assembler", "verifier")
        g.add_edge("verifier", "router")
        g.add_conditional_edges("router", self._route, self._path_map(roles))
        return g.compile()

    @staticmethod
    def _path_map(roles: Sequence[str]) -> dict[str, str]:
        """条件边的 ``path_map``：覆盖所有可能的返回值（§8.4「router 全覆盖」）。"""
        path_map: dict[str, str] = {str(role): str(role) for role in roles}
        path_map[END] = END
        return path_map

    # ------------------------------------------------------------------ 节点
    def _planner_node(self, state: LG2State) -> dict[str, Any]:
        """确定性规划：不调 LLM，只把首轮要跑的角色写进 state。"""
        roles = roles_for(str(state.get("task_kind") or "task1"))
        return {
            "pending_roles": list(roles),
            "node_visits": int(state.get("node_visits", 0)) + 1,
        }

    def _solver_node(self, *, role: str, budget: Budget, guard: BudgetGuard):
        """一个 solver 角色节点：内部跑 ReAct 子循环。"""

        async def node(state: LG2State) -> dict[str, Any]:
            cfg = self._config
            visits = int(state.get("node_visits", 0)) + 1
            pending = list(state.get("pending_roles") or [])
            if role not in pending:
                # 回灌只跑出错那一段；本轮不需要跑的段直接空转（§7.8）。
                return {"node_visits": visits}

            exceeded = guard.check()
            if exceeded is not None:
                return {
                    "node_visits": visits,
                    "degraded": True,
                    "termination": exceeded,
                    "pending_roles": [],
                }

            attempt = int((state.get("attempts") or {}).get(role, 0)) + 1
            feedback = str((state.get("feedback") or {}).get(role, ""))
            item = dict(state.get("item") or {})
            task_kind = str(state.get("task_kind") or cfg.task_kind)
            section = ROLE_SECTIONS[role]
            task = TaskSpec(
                task_id=f"{state.get('task_id')}:{role}:{attempt}",
                task_kind=task_kind,
                item=section_item(item, section),
                instruction=section_instruction(section, feedback),
                extra={"role": role, "section": section, "attempt": attempt},
            )

            history = list((state.get("role_messages") or {}).get(role) or [])
            outcome = await self._run_react(
                role=role,
                task=task,
                history=history,
                budget=budget,
                task_kind=task_kind,
            )

            sections = dict(state.get("sections") or {})
            sections[role] = {
                "role": role,
                "section": section,
                "record": outcome["record"],
                "last_candidate": outcome["last_candidate"],
                "termination": outcome["termination"],
                "degraded": bool(outcome["degraded"]),
                "steps": int(outcome["steps"]),
                "tool_calls": int(outcome["tool_calls"]),
                "notes": list(outcome["notes"]),
            }
            attempts = dict(state.get("attempts") or {})
            attempts[role] = attempt
            role_messages = dict(state.get("role_messages") or {})
            role_messages[role] = outcome["history"]
            role_usage = dict(state.get("role_usage") or {})
            role_usage[role] = outcome["usage"]
            # **不**在这里写全局 ``degraded`` / ``termination``：MiniAgent 的
            # Supervisor 也是这样（段级失败只记在 sections 里），全局终止原因由
            # **router** 依据共享 Budget 判定 —— 这样两侧的 termination 口径一致。
            return {
                "node_visits": visits,
                "sections": sections,
                "attempts": attempts,
                "pending_roles": [r for r in pending if r != role],
                "role_messages": role_messages,
                "role_usage": role_usage,
            }

        return node

    def _assembler_node(self, state: LG2State) -> dict[str, Any]:
        """纯代码合并：**只取每个角色拥有的那一段**（``segments.ROLE_SECTIONS``）。

        **不读任何 solver 历史**（§8.2 硬对齐）：只看 ``sections`` 里的段结果。
        """
        item = dict(state.get("item") or {})
        sections = dict(state.get("sections") or {})
        task_kind = str(state.get("task_kind") or "task1")

        if task_kind == "task2":
            record: dict[str, Any] = {"idx": item.get("idx"), "flag": None, "answer": ""}
            missing: list[str] = []
            sec = sections.get("solver_task2") or {}
            src = sec.get("record") or {}
            if "flag" not in src or src.get("flag") is None:
                missing.append("flag")
            else:
                record["flag"] = src.get("flag")
                record["answer"] = src.get("answer", "")
            return {
                "record": record,
                "missing_parts": missing,
                "node_visits": int(state.get("node_visits", 0)) + 1,
            }

        record = {
            "idx": item.get("idx"),
            "ans_qa_words": {},
            "ans_qa_sents": {},
            "choose_id": "",
        }
        missing = []
        for role in roles_for(task_kind):
            section = ROLE_SECTIONS[role]
            sec = sections.get(role) or {}
            src = sec.get("record") or {}
            value = src.get(section)
            empty = value is None or (isinstance(value, (dict, list, str)) and len(value) == 0)
            if empty:
                missing.append(section)
                record[section] = {} if section.startswith("ans_qa") else ""
            else:
                record[section] = value
        return {
            "record": record,
            "missing_parts": missing,
            "node_visits": int(state.get("node_visits", 0)) + 1,
        }

    def _verifier_node(self, state: LG2State) -> dict[str, Any]:
        """整体校验 + 跨段一致性；把 violations 精确路由到段。

        **不读任何 solver 历史**（§8.2 硬对齐）：只看 ``item`` 与合并后的 ``record``。
        """
        item_json = json.dumps(state.get("item") or {}, ensure_ascii=False, sort_keys=True)
        record_json = json.dumps(state.get("record") or {}, ensure_ascii=False, sort_keys=True)
        task_kind = str(state.get("task_kind") or "task1")
        fn = validate_task2_output if task_kind == "task2" else validate_task1_output
        out = fn(item_json, record_json)

        violations = [str(v) for v in (out.get("violations") or [])]
        routed: dict[str, list[str]] = {}
        unmapped: list[str] = []
        for text in violations:
            section = violation_section(text)
            if section is None:
                unmapped.append(text)
            else:
                routed.setdefault(section, []).append(text)

        return {
            "violations": violations,
            "routed_violations": routed,
            "unmapped_violations": unmapped,
            "coverage": dict(out.get("coverage") or {}),
            "verified_ok": bool(out.get("ok")),
            "node_visits": int(state.get("node_visits", 0)) + 1,
        }

    def _router_node(self, *, budget: Budget, guard: BudgetGuard):
        """确定性规则路由（不调 LLM、无副作用）。

        规则（与 MiniAgent ``Supervisor._router_node`` 同序）：
        1. 整体校验通过 → 结束；
        2. 预算已超限 → 结束并落 ``degraded`` + 对应 ``termination``；
        3. 节点访问数超过兜底上限 → 结束并落 ``degraded``；
        4. 按固定角色顺序找**第一个**「有 routed violations 且仍有修订次数」的角色 → 只回灌它；
        5. 否则结束并落 ``degraded`` + ``validator_exhausted``。
        """

        def node(state: LG2State) -> dict[str, Any]:
            cfg = self._config
            roles = roles_for(str(state.get("task_kind") or "task1"))
            visits = int(state.get("node_visits", 0)) + 1
            if state.get("verified_ok"):
                return {"pending_roles": [], "node_visits": visits}

            # 预算判定与 MiniAgent 同口径：**用共享的 item 级 Budget**（不是各节点自己的计数）。
            exceeded = guard.check()
            if exceeded is not None:
                return {
                    "pending_roles": [],
                    "degraded": True,
                    "termination": exceeded,
                    "node_visits": visits,
                }

            cap = self._node_cap(roles, max_section_retries=int(cfg.max_section_retries))
            if visits > cap:
                return {
                    "pending_roles": [],
                    "degraded": True,
                    "termination": "validator_exhausted",
                    "node_visits": visits,
                }

            routed = dict(state.get("routed_violations") or {})
            attempts = dict(state.get("attempts") or {})
            for role in roles:
                section = ROLE_SECTIONS[role]
                if not routed.get(section):
                    continue
                if int(attempts.get(role, 0)) >= 1 + int(cfg.max_section_retries):
                    continue
                feedback = {role: "\n".join(f"- {v}" for v in routed[section])}
                return {
                    "pending_roles": [role],
                    "feedback": feedback,
                    "node_visits": visits,
                }

            return {
                "pending_roles": [],
                "degraded": True,
                "termination": "validator_exhausted",
                "node_visits": visits,
            }

        return node

    @staticmethod
    def _route(state: LG2State) -> str:
        """条件边：读 router 写下的 ``pending_roles``，空则 ``END``（确定性、无副作用）。

        返回值集合 = ``path_map`` 的键全集（§8.4「router 全覆盖」由单测穷举保证）。
        """
        pending = list(state.get("pending_roles") or [])
        return str(pending[0]) if pending else END

    # ------------------------------------------------------------------ ReAct 子循环
    async def _run_react(
        self,
        *,
        role: str,
        task: TaskSpec,
        history: list[BaseMessage],
        budget: Budget,
        task_kind: str,
    ) -> dict[str, Any]:
        """与 MiniAgent ``AgentLoop`` 语义等价的 ReAct 子循环（§7.6）。

        流程：system + 该角色自己的历史 + user 任务消息 → LLM → 有 tool_calls 就执行工具
        （``ToolNode``）→ 命中终端工具 ``submit_answer`` 则按 accepted 判定终止 → 否则
        继续；无 tool_calls 则走纯文本 JSON 兜底路径。
        """
        cfg = self._config
        registry = self._registry
        keep_last_candidate = bool(cfg.keep_last_candidate)
        prompt = system_prompt(role, prompts_dir=cfg.prompts_dir)

        ctx = ToolContext(
            budget=budget,
            item_idx=task.item_idx,
            role=role,
            notes={},
            qa_words=[str(x) for x in (task.item.get("qa_words") or [])],
            qa_sents=[str(x) for x in (task.item.get("qa_sents") or [])],
        )
        tools = langchain_tools(registry, role=role, ctx_factory=lambda: ctx)
        tool_node = ToolNode(tools, handle_tool_errors=tool_error_renderer)

        messages = build_role_context(
            system=prompt,
            history=history,
            task=task,
            long_term=cfg.long_term,
        )
        #: MiniAgent 的 ``Memory.record`` 口径（§7.9 短期记忆）：
        #: **只写回「本轮新增」的消息**（初始构建之后追加的那些）。
        #: 旧历史已经在桶里，再写一遍会让角色桶在回灌重试时**每重试一次翻一倍**
        #: （重复内容把 K=4 的上下文窗口占满）。本实现与 MiniAgent 同口径，
        #: 否则重试路径上的 prompt 字节会与 MiniAgent 不同（§8.2 硬对齐）。
        #: user / system 消息不写进桶（与 ``Memory.record`` 的过滤一致）。
        bucket: list[BaseMessage] = list(history)
        #: 初始构建的消息条数 → ``messages[base_len:]`` 即「本轮新增」。
        base_len = len(messages)
        notes: list[str] = []
        validator_retries = 0
        last_record: dict[str, Any] | None = None
        #: **最后一次候选**（§7.8「超限 → 用最后一次候选 + degraded=true」）：
        #: 最近一次 ``submit_answer`` 的参数或最近一次可解析的 JSON。
        last_candidate: dict[str, Any] | None = None
        tool_calls_total = 0
        steps = 0
        repeat = 0
        last_fingerprint: tuple[str, str] | None = None
        disabled: set[str] = set()
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

        def finish(
            *, ok: bool, termination: str, record: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            final_record = record
            if final_record is None and keep_last_candidate:
                final_record = last_candidate
            # 与 MiniAgent ``Memory.record`` 同口径：**只**把「本轮新增」的
            # assistant / tool 消息追加到角色桶（初始构建里从旧历史裁剪后保留的
            # 那几条**不再重复写入**，因此回灌重试时角色桶不会翻倍）。
            final_history = list(bucket) + [
                m for m in messages[base_len:] if getattr(m, "type", "") in ("ai", "tool")
            ]
            return {
                "record": final_record,
                "last_candidate": last_candidate,
                "termination": termination,
                "degraded": not ok,
                "steps": steps,
                "tool_calls": tool_calls_total,
                "notes": notes,
                "history": final_history,
                "usage": {
                    "llm_calls": steps,
                    "tool_calls": tool_calls_total,
                    "prompt_tokens": int(usage["prompt_tokens"]),
                    "completion_tokens": int(usage["completion_tokens"]),
                    "cached_tokens": int(usage["cached_tokens"]),
                },
            }

        while True:
            exceeded = budget.exceeded()
            if exceeded is not None:
                notes.append(f"预算超限终止：{exceeded}")
                return finish(ok=False, termination=str(exceeded), record=last_record)
            # 与 MiniAgent 同口径的降级阶梯（§7.11）：进入「强制 submit_answer」级后，
            # 本次 run 的上限被压到「只剩 1 次调用」；否则超限 item 上两侧调用次数会分叉。
            run_limit = effective_run_limit(
                guard=BudgetGuard(budget), budget=budget, role_cap=int(cfg.max_llm_calls)
            )
            if int(budget.llm_calls) >= run_limit:
                notes.append(f"达到 LLM 调用上限：{budget.llm_calls}/{run_limit}")
                return finish(ok=False, termination="max_llm_calls", record=last_record)

            # ---- 强制收敛（§7.6 第 5 步）：预算提示只能是 user 消息，不得改写 system。
            llm_calls_left = min(
                int(budget.llm_calls_left), run_limit - int(budget.llm_calls)
            )
            forced = llm_calls_left <= 1
            if forced:
                messages.append(HumanMessage(content=BUDGET_HINT))
                notes.append(
                    "强制收敛：预算只剩最后 1 次 LLM 调用，已切换 tool_choice=submit_answer"
                )

            # ---- 调 LLM
            steps += 1
            budget.llm_calls += 1
            try:
                response = await self._call_model(
                    messages,
                    role=role,
                    forced=forced,
                    # 降级阶梯「收紧 max_tokens」：与 MiniAgent 同口径，始终以**原始上限**为基数。
                    max_tokens=effective_max_tokens(
                        guard=BudgetGuard(budget), base=int(cfg.max_tokens)
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - 归一化成 llm_error
                notes.append(f"llm_error: {type(exc).__name__}: {exc}")
                return finish(ok=False, termination="llm_error", record=last_record)

            # 记账：``delta`` = **本次**调用的 usage。
            # item 级 ``budget`` 只能累加 delta（各次调用之和）；
            # 若在这里加角色级累计值 ``usage``，第 k 次调用会把「前 k 次之和」
            # 再加一遍 → 三角累加（token 计数被放大）。角色级累计值 ``usage``
            # 本身语义不变（用于 ``role_usage`` / 落盘）。
            delta = self._add_usage(usage, response)
            budget.prompt_tokens += int(delta["prompt_tokens"])
            budget.completion_tokens += int(delta["completion_tokens"])
            budget.cached_tokens += int(delta["cached_tokens"])

            ai_message = (
                response if isinstance(response, AIMessage) else AIMessage(content=str(response))
            )
            messages.append(ai_message)

            if tools_condition({"messages": [ai_message]}, messages_key="messages") == "tools":
                tool_messages, skipped = await self._run_tools(
                    tool_node=tool_node,
                    ai_message=ai_message,
                    disabled=disabled,
                )
                tool_calls_total += len(getattr(ai_message, "tool_calls", []) or [])
                # 与 MiniAgent 一致：``AgentLoop`` 与 ``ToolRegistry`` 各记一次工具调用
                # （MiniAgent 的 Budget 因此是双计数），这里保持同样口径。
                budget.tool_calls += len(getattr(ai_message, "tool_calls", []) or [])

                submit_call = self._find_submit(ai_message)
                accepted = False
                submit_violations: list[str] = []
                if submit_call is not None:
                    content = self._content_of_call(tool_messages, submit_call.get("id"))
                    if not _tool_error_kind(content):
                        submit_violations = _submit_violations(
                            submit_call.get("args") or {},
                            role=role,
                            task_kind=task_kind,
                            qa_words=ctx.qa_words,
                            qa_sents=ctx.qa_sents,
                        )
                        accepted = not submit_violations
                    # 最后一次候选：与 MiniAgent 的 ``state.last_record`` 同口径——**只有被接受**
                    # 的提交才算候选（否则失败路径落盘的 record 会与 MiniAgent 不同）。
                    if accepted:
                        candidate = dict(submit_call.get("args") or {})
                        if candidate:
                            last_candidate = candidate

                # 未通过 → violations 作为该条 tool 消息的内容回灌（§7.6 第 3 步）。
                if submit_call is not None and not accepted:
                    for message in tool_messages:
                        if message.tool_call_id == str(submit_call.get("id") or ""):
                            message.content = _reject_content(
                                submit_violations, _content_of(message)
                            )
                            break
                for message in [*tool_messages, *skipped]:
                    messages.append(message)

                if accepted and submit_call is not None:
                    last_record = dict(submit_call.get("args") or {})
                    return finish(ok=True, termination="ok", record=last_record)

                # ---- 循环检测（§7.6 第 6 步）
                for call in getattr(ai_message, "tool_calls", []) or []:
                    fingerprint = (
                        str(call.get("name") or ""),
                        canonical_args(call.get("args") or {}),
                    )
                    if fingerprint == last_fingerprint:
                        repeat += 1
                    else:
                        last_fingerprint = fingerprint
                        repeat = 1
                    if repeat == 2 and fingerprint[0] not in disabled:
                        disabled.add(fingerprint[0])
                        notes.append(
                            f"工具 {fingerprint[0]} 连续 2 次相同调用：下一次调用禁用该工具"
                        )
                    elif repeat >= 3:
                        notes.append("循环检测：连续 3 次相同工具调用，终止")
                        return finish(
                            ok=False, termination="loop_detected", record=last_record
                        )
                continue

            # ---- 无 tool_calls：纯文本 JSON 兜底（§7.6 第 4 步）
            content = _content_of(ai_message)
            record = extract_json_object(content)
            if record is None:
                violations = ["回复中找不到可解析的 JSON 对象。"]
                unparsable = True
            else:
                violations = validate_record(record, role=role, task=task)
                unparsable = False
                last_record = record
                last_candidate = record

            if not violations:
                return finish(ok=True, termination="ok", record=record)

            validator_retries += 1
            if validator_retries > int(cfg.max_validator_retries):
                notes.append(f"校验重试耗尽：{validator_retries} 次")
                return finish(ok=False, termination="validator_exhausted", record=last_record)
            messages.append(
                HumanMessage(content=_validation_feedback(violations, unparsable=unparsable))
            )

    # ------------------------------------------------------------------ 工具执行
    async def _run_tools(
        self,
        *,
        tool_node: ToolNode,
        ai_message: AIMessage,
        disabled: set[str],
    ) -> tuple[list[ToolMessage], list[ToolMessage]]:
        """执行工具调用：``ToolNode`` 负责真正执行，被禁用的工具走 ``[SKIPPED]`` 占位。

        返回 ``(按调用顺序排列的 tool 消息, 额外的 SKIPPED 消息)``。
        """
        calls = list(getattr(ai_message, "tool_calls", []) or [])
        enabled = [c for c in calls if str(c.get("name")) not in disabled]
        skipped: list[ToolMessage] = []
        for call in calls:
            if str(call.get("name")) in disabled:
                reason = f"工具 {call.get('name')} 因重复调用被禁用"
                skipped.append(
                    ToolMessage(
                        content=SKIPPED_TEMPLATE.format(reason=reason),
                        tool_call_id=str(call.get("id") or ""),
                        name=str(call.get("name") or ""),
                    )
                )

        if not enabled:
            return [], skipped

        trimmed = AIMessage(content=getattr(ai_message, "content", "") or "", tool_calls=enabled)
        out = await tool_node.ainvoke({"messages": [trimmed]})
        produced = list(out.get("messages") or [])
        by_id = {m.tool_call_id: m for m in produced}
        ordered: list[ToolMessage] = []
        for call in calls:
            message = by_id.get(str(call.get("id") or ""))
            if message is not None:
                ordered.append(message)
        return ordered, skipped

    @staticmethod
    def _find_submit(ai_message: AIMessage) -> dict[str, Any] | None:
        for call in getattr(ai_message, "tool_calls", []) or []:
            if str(call.get("name")) == SUBMIT_TOOL_NAME:
                return dict(call)
        return None

    @staticmethod
    def _content_of_call(messages: Sequence[ToolMessage], call_id: Any) -> str:
        for message in messages:
            if message.tool_call_id == str(call_id or ""):
                return _content_of(message)
        return ""

    # ------------------------------------------------------------------ 模型调用
    def _call_model(
        self,
        messages: Sequence[BaseMessage],
        *,
        role: str,
        forced: bool,
        max_tokens: int | None = None,
    ) -> Any:
        """调模型。

        **模型侧必须是 ``base.openai_tools`` 那份数组**（否则 ``tools_sha256`` 对不上）。
        强制收敛时额外带具名 ``tool_choice=submit_answer``（契约 ``tool_choice.final_step``）。
        ``max_tokens`` 由调用方按降级阶梯（§7.11）算好后传入，缺省用配置值。
        """
        cfg = self._config
        tools = openai_tools(self._registry, role=role)
        kwargs: dict[str, Any] = {
            "tools": tools,
            "max_tokens": int(max_tokens if max_tokens is not None else cfg.max_tokens),
        }
        if forced:
            kwargs["tool_choice"] = {
                "type": "function",
                "function": {"name": SUBMIT_TOOL_NAME},
            }
        try:
            bound = self._model.bind(**kwargs)
        except TypeError:  # pragma: no cover - 假模型不支持 bind kwargs 时的兜底
            bound = self._model
        # 传**活引用**：runner 之后会往同一个 list 里追加 tool 消息，
        # 观测与断言要能看到「模型这一轮之后收到的 observation」。
        return _maybe_await(bound.ainvoke(messages))

    @staticmethod
    def _add_usage(usage: dict[str, int], response: Any) -> dict[str, int]:
        """把本次调用的 usage 累加进本角色的计数（缺 usage 时按 0 计）。

        **返回本次调用的增量**（delta），供 **item 级** ``budget`` 记账使用。

        .. warning::
            **坑（勿改回）**：``usage`` 是**角色级累计值**（本角色历次调用之和），
            而 item 级的 ``budget`` 必须记「**本次调用**的 usage」。
            若把角色级累计值直接加进 item 级 budget，第 k 次调用加进 budget 的
            却是「前 k 次之和」→ **三角累加**（token 计数被放大成 O(k²)）。
            因此这里返回 delta：角色级累计语义不变，item 级 budget 得到
            「各次调用 usage 之和」。
        """
        meta = getattr(response, "usage_metadata", None) or {}
        if not isinstance(meta, Mapping):
            meta = {}
        details = meta.get("input_token_details") or {}
        cached = 0
        if isinstance(details, Mapping):
            cached = int(details.get("cache_read") or 0)
        delta = {
            "prompt_tokens": int(meta.get("input_tokens") or 0),
            "completion_tokens": int(meta.get("output_tokens") or 0),
            "cached_tokens": cached,
        }
        usage["prompt_tokens"] += delta["prompt_tokens"]
        usage["completion_tokens"] += delta["completion_tokens"]
        usage["cached_tokens"] += delta["cached_tokens"]
        return delta

    # ------------------------------------------------------------------ 其它
    @staticmethod
    def _node_cap(roles: Sequence[str], *, max_section_retries: int) -> int:
        """节点访问数兜底上限（与 MiniAgent 同口径）。"""
        return (2 + len(roles)) + int(max_section_retries) * len(roles) * (len(roles) + 3)

    @staticmethod
    def _collect_notes(final: Mapping[str, Any]) -> list[str]:
        notes: list[str] = []
        for role, data in (final.get("sections") or {}).items():
            for note in data.get("notes") or []:
                notes.append(f"[{role}] {note}")
        return notes


async def _maybe_await(value: Any) -> Any:
    """兼容同步 / 异步模型实现。"""
    if hasattr(value, "__await__"):
        return await value
    return value
