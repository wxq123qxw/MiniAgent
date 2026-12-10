"""多智能体编排（方案 §7.8）。

**主轨口径必须诚实表述**：主轨的「多智能体」= **角色隔离的多个 solver agent + 确定性编排
+ 校验回灌循环**。Supervisor 的路由与 Verifier 都是**确定性代码，不调 LLM**，
因此它**不是** LLM 驱动的多智能体协商。只有当 ``ABL_LLM_ROUTER`` / ``ABL_LLM_VERIFIER``
真正跑过并有数据时，才可以在报告/README/对外材料里声称「LLM 驱动的编排」，
且必须同时给出与确定性版本的对比（§7.8 原文要求）。

**拓扑**

- task1：``START → planner → solver_words → solver_sents → solver_emotion → assembler
  → verifier → router → {solver_words|solver_sents|solver_emotion（回灌重试，≤2 次/段）| END}``
- task2：``START → planner → solver_task2 → verifier → router → solver_task2（≤2）| END``

回灌时**只跑出错的那一段**：``pending_roles`` 由 ``planner``（首轮=全部角色）与 ``router``
（回灌=单个角色）写入；不在 ``pending_roles`` 里的 solver 节点直接空转返回，
因此不会重跑已经合格的段（§7.8「避免整条 item 重跑」）。

**两层校验不重叠**（§7.8）：``submit_answer`` 只做**该段自身**的 schema 级校验
（见 :mod:`miniagent.segments`）；本模块的 Verifier 做**合并后的整体校验 + 跨段一致性**
（``validate_task1_output`` / ``validate_task2_output``），并把 violations 精确路由到段。

**与 S1/S2 其余分片的接线约定**

- ``Memory`` 靠 ``task.extra["role"]`` 知道角色；``AgentLoop`` 只读 memory 不回写，
  因此每段跑完后由本模块调用 ``memory.record(role, loop.last_new_messages)``——
  **只回写本轮新增的消息**（``last_messages`` 含 memory 注入的历史，回写它会让
  角色桶在回灌重试时重复膨胀）。
- ``assembler`` **按角色拥有的段合并**（``segments.ROLE_SECTIONS``）：只取
  ``solver_words`` 的 ``ans_qa_words``、``solver_sents`` 的 ``ans_qa_sents``、
  ``solver_emotion`` 的 ``choose_id``。schema 逼模型交出的其它字段一律丢弃——
  ``choose_id`` 是必填 enum，分段角色必然会交出一个幻觉字母，整条记录覆盖会污染情感答案。
- ``BudgetGuard`` 的降级事件由本模块写进 node span（``miniagent.degrade_level``）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from miniagent.agents.budget import BudgetGuard
from miniagent.agents.loop import AgentLoop
from miniagent.agents.roles import RoleSpec, TaskSpec, load_role_prompt, load_role_spec
from miniagent.graph import END, StateGraph
from miniagent.memory import ContextManager, Memory
from miniagent.segments import ROLE_SECTIONS
from miniagent.tools.builtin.validate_output import validate_task1_output, validate_task2_output
from miniagent.trace import NullTraceWriter
from miniagent.trace.context import use_span
from miniagent.types import Budget, Termination

#: task1 / task2 的 solver 角色顺序（**确定性**：路由、合并、回灌都按这个顺序）。
TASK1_ROLES: tuple[str, ...] = ("solver_words", "solver_sents", "solver_emotion")
TASK2_ROLES: tuple[str, ...] = ("solver_task2",)

#: 每段最多修订次数（§7.8：≤2 次/段）。首次运行不计入修订。
DEFAULT_MAX_SECTION_RETRIES = 2

#: 显式字段名优先于中文关键词（避免「词句」这类交叉词误判）。
_EXPLICIT_SECTION_KEYS: dict[str, tuple[str, ...]] = {
    "ans_qa_words": ("ans_qa_words", "qa_words"),
    "ans_qa_sents": ("ans_qa_sents", "qa_sents"),
    "choose_id": ("choose_id",),
}
_CHINESE_SECTION_KEYS: dict[str, tuple[str, ...]] = {
    "ans_qa_words": ("词条", "字词", "释义"),
    "ans_qa_sents": ("句条", "诗句", "翻译", "译文"),
    "choose_id": ("情感", "选项", "字母"),
}

_SECTION_INSTRUCTION: dict[str, str] = {
    "ans_qa_words": (
        "你只负责「字词释义」这一段：本题 qa_words 里的每个问句都要给出释义，"
        "用 submit_answer 提交 ans_qa_words。ans_qa_sents 与 choose_id **不是你的任务**，"
        "留空或随便填都可以，它们会被丢弃。"
    ),
    "ans_qa_sents": (
        "你只负责「诗句翻译」这一段：本题 qa_sents 里的每个问句都要给出白话译文，"
        "用 submit_answer 提交 ans_qa_sents。ans_qa_words 与 choose_id **不是你的任务**，"
        "留空或随便填都可以，它们会被丢弃。"
    ),
    "choose_id": (
        "你只负责「情感选择」这一段：从本题 choose 的四个选项里选出最贴合的一项，"
        "用 submit_answer 提交 choose_id（只填 A/B/C/D 一个字母）。"
        "ans_qa_words 与 ans_qa_sents **不是你的任务**，留空即可，它们会被丢弃。"
    ),
    "flag": (
        "判断本题诗句是否包含典故：包含则 flag=1 且 answer 必须以「典故名：」开头；"
        "不包含则 flag=0 且 answer 必须为空串。用 submit_answer 提交。"
    ),
}


def roles_for(task_kind: str) -> tuple[str, ...]:
    """task1 / task2 的 solver 角色序列。"""
    return TASK2_ROLES if task_kind == "task2" else TASK1_ROLES


def violation_section(text: str) -> str | None:
    """把一条 violation 映射到它所属的段；无法判断时返回 None（按「全局」处理）。

    先匹配显式字段名，再匹配中文关键词；顺序固定，因此映射是确定性的。
    """
    for section, keys in _EXPLICIT_SECTION_KEYS.items():
        if any(k in text for k in keys):
            return section
    for section, keys in _CHINESE_SECTION_KEYS.items():
        if any(k in text for k in keys):
            return section
    return None


def section_item(item: dict[str, Any], section: str) -> dict[str, Any]:
    """只暴露该段需要的题面字段（§7.8「该段的任务数据 JSON」）。

    保留 ``idx`` / ``title`` / ``content`` 等公共字段，**去掉其它段的问句与选项**，
    避免把别的段的题目塞进本段上下文（省 token，也避免模型越界作答）。
    """
    out = {
        k: v
        for k, v in item.items()
        if k not in ("qa_words", "qa_sents", "choose")
    }
    if section == "ans_qa_words":
        out["qa_words"] = list(item.get("qa_words") or [])
    elif section == "ans_qa_sents":
        out["qa_sents"] = list(item.get("qa_sents") or [])
    elif section == "choose_id":
        out["choose"] = item.get("choose") or {}
    return out


def _extract_json_object(text: str) -> Any:
    """从模型自由文本里抠出**第一个** JSON 对象（容错：允许 `````json`` 包裹）。

    消融 ``ABL_LLM_ROUTER`` / ``ABL_LLM_VERIFIER`` 用；解析失败返回 ``None``
    （调用方据此回落到确定性行为）。
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = raw.split("```", 2)[-1]
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    start = raw.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start : index + 1])
                except ValueError:
                    return None
    return None


def _instruction(section: str, feedback: str) -> str:
    text = _SECTION_INSTRUCTION.get(section, "")
    if feedback:
        text += (
            "\n\n上一轮整体校验未通过，请**只修正本段**（其它段由别的角色负责）：\n"
            + feedback
        )
    return text


def effective_run_limit(*, guard: BudgetGuard, budget: Budget, role_cap: int) -> int:
    """本次 run 的 LLM 调用上限。

    正常 = 角色上限；进入降级阶梯的「强制 ``submit_answer``」级之后压到**只剩 1 次调用**——
    ``AgentLoop`` 的强制收敛条件是 ``limit − budget.llm_calls <= 1``，因此这等于要求模型
    下一次就直接提交（§7.11 阶梯第 3 级，此前完全没接线）。
    """
    limit = int(role_cap)
    if guard.should_force_submit():
        limit = min(limit, int(budget.llm_calls) + 1)
    return max(1, limit)


def effective_max_tokens(*, guard: BudgetGuard, base: int) -> int:
    """本段的 ``max_tokens``：进入「收紧 max_tokens」级后按**原始上限**折算。

    必须以 ``base`` 为基数重复计算：若每次都拿「已经压低过的 ``loop.max_tokens``」再折半，
    回灌两次就会 512 → 256 → 128（不是「按原始上限收紧」）。
    """
    return int(guard.suggested_max_tokens(int(base))) if guard.level() >= 2 else int(base)


class _NoNotesMemory:
    """消融 ``ABL_NO_NOTES`` 用的空记忆：不注入历史，也不写回任何笔记。

    满足 ``agents.loop.MemoryProtocol``（``build_messages``）与本模块用到的
    ``record`` 接口，因此可以直接替掉 :class:`~miniagent.memory.store.Memory`。
    """

    def build_messages(self, task: Any) -> list[dict[str, Any]]:
        return []

    def record(self, role: str, messages: Sequence[dict[str, Any]]) -> int:
        return 0


@dataclass
class SectionResult:
    """一个 solver 段落的运行结果。"""

    role: str
    section: str
    record: dict[str, Any] | None = None
    termination: Termination = "ok"
    degraded: bool = False
    steps: int = 0
    tool_calls: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class SupervisorResult:
    """一条 item 的编排结果。"""

    record: dict[str, Any]
    missing_parts: list[str] = field(default_factory=list)
    degraded: bool = False
    termination: Termination = "ok"
    sections: dict[str, SectionResult] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    unmapped_violations: list[str] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    budget_snapshot: dict[str, Any] = field(default_factory=dict)
    graph_status: str = ""
    graph_steps: int = 0
    graph_error: str | None = None


class Supervisor:
    """把一条 item 编排成「多段 solver + 确定性校验回灌」。

    **每条 item 一套全新对象**（Budget / Memory / ContextManager / 三个 AgentLoop），
    因此实例本身可以并发复用；``run_item`` 之间不共享可变状态。
    """

    def __init__(
        self,
        *,
        llm: Any,
        registry: Any,
        toolset_id: str,
        task_kind: str = "task1",
        trace: Any | None = None,
        parent_span_id: str | None = None,
        prompts_dir: Any | None = None,
        configs_dir: Any | None = None,
        max_section_retries: int = DEFAULT_MAX_SECTION_RETRIES,
        per_role_max_llm_calls: int | None = None,
        budget_factory: Callable[[], Budget] | None = None,
        memory_factory: Callable[[Sequence[str]], Memory] | None = None,
        context_factory: Callable[[], ContextManager] | None = None,
        long_term: str | None = None,
        role_specs: dict[str, RoleSpec] | None = None,
        enable_verifier: bool = True,
        force_convergence: bool = True,
        enable_context_compression: bool = True,
        enable_notes: bool = True,
        feed_tool_errors: bool = True,
        require_tool_call: bool = False,
        strict_tools: bool = False,
        router_llm: Any | None = None,
        verifier_llm: Any | None = None,
        use_llm_router: bool = False,
        use_llm_verifier: bool = False,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._toolset_id = toolset_id
        self._task_kind = task_kind
        self._trace = trace or NullTraceWriter("null")
        #: ``invoke_workflow {node}`` span 的 parent（通常是 item 级根 span）。
        self._parent_span_id = parent_span_id
        self._prompts_dir = prompts_dir
        self._configs_dir = configs_dir
        self._max_section_retries = int(max_section_retries)
        self._per_role_max_llm_calls = per_role_max_llm_calls
        self._budget_factory = budget_factory
        self._memory_factory = memory_factory
        self._context_factory = context_factory
        self._long_term = long_term
        self._enable_verifier = bool(enable_verifier)
        #: 消融 ``ABL_TOOL_CHOICE_AUTO_FINAL``：关掉「预算只剩 1 次时强制 submit_answer」。
        self._force_convergence = bool(force_convergence)
        #: 消融 ``ABL_NO_CONTEXT_COMPRESSION``：关掉上下文压缩/裁剪。
        self._enable_context_compression = bool(enable_context_compression)
        #: 消融 ``ABL_NO_NOTES``：关掉 notes / 经验规则注入（长期规则块 + 历史写回）。
        self._enable_notes = bool(enable_notes)
        #: 消融 ``ABL_NO_TOOL_ERROR_FEEDBACK``：关掉工具错误结果回灌。
        self._feed_tool_errors = bool(feed_tool_errors)
        #: 消融 ``ABL_TOOL_CHOICE_REQUIRED``：强制 ``tool_choice=required``。
        self._require_tool_call = bool(require_tool_call)
        #: 消融 ``ABL_STRICT_TOOLS``：tools 数组改用 strict schema 形态。
        self._strict_tools = bool(strict_tools)
        #: 消融 ``ABL_LLM_ROUTER``：规划/路由角色改用 LLM（默认是确定性代码）。
        self._use_llm_router = bool(use_llm_router)
        self._router_llm = router_llm
        #: 消融 ``ABL_LLM_VERIFIER``：校验角色追加 LLM 自检（默认是确定性代码）。
        self._use_llm_verifier = bool(use_llm_verifier)
        self._verifier_llm = verifier_llm
        self._roles = roles_for(task_kind)
        self._role_specs = role_specs or {
            role: load_role_spec(
                role,
                toolset_id=toolset_id,
                task_kind=task_kind,
                prompts_dir=prompts_dir,
                configs_dir=configs_dir,
            )
            for role in self._roles
        }

    # ------------------------------------------------------------------ 对外 API
    async def run_item(self, item: dict[str, Any], *, run_id: str | None = None) -> SupervisorResult:
        """跑完一条 item，返回合并后的记录与过程信息。"""
        budget = self._budget_factory() if self._budget_factory else Budget()
        guard = BudgetGuard(budget)
        memory = (
            self._memory_factory(self._roles)
            if self._memory_factory
            else Memory(roles=self._roles)
        )
        if not self._enable_notes:
            # 消融 ``ABL_NO_NOTES``：不注入任何历史消息，也不写回任何笔记。
            memory = _NoNotesMemory()
        ctx = self._context_factory() if self._context_factory else ContextManager()
        if hasattr(ctx, "enable_compression"):
            ctx.enable_compression = self._enable_context_compression
        if self._enable_notes and self._long_term is not None and hasattr(ctx, "long_term"):
            ctx.long_term = self._long_term  # 经验规则表整段注入（确定性拼接，不破坏 system 字节稳定）

        loops = {
            role: AgentLoop(
                llm=self._llm,
                tools=self._registry,
                role=self._role_specs[role],
                memory=memory,
                ctx=ctx,
                trace=self._trace,
                budget=budget,
            )
            for role in self._roles
        }

        for loop in loops.values():
            # 消融 ABL_TOOL_CHOICE_AUTO_FINAL：关掉「预算只剩 1 次时强制 submit_answer」
            loop.force_convergence = self._force_convergence
            # 消融 ABL_TOOL_CHOICE_REQUIRED / ABL_NO_TOOL_ERROR_FEEDBACK
            loop.require_tool_call = self._require_tool_call
            loop.feed_tool_errors = self._feed_tool_errors
            # 消融 ABL_STRICT_TOOLS：tools 数组改用 strict 形态（走 beta base_url）
            loop.strict_tools = self._strict_tools

        state: dict[str, Any] = {
            "item": item,
            "task_id": f"item-{item.get('idx')}",
            "task_kind": self._task_kind,
            "sections": {},
            "attempts": {role: 0 for role in self._roles},
            "feedback": {},
            "pending_roles": list(self._roles),
            "record": {},
            "missing_parts": [],
            "violations": [],
            "routed_violations": {},
            "unmapped_violations": [],
            "coverage": {},
            "verified_ok": False,
            "degraded": False,
            "termination": "ok",
            "node_visits": 0,
        }

        graph = self._build_graph(loops, memory, guard, budget)
        graph_result = await graph.arun(state, run_id=run_id)

        final = graph_result.state
        return SupervisorResult(
            record=dict(final.get("record") or {}),
            missing_parts=list(final.get("missing_parts") or []),
            degraded=bool(final.get("degraded")),
            termination=final.get("termination", "ok"),
            sections={
                role: SectionResult(**data)
                for role, data in (final.get("sections") or {}).items()
            },
            attempts=dict(final.get("attempts") or {}),
            violations=list(final.get("violations") or []),
            unmapped_violations=list(final.get("unmapped_violations") or []),
            coverage=dict(final.get("coverage") or {}),
            budget_snapshot=guard.snapshot(),
            graph_status=str(getattr(graph_result, "status", "")),
            graph_steps=int(getattr(graph_result, "steps", 0) or 0),
            graph_error=getattr(graph_result, "error", None),
        )

    # ------------------------------------------------------------------ 图构建
    def _build_graph(
        self,
        loops: dict[str, AgentLoop],
        memory: Memory,
        guard: BudgetGuard,
        budget: Budget,
    ):
        g = StateGraph()
        g.add_node("planner", self._span("planner", self._planner_node, guard))
        for role in self._roles:
            g.add_node(
                role,
                self._span(
                    role,
                    self._make_solver_node(role, loops[role], memory, guard, budget),
                    guard,
                ),
            )
        g.add_node("assembler", self._span("assembler", self._assembler_node, guard))
        g.add_node("verifier", self._span("verifier", self._verifier_node, guard))
        g.add_node("router", self._span("router", self._make_router_node(guard), guard))

        g.set_entry_point("planner")
        g.add_edge("planner", self._roles[0])
        for src, dst in zip(self._roles, self._roles[1:]):
            g.add_edge(src, dst)
        g.add_edge(self._roles[-1], "assembler")
        g.add_edge("assembler", "verifier")
        g.add_edge("verifier", "router")
        path_map: dict[Any, str] = {role: role for role in self._roles}
        path_map[END] = END
        g.add_conditional_edges("router", self._route, path_map)

        # 节点总数上界：首轮 (2 + 角色数) + 每次回灌 (角色数 + 3)；给图自己的 max_steps 留足余量，
        # 真正的兜底是 router 里的 node_visits 上限（不依赖图是否支持 compile(max_steps=...)）。
        needed = (2 + len(self._roles)) + self._max_section_retries * len(self._roles) * (
            len(self._roles) + 3
        )
        if hasattr(g, "set_max_steps"):
            g.set_max_steps(needed + 8)
        return g.compile()

    def _span(
        self,
        node: str,
        fn: Callable[[dict[str, Any]], Any],
        guard: BudgetGuard | None = None,
    ) -> Callable[[dict[str, Any]], Any]:
        """给节点包一层 ``invoke_workflow {node}`` span（§7.10），异常照样抛出。

        顺带把当前降级等级写进 span（§7.11「每次降级写 span」）：
        ``miniagent.degrade_level`` / ``miniagent.degrade_step``。
        """

        async def wrapped(state: dict[str, Any]) -> dict[str, Any]:
            span = self._trace.node_span(node=node, parent_span_id=self._parent_span_id)
            try:
                # 把「当前节点 span」写进 ContextVar：节点内部跑的 AgentLoop 会用它
                # 做 ``invoke_agent {role}`` span 的 parent（LangGraph 的节点签名
                # 固定，没法直接传 span id）。每条 item 在自己的 asyncio task 里跑，
                # 因此并发 item 之间不会串 parent。
                with use_span(getattr(span, "span_id", None)):
                    out = fn(state)
                    if hasattr(out, "__await__"):
                        out = await out
            except Exception as exc:  # noqa: BLE001
                span.set_error(type(exc).__name__, str(exc)[:400])
                self._trace.end_span(span, status="error")
                raise
            if guard is not None:
                span.set_attributes(
                    **{
                        "miniagent.degrade_level": guard.level(),
                        "miniagent.degrade_step": guard.step() or "",
                    }
                )
            self._trace.end_span(span, status="ok")
            return out

        return wrapped

    # ------------------------------------------------------------------ 节点
    async def _planner_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """规划：默认**确定性**（不调 LLM），只把首轮要跑的角色写进 state。

        消融 ``ABL_LLM_ROUTER``：规划/路由角色改用 LLM（小模型 ``deepseek-flash``），
        由它决定本轮先跑哪些角色；解析失败 / 结果非法时**回落到确定性行为**
        （跑全部角色），保证该臂不会退化成空操作。
        """
        roles = list(self._roles)
        if self._use_llm_router and self._router_llm is not None:
            selected = await self._llm_router_roles(state)
            if selected:
                roles = selected
        return {
            "pending_roles": roles,
            "node_visits": int(state.get("node_visits", 0)) + 1,
        }

    async def _llm_router_roles(self, state: dict[str, Any]) -> list[str]:
        """问 LLM「先跑哪些角色」；返回合法角色子集（失败则空列表 = 回落）。"""
        item = state.get("item") or {}
        visible = {
            key: item.get(key)
            for key in ("idx", "title", "author", "content", "qa_words", "qa_sents", "choose")
        }
        payload = {
            "task": state.get("task_kind"),
            "item": visible,
            "candidate_roles": list(self._roles),
        }
        messages = [
            {"role": "system", "content": load_role_prompt("planner")},
            {
                "role": "user",
                "content": (
                    json.dumps(payload, ensure_ascii=False, sort_keys=True)
                    + "\n\n请只输出一个 JSON 对象：{\"roles\": [\"<角色名>\", ...]}，"
                    "表示本轮先跑哪些角色。"
                ),
            },
        ]
        try:
            response = await self._router_llm.complete(
                messages, max_tokens=256, temperature=0.0
            )
        except Exception:  # noqa: BLE001 - LLM 失败即回落到确定性路由
            return []
        parsed = _extract_json_object(str(getattr(response, "content", "") or ""))
        raw = parsed.get("roles") if isinstance(parsed, dict) else None
        if not isinstance(raw, list):
            return []
        wanted = {str(x) for x in raw}
        selected = [role for role in self._roles if role in wanted]
        return selected

    def _make_solver_node(
        self,
        role: str,
        loop: AgentLoop,
        memory: Memory,
        guard: BudgetGuard,
        budget: Budget,
    ) -> Callable[[dict[str, Any]], Any]:
        section = ROLE_SECTIONS[role]
        #: 本段的**原始** max_tokens（降级时每次都从这个基数折算，避免累乘）。
        base_max_tokens = int(getattr(loop, "max_tokens", 512) or 512)

        async def node(state: dict[str, Any]) -> dict[str, Any]:
            visits = int(state.get("node_visits", 0)) + 1
            pending = list(state.get("pending_roles") or [])
            if role not in pending:
                # 回灌只跑出错那一段；本段本轮不需要跑（§7.8「避免整条 item 重跑」）。
                return {"node_visits": visits}

            exceeded = guard.check()
            if exceeded is not None:
                return {
                    "node_visits": visits,
                    "degraded": True,
                    "termination": exceeded,
                    "pending_roles": [],
                }

            attempt = int(state.get("attempts", {}).get(role, 0)) + 1
            feedback = str((state.get("feedback") or {}).get(role, ""))
            item = state["item"]
            task = TaskSpec(
                task_id=f"{state['task_id']}:{role}:{attempt}",
                task_kind=state["task_kind"],
                item=section_item(item, section),
                instruction=_instruction(section, feedback),
                extra={"role": role, "section": section, "attempt": attempt},
            )

            # 降级阶梯「收紧 max_tokens」：始终以**原始上限**为基数（见 effective_max_tokens）。
            if hasattr(loop, "max_tokens"):
                loop.max_tokens = effective_max_tokens(guard=guard, base=base_max_tokens)

            result = await loop.run(
                task,
                max_llm_calls=effective_run_limit(
                    guard=guard,
                    budget=budget,
                    role_cap=self._per_role_max_llm_calls
                    or self._role_specs[role].max_llm_calls,
                ),
            )
            # 只回写**本轮新增**的消息（``last_new_messages``）：
            # ``loop.last_messages`` 含 memory 注入的历史，直接回写会让角色桶
            # 在回灌重试时重复膨胀（每重试一次翻一倍）。
            new_messages = getattr(loop, "last_new_messages", None)
            if new_messages is None:  # 兼容未暴露该属性的旧 loop 实现
                new_messages = getattr(loop, "last_messages", []) or []
            if self._enable_notes:
                memory.record(role, new_messages or [])

            sections = dict(state.get("sections") or {})
            sections[role] = {
                "role": role,
                "section": section,
                "record": result.record,
                "termination": result.termination,
                "degraded": bool(result.degraded),
                "steps": int(result.steps),
                "tool_calls": int(result.tool_calls),
                "notes": list(result.notes or []),
            }
            attempts = dict(state.get("attempts") or {})
            attempts[role] = attempt
            return {
                "node_visits": visits,
                "sections": sections,
                "attempts": attempts,
                "pending_roles": [r for r in pending if r != role],
            }

        return node

    def _assembler_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """纯代码合并：**只取每个角色拥有的那一段**；缺段用空值占位并标记 ``missing_parts``。"""
        item = state["item"]
        sections = state.get("sections") or {}
        if state["task_kind"] == "task2":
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
        for role in self._roles:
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

    async def _verifier_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """整体校验 + 跨段一致性；把 violations 精确路由到段。

        ``enable_verifier=False``（消融 ``ABL_NO_VERIFIER``）时**直接短路**：不调用整体校验、
        不产生 violations，因此 router 不会回灌。段内校验仍由 ``submit_answer`` 负责——
        这正是该消融要隔离的东西（§7.8：「关 Verifier」消融不得退化成空操作，
        也不得把两层校验的职责混在一起）。

        消融 ``ABL_LLM_VERIFIER``：在确定性校验之后**追加**一次 LLM 自检
        （小模型 ``deepseek-flash``），它只看到「合并后的记录 + 题面可见字段」，
        **看不到金标**；它报出的问题按字段前缀路由到段。
        """
        if not self._enable_verifier:
            return {
                "violations": [],
                "routed_violations": {},
                "unmapped_violations": [],
                "coverage": {},
                "verified_ok": True,
                "node_visits": int(state.get("node_visits", 0)) + 1,
            }
        item_json = json.dumps(state["item"], ensure_ascii=False, sort_keys=True)
        record_json = json.dumps(state.get("record") or {}, ensure_ascii=False, sort_keys=True)
        fn = validate_task2_output if state["task_kind"] == "task2" else validate_task1_output
        out = fn(item_json, record_json)

        violations = [str(v) for v in (out.get("violations") or [])]
        verified_ok = bool(out.get("ok"))
        if self._use_llm_verifier and self._verifier_llm is not None:
            llm_violations, llm_ok = await self._llm_verifier_violations(state)
            violations.extend(llm_violations)
            verified_ok = verified_ok and llm_ok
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
            "verified_ok": verified_ok,
            "node_visits": int(state.get("node_visits", 0)) + 1,
        }

    async def _llm_verifier_violations(self, state: dict[str, Any]) -> tuple[list[str], bool]:
        """LLM 自检：返回 ``(violations, ok)``（失败即视为「无额外问题」）。"""
        item = state.get("item") or {}
        visible = {
            key: item.get(key)
            for key in ("idx", "title", "author", "content", "qa_words", "qa_sents", "choose", "que")
        }
        payload = {
            "task": state.get("task_kind"),
            "item": visible,
            "record": state.get("record") or {},
        }
        messages = [
            {"role": "system", "content": load_role_prompt("verifier")},
            {
                "role": "user",
                "content": (
                    json.dumps(payload, ensure_ascii=False, sort_keys=True)
                    + "\n\n请只输出一个 JSON 对象："
                    '{"ok": true/false, "violations": [{"field": "ans_qa_words|ans_qa_sents|choose_id|flag|answer",'
                    ' "issue": "问题描述"}]}。只报**能被上面记录本身看出来**的问题。'
                ),
            },
        ]
        try:
            response = await self._verifier_llm.complete(
                messages, max_tokens=512, temperature=0.0
            )
        except Exception:  # noqa: BLE001 - LLM 失败即视为「无额外问题」
            return [], True
        parsed = _extract_json_object(str(getattr(response, "content", "") or ""))
        if not isinstance(parsed, dict):
            return [], True
        ok = bool(parsed.get("ok", True))
        raw = parsed.get("violations")
        out: list[str] = []
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, dict):
                    field_name = str(entry.get("field") or "").strip()
                    issue = str(entry.get("issue") or "").strip()
                    if not field_name and not issue:
                        continue
                    out.append(f"[LLM_VERIFIER] {field_name}: {issue}".strip())
                elif isinstance(entry, str) and entry.strip():
                    out.append(f"[LLM_VERIFIER] {entry.strip()}")
        return out, ok

    def _make_router_node(self, guard: BudgetGuard) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """把 BudgetGuard 关进闭包——**不要**把 Budget 对象放进 graph state（快照要能序列化）。"""

        def node(state: dict[str, Any]) -> dict[str, Any]:
            return self._router_node(state, guard)

        return node

    def _router_node(self, state: dict[str, Any], guard: BudgetGuard) -> dict[str, Any]:
        """确定性规则路由（不调 LLM、无副作用地决定下一步；结果写进 state 供条件边读取）。

        规则（按顺序）：
        1. 整体校验通过 → 结束；
        2. 预算已超限 → 结束并落 ``degraded`` + 对应 ``termination``；
        3. 节点访问数超过兜底上限 → 结束并落 ``degraded``；
        4. 按固定角色顺序找**第一个**「有 routed violations 且仍有修订次数」的角色 → 只回灌它；
        5. 否则结束并落 ``degraded`` + ``validator_exhausted``。
        """
        visits = int(state.get("node_visits", 0)) + 1
        if state.get("verified_ok"):
            return {"pending_roles": [], "node_visits": visits}

        exceeded = guard.check()
        if exceeded is not None:
            return {
                "pending_roles": [],
                "degraded": True,
                "termination": exceeded,
                "node_visits": visits,
            }

        cap = (2 + len(self._roles)) + self._max_section_retries * len(self._roles) * (
            len(self._roles) + 3
        )
        if visits > cap:
            return {
                "pending_roles": [],
                "degraded": True,
                "termination": "validator_exhausted",
                "node_visits": visits,
            }

        routed = state.get("routed_violations") or {}
        attempts = state.get("attempts") or {}
        for role in self._roles:
            section = ROLE_SECTIONS[role]
            if not routed.get(section):
                continue
            if int(attempts.get(role, 0)) >= 1 + self._max_section_retries:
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

    @staticmethod
    def _route(state: dict[str, Any]) -> str:
        """条件边：读 router 写下的 ``pending_roles``，空则 ``END``。"""
        pending = state.get("pending_roles") or []
        return str(pending[0]) if pending else END
