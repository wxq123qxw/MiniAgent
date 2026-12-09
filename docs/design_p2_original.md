# 项目2:MiniAgent —— 自研 Agent 运行时 + 多智能体编排 + 全链路可观测

> 定位:**项目主线的第 2 层,解决「Agent 怎么跑起来、怎么编排、怎么被观测」**
> 核心关键词:Agent 框架研发 / ReAct / Tool Calling / 状态机 / Memory / Multi-Agent / LangGraph 对照
---

## 一、项目一句话

**不依赖现成框架,从零实现一个可观测、可控成本、支持多智能体编排的轻量 Agent 运行时(MiniAgent),并用 LangGraph 做同任务对照实验,量化自研框架与主流框架的差距。**

## 二、这个项目的立意(必须想明白,否则会做成"框架教程")

本项目的核心策略是:

```
   自己实现核心机制  ──►  用 LangGraph 实现同一任务的 baseline  ──►  对照实验
   (证明你懂原理)        (证明你也会主流工具)                        (证明你会做工程选型)
```

**三件事同时成立**,这就是这个项目的价值。

**额外价值**:自研框架的过程中,你会被迫面对所有"教程里不会讲"的问题——工具幻觉怎么办?参数校验失败怎么回灌?上下文爆了怎么压缩?多步任务卡死了怎么终止?成本怎么控制?

## 三、载体任务:把「古诗词理解与评测」做成 Agent

延续 P1(即，古诗词问答系统) 的数据,任务定义为:

> 输入:一个 task JSON(如 `task1.json`,含若干待处理的诗词条目)
> 输出:一个符合提交格式的 JSON 文件(所有条目都处理完、格式校验通过)

**为什么选这个任务:**

| 维度 | 评估 |
|---|---|
| 是否多步 | ✅ 需要:读任务 → 判断类型 → 查知识库 → 生成 → 校验格式 → 不合格重试 |
| 是否需要工具 | ✅ 需要:知识库检索、格式校验、文件读写 |
| 是否可验证 | ✅ **关键优势**——提交格式可程序化校验,成功/失败二值明确,能自动判分 |
| 是否需要多智能体 | ✅ 规划/执行/审核三类角色天然分离 |
| 是否可复现 | ✅ 同一份 task,多次运行指标可对比 |
| 是否有业务价值 | ✅ 能直接产出竞赛提交文件,不是玩具 |

**多智能体划分(Supervisor 模式):**

```
                        ┌──────────────┐
                        │  Supervisor  │  任务拆解 → 分派 → 汇总 → 判断是否完成
                        └──────┬───────┘
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                  ▼
      ┌──────────┐      ┌──────────┐      ┌────────────┐
      │ Retriever│      │  Solver  │      │  Verifier  │
      │ 检索知识库 │      │ 生成答案  │      │ 格式/内容校验│
      └──────────┘      └──────────┘      └────────────┘
            │                  │                  │
            └──────────────────┴──────────────────┘
                               │
                        失败 → 回灌 Solver 修正
                        (最多 N 轮,超限上报)
```

## 四、MiniAgent 架构

```
┌──────────────────────────────────────────────────────────────────────┐
│                        MiniAgent Runtime                            │
│                                                                      │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌──────────────┐  │
│  │  LLMClient │  │ ToolRegistry│ │   Memory   │  │  TraceLog    │  │
│  │  ·路由      │  │  ·@tool    │ │  ·短期     │  │  ·JSONL      │  │
│  │  ·重试     │  │  ·schema   │ │  ·长期     │  │  ·span 树    │  │
│  │  ·成本记账 │  │  ·校验     │ │  ·摘要压缩 │  │  ·可回放     │  │
│  │  ·熔断     │  │  ·权限     │ │            │  │              │  │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └──────┬───────┘  │
│        │               │               │                │          │
│  ┌─────▼───────────────▼───────────────▼────────────────▼───────┐   │
│  │                    StateGraph (状态机)                        │   │
│  │  Node / Edge / ConditionalEdge / State(可合并的 schema)      │   │
│  │  支持: 线性、条件路由、循环(带上限)、并行分支                  │   │
│  └─────┬───────────────────────────────────────────────────────┘   │
│        │                                                            │
│  ┌─────▼─────────┐  ┌──────────────┐  ┌──────────────────────┐    │
│  │  AgentLoop    │  │ StructuredOut│  │  BudgetGuard        │    │
│  │  ReAct 循环   │  │ Schema约束   │  │ 步数/时间/token 上限 │    │
│  │  观察-思考-行动│  │ 失败重试     │  │ 成本预估与降级      │    │
│  └───────────────┘  └──────────────┘  └──────────────────────┘    │
└──────────────────────────────────────────────────────────────────────┘
```

## 五、核心模块设计(带接口签名)

### 5.1 ToolRegistry —— 工具注册与 schema 自动生成

**设计要点:**
- `@tool` 装饰器 + 类型注解 → 自动生成 JSON Schema(给 LLM 看)和 Python 校验(给自己用)
- **两套 schema 分离**:给模型的 schema 要简洁(减少 token),用于校验的 schema 要严格
- 工具执行异常**必须捕获并转成 observation 文本回灌**,而不是直接抛出中断 Agent——这是 Agent 能自我纠错的前提
- 工具调用有**超时**和**幂等保护**

```python
from typing import Callable, Any
from pydantic import BaseModel, create_model, ValidationError
import inspect, json

class ToolError(Exception):
    pass

class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, "RegisteredTool"] = {}

    def tool(self, name: str | None = None, desc: str = ""):
        """装饰器:注册一个工具,自动推导 schema"""
        def deco(fn: Callable):
            sig = inspect.signature(fn)
            hints = {p: create_model("X", **{p: (t, ...) for p, t in sig.parameters.items()}) for p in sig.parameters}
            fields = {p: (sig.parameters[p].annotation, ... if sig.parameters[p].default is inspect.Parameter.empty else sig.parameters[p].default)
                      for p in sig.parameters}
            model = create_model(f"{fn.__name__}_Args", **fields)
            schema = {
                "name": name or fn.__name__,
                "description": desc or (fn.__doc__ or "").strip(),
                "parameters": model.model_json_schema(),
            }
            self._tools[schema["name"]] = RegisteredTool(fn=fn, schema=schema, model=model)
            return fn
        return deco

    def openai_specs(self) -> list[dict]:
        return [{"type": "function", "function": t.schema} for t in self._tools.values()]

    def run(self, name: str, raw_args: dict) -> str:
        """执行工具。异常统一转成可回灌的 observation 文本,绝不向上抛。"""
        t = self._tools.get(name)
        if t is None:
            return f"[TOOL_ERROR] 工具 {name} 不存在。可用工具: {list(self._tools)}"
        try:
            args = t.model(**raw_args).model_dump()
        except ValidationError as e:
            return f"[ARG_ERROR] 参数不合法: {e.errors()}。请按 schema 重新给出参数。"
        try:
            return str(t.fn(**args))
        except Exception as e:
            return f"[RUNTIME_ERROR] {type(e).__name__}: {e}"
```

> **这个 `[ARG_ERROR]` 文本回灌就是 P3 反思机制的原材料**。设计时就要预留"给模型看的错误反馈"这一通道,别等 P3 再返工。

### 5.2 AgentLoop —— ReAct 执行循环

```python
class AgentLoop:
    def __init__(self, llm, tools: ToolRegistry, state_graph, budget: "Budget"):
        ...
    def run(self, task: str, max_steps: int = 12) -> "AgentResult":
        state = AgentState(task=task, messages=[], scratch={})
        for step in range(max_steps):
            # 1) 决策:LLM 输出 tool_calls 或 final answer
            resp = self.llm.complete(messages=state.messages, tools=tools.openai_specs())
            state.messages.append(resp)
            # 2) 执行:并发执行所有 tool_calls,收集 observation
            obs = self._exec_tools(resp.tool_calls)
            state.messages.append(obs)
            # 3) 终止判定:final answer 且通过校验
            if resp.is_final and self.validator.ok(resp.content, state):
                return AgentResult(state, ok=True)
            # 4) 预算检查
            self.budget.check(state)
        return AgentResult(state, ok=False, reason="max_steps")
```

**必须处理的边界:**

| 边界 | 处理方式 |
|---|---|
| 工具幻觉(调用不存在的工具) | 工具注册表查不到 → 回灌可用工具列表,让它改 |
| 参数幻觉 | schema 校验失败 → 回灌校验错误信息 |
| 重复调用同一工具同一参数 | 记录指纹,连续 N 次相同则中断并上报 |
| 思考-行动死循环 | `max_steps` 硬上限 + 检测连续相同动作 |
| 上下文爆炸 | 工具 observation 超长 → 截断 + 摘要;见 5.4 |
| 成本失控 | BudgetGuard 实时估算 token,超阈值降级(切小模型/强制收敛) |
| 并发工具调用乱序 | 按 tool_call_id 对齐 observation |
| 工具超时 | 单工具超时不影响整体,超时 observation 回灌 |

### 5.3 StateGraph —— 状态机与条件路由

自己实现最小 LangGraph:

```python
class StateGraph:
    def __init__(self, state_schema, entry: str):
        self.nodes: dict[str, Callable] = {}
        self.edges: dict[str, list] = {}
        self.conditional: dict[str, list[tuple[Callable, str]]] = {}
    def add_node(self, name, fn): ...
    def add_edge(self, a, b): ...
    def add_conditional_edges(self, a, router: Callable[[State], str]): ...
    def compile(self) -> "CompiledGraph": ...
```

**设计要点:**
- State 用 Pydantic 定义,**节点返回 dict 合并进 State**(类似 LangGraph 的 reducer,但你只实现覆盖语义,更简单)
- 条件路由函数返回**下一个节点名**,实现 Supervisor 的动态分派
- 循环必须有**全局步数上限**和**单节点最大重试次数**
- 提供 `interrupt()` 能力(为 P3 的人工介入留口)

**Supervisor 路由示例:**

```python
def supervisor_router(state: AgentState) -> str:
    if state.step >= state.max_steps: return "END"
    last = state.messages[-1]
    if last.tool_calls: return "executor"      # 有工具要执行 → 执行器
    if verifier.check(state): return "END"      # 校验通过 → 结束
    if state.retry_count > 3: return "END"      # 重试超限 → 结束(上报)
    return "executor"
```

### 5.4 Memory —— 短期 / 长期 / 经验三层

| 层 | 存储 | 用途 | 实现 |
|---|---|---|---|
| 短期 | 内存,滑动窗口 | 当前任务上下文 | 超出 N 轮 → 摘要压缩 |
| 长期 | 向量库 | 跨任务知识/经验检索 | 复用 P1 的 Chroma + Embedding |
| 经验(Episodic) | JSONL / 长期记忆 | 任务成败记录,供 P3 反思使用 | 写 Trace 时同步落 |

**上下文预算控制(JD 明写「上下文窗口控制」,这里要出彩):**

```python
class ContextManager:
    def __init__(self, max_tokens: int, reserve_for_output: int = 1024):
        self.max_tokens = max_tokens
        self.reserve = reserve_for_output

    def build(self, messages, tool_results) -> list[dict]:
        """优先级裁剪:系统提示 > 最近 N 轮 > 当前工具结果 > 历史(摘要替代)"""
```

裁剪优先级(要在文档里写明):

1. 系统提示(不可裁)
2. 当前轮工具结果(不可裁,超长则截断+标注"[已截断]")
3. 最近 K 轮对话(保底保留)
4. 更早的对话 → **摘要成一条**(`summary_note`)
5. 长期记忆检索结果 → 按相关度截断到 top-N

**这个"分层预算 + 分级降级"的设计,建议在 README 里单独一节讲**,它是 Harness/上下文工程方向的直接对应物。

### 5.5 TraceLog —— 全链路可观测(自研 LangSmith 平替)

**每次运行落一个 JSONL**,每条 span 记录:

```json
{"run_id":"...","span_id":"...","parent_span_id":"...","type":"llm_call|tool_call|node",
 "name":"...","input":{...},"output_preview":"...","output_full_ref":"...",
 "tokens":{"prompt":1234,"completion":567},"latency_ms":1820,
 "ts_start":...,"ts_end":...,"error":null,"tags":["project2","solver"]}
```

**关键设计:输入输出全文另存文件,Trace 只存引用。** 否则 JSONL 会爆炸,而且全文里有敏感内容。

**Trace 要能回放**:给定 run_id,能重建完整的执行树。这让 P3 的 Bad Case 分析有了数据源。

**成本账本**:run 级汇总 `total_tokens / total_cost / steps / tool_calls / success`。

## 六、LangGraph 对照实验

同一任务、同一模型、同一评测集,跑两套实现:

| 维度 | MiniAgent(自研) | LangGraph baseline |
|---|---|---|
| 任务成功率 | ? | ? |
| 平均步数 | ? | ? |
| 平均 token/次 | ? | ? |
| P50/P95 延迟 | ? | ? |
| 工具调用准确率 | ? | ? |
| 失败模式分布 | ? | ? |
| 代码量(核心引擎) | ? | ? |
| 可观测性 | 自研 Trace,全字段可控 | 依赖框架内部,定制成本高 |

**结论要诚实。** 很可能你会得到这样的结果:

> 自研框架在成功率上与 LangGraph 持平或略低(因为框架做了大量工程优化),但在**可观测性、token 可控性、定制成本**上占优,且核心代码量只有 LangGraph 的 X%。因此生产选 LangGraph,但在需要深度定制的场景用自研。

**这个结论本身非常有说服力**——它证明你懂"工程选型"而不是"框架崇拜"。**面试时这段话的分量比"我自研了框架"本身还大。**

## 七、Trace 可视化面板

你已有 React 18 + TS + Vite + Tailwind + framer-motion + lucide-react 技能,**做一个 Agent Trace 时间线面板**是性价比最高的差异化:

**功能:**
- **执行树视图**:节点嵌套,展开看每个 span 的输入/输出/token/延迟
- **时间线甘特**:LLM 调用和工具调用的时间轴,一眼看出时间花在哪
- **成本视图**:token 消耗瀑布图,按节点/按轮次
- **失败高亮**:出错 span 红色标出,一键看错误上下文
- **多 run 对比**:同一任务不同配置的 overlay(比如"无记忆 vs 有记忆")

**技术栈:** React + Vite + Tailwind + framer-motion;数据从 FastAPI 拉。

**注意你的踩坑记录**(直接复用):
- `useSyncExternalStore` 的 getSnapshot 必须返回稳定引用(`Object.freeze` + 新数组)
- StrictMode 下 `useRef` 会被清掉 → 需要跨轮次保留的状态用 module-level 变量
- `queueMicrotask` 推迟 listener 通知,避免 setState-during-render
- 调试 bug 必须给 console 输出 + 复现步骤 + 实际 vs 期望

> 这个面板是"**我理解 Agent 运行时内部**"的最直观证据。面试时能现场打开给面试官看,杀伤力很大。

## 八、里程碑

### M0:环境 + 任务定义 + 评测器
- [ ] 定义 `task1.json` 驱动的 Agent 任务接口
- [ ] 写**程序化评测器**:校验输出 JSON 的结构、条数、字段完整性 → 产出 0/1 成功率
- [ ] 记录基线:直接用一次 LLM 调用(无 agent)能拿多少分
- **验收**:能跑出"单次 LLM 直答"的成功率基线。**这个基线很重要**,它定义了 agent 到底带来了多少提升。

### M1:LLMClient + ToolRegistry + AgentLoop
- [ ] LLMClient:路由(按任务类型选模型/温度)、重试、超时、成本记账
- [ ] ToolRegistry:schema 自动生成、校验、错误回灌
- [ ] 3-4 个工具:知识库检索、词条查询、格式校验、文件写入
- [ ] AgentLoop:ReAct 循环 + max_steps + 边界处理
- **验收**:单 Agent 成功率 > 单次 LLM 直答基线。**如果没超过,说明工具没起作用,回去查。**

### M2:StateGraph + Memory
- [ ] StateGraph:节点/条件边/循环上限
- [ ] Supervisor 多智能体:规划 → 执行 → 审核
- [ ] Memory 三层 + ContextManager 预算控制
- **验收**:多智能体跑通,成功率有提升,Trace 完整

### M3:Trace + 前端面板
- [ ] TraceLog 落盘 + run 汇总
- [ ] FastAPI `/trace` 接口
- [ ] React 面板:执行树 + 甘特 + 成本瀑布 + 失败高亮
- **验收**:能打开面板看到完整一次 run

### M4:LangGraph 对照实验 + 报告
- [ ] 用 LangGraph 实现同一任务 baseline
- [ ] 跑对照实验,出 6 维对比表
- [ ] 出 `docs/对照实验报告.md`
- [ ] 写 README
- **验收**:**P2 完结**——自研框架 + 对照数据 + 可视化面板 + README

## 九、单行命令

```bash
pip install langgraph langchain-openai pydantic chromadb
```

```bash
# 跑单 agent
python -m src.agent.run --task data/task1.json --framework mini --out results/run_mini.json
# 跑 langgraph baseline
python -m src.agent.run --task data/task1.json --framework langgraph --out results/run_lg.json
# 评测
python -m src.eval.agent_eval --runs results/run_mini.json results/run_lg.json --out results/framework_compare.csv
# 起 trace 服务
uvicorn src.api.trace_app:app --port 8001
```

## 十、踩坑预判

1. **工具描述写太长会吃掉上下文还降低准确率**。给 LLM 的 tool description 要简洁 + 一个好例子。这是真实踩过的坑,记进复盘。
2. **`tool_calls` 不一定每次都有**。模型可能直接返回内容(纯文本),这时要判断它是"最终答案"还是"没调工具就想答"。判据:内容里有没有可解析的答案格式。
3. **observation 里的 JSON 字符串化会消耗大量 token**。工具返回大对象时要裁剪。
4. **并发工具调用时 observation 顺序**必须按 tool_call_id 对齐,否则模型会困惑。
5. **LangGraph 的 `add_conditional_edges` 容易写错返回节点名**,写错不报错,静默走错分支。用 `CompiledGraph` 时先打印节点列表。
6. **自研框架别忘了 prompt 里的工具调用格式**。用 OpenAI 兼容格式(`tools` 参数)比让模型输出 JSON 自己解析更稳。vLLM 支持 `tools` 传参。
7. **别在 P2 阶段就想着做 P3**。P2 只管把 trace 记全、错误信息格式良好,反思在 P3 加。

## 十一、报告产出(完成后填真实数字)

```
MiniAgent —— 轻量级 Agent 运行时与多智能体编排框架 | 自研 Python · LangGraph 对照 · FastAPI · React
· 从零实现 ReAct 执行循环、工具注册与 schema 自动生成、状态机编排、三层记忆与上下文预算控制,
  核心引擎约 X 行代码
· 设计 Supervisor 模式多智能体(检索/生成/审核),在古诗词评测任务上任务成功率由 X% → Y%(单次 LLM 直答基线 Z%)
· 自建 Trace 可观测体系(JSONL span 树,覆盖 LLM/工具/节点级 token 与延迟),
  配套 React 可视化面板(执行树/甘特/成本瀑布),支持执行回放
· 与 LangGraph 做 6 维对照实验(成功率/步数/token/延迟/可观测性/代码量),给出生产选型结论
```

## 十二、Definition of Done

- [ ] 自研框架核心模块全部实现且有单测(尤其 ToolRegistry 校验、ContextManager 裁剪)
- [ ] 多智能体跑通,成功率显著高于基线
- [ ] Trace 完整,面板能打开、能回放
- [ ] LangGraph 对照表数据齐全,结论诚实
- [ ] README 含 Bad Case 分析 ≥5 例
- [ ] `scripts/reproduce.sh` 一键复现
- [ ] 能讲清楚"自研 vs LangGraph"的选型理由

---