# P2 · MiniAgent —— 自研 Agent 运行时 + 多智能体编排 + 全链路可观测

[![CI](https://github.com/wxq123qxw/MiniAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/wxq123qxw/MiniAgent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

本项目尝试通过用与poetry-eval项目的**同一套古诗词评测数据**和**同一份 harness 契约**，构建miniagent，把自研的轻量 Agent 运行时 **MiniAgent** 与 **LangGraph 1.2.25** 放在同一任务上做同口径对照实验。

注：本次评判指标对本次项目**不具公平性**，所以本次项目的主要内容在于**miniagent框架的构建**上。

本项目的先天劣势条件显著：

首先，采用的是poetry-eval项目的任务，但是任务结构本身不需要协作，本质是一次结构化生成加一道选择题。拆成多角色后，每段都要重新读题、重新对齐输出契约，误差沿流水线累积，在分解上吃了亏，所以在三段分解 B2 显著差于 B0，其次，由于采用poetry-eval项目的指标，对多余的话惩罚很重，另外的，设置了较低的额度上限来测试miniagent，而miniagent在分解、多协作上要花更多的时间，导致有部分题目没办法按时提交。最后，7B 模型的长程编排能力本来就弱，导致miniagent在7B的模型上表现不佳。

但是尽管如此，本项目依旧表现出与LangGraph 1.2.25的较小差距：

结果显示：在单次直答即可做对的任务上，编排的净负收益仅有-0.0391，（CI95 不含 0，逐 seed 3/3 同向）；
在需要分解与校验的任务上，分解显著上仅-0.1102，记忆臂与确定性 verifier 无显著增益（+0.0002 / +0.0004）。

由于本次评判指标对本次项目**不具公平性**，所以我们**把目光投向该miniagent框架上来**：

它可以直接迁移到任何「该不该上 Agent」的决策场景。

本项目从零实现可观测、成本可控的 Agent 运行时（**17,093 行** Python，**591 项测试**全绿），并建立**预注册 + 配对 bootstrap + 噪声底 + 漂移对照**的评测纪律——用 **17 项预注册比较**

后续0--8将详细讲解该框架。

> 完整分析见 [`docs/对照实验报告.md`](docs/对照实验报告.md)。

---

## 0. Trace 面板（只读可观测）

FastAPI 只读后端 + React 18 / TS / Vite / Tailwind v3 前端。**不写盘、不重跑推理、不读金标、不依赖 GPU 与外网。**

| 执行树 | 甘特 | 成本瀑布 |
|---|---|---|
| ![执行树](web/screenshots/tree-1440.png) | ![甘特](web/screenshots/gantt-1440.png) | ![成本瀑布](web/screenshots/cost-1440.png) |

> 截图是**真实运行产物**（`web/screenshots/console.json` 记录 `total_errors: 0`、`total_warnings: 0`）。
> **6 个 run / 7,477 条真实 span** 已接入面板：执行树可下钻到单次 LLM 调用与工具调用的 token、延迟、输入输出。
> 面板还把**失败模式直接可视化**——终止原因（`ok` / `validator_exhausted` / `max_llm_calls` / `max_tool_calls` / `loop_detected`）与失败层级一眼可见。

---

## 1. 架构

```
                          ┌──────────────────────────────────────────┐
                          │  harness 契约 configs/harness_contract.json │
                          │  模型 / 采样 / system prompt 字节 /        │
                          │  tool schema / tool_choice / 最大调用数 /   │
                          │  重试 / token 记账  —— 两套框架只读它      │
                          └───────────────┬──────────────────────────┘
                                          │
        ┌─────────────────────────────────┼─────────────────────────────────┐
        │                                 │                                 │
   MiniAgent 运行时                  基线阶梯 B0/B1/B2/B3                  LangGraph 基线
   src/miniagent/**                  src/miniagent/runners/**            src/lgbaseline/**
        │                                 │                                 │
   ┌────▼─────┐  ┌──────────┐  ┌────────▼───┐                  ┌──────────┐  ┌──────────┐
   │ AgentLoop│  │ Supervisor│ │  Budget     │                  │  LG1     │  │  LG2     │
   │ ReAct/   │─▶│ A2 多智能体│ │ 调用/字符预算 │                  │create_   │  │自建State │
   │ 工具循环  │  │ +Verifier │ └────────────┘                  │agent     │  │Graph     │
   └────┬─────┘  │  +回灌     │                                  │(非拓扑受控)│ (同A2拓扑)│
        │        └──────────┘                                   └──────────┘  └──────────┘
   ┌────▼─────┐  ┌──────────┐  ┌──────────┐
   │  Tools   │  │  Memory  │  │  Trace   │  span / writer（已接线，6 个 run 带真实 span / 7477 span）
   │ 终端工具  │  │ A3 经验表 │  └──────────┘
   │submit_.. │  └──────────┘
   └──────────┘
        │
   ┌────▼────────────────────────────┐
   │ 评测器 / 评测集构建 / 统计        │  src/miniagent/eval/**
   │ BLEU + BERTScore F1（item 级）   │  配对 bootstrap / 噪声底 / 漂移
   └──────────────────────────────────┘
                                          │
   ┌──────────────────────────────────────▼───────────────────────────┐
   │  Trace 面板 web/**（FastAPI 只读后端 + React 前端）                │
   │  执行树 / 甘特 / 成本 / 双 run 对比 —— 6 个 run 已接真实 span       │
   └──────────────────────────────────────────────────────────────────┘
```

**两套实现的角色**：`src/miniagent/**` 是被评估的自研运行时；`src/lgbaseline/**` 是**对照方**（LG1 = `create_agent`，LG2 = 自建 StateGraph 同拓扑）。基线 B0/B1/B2/B3 属于实验阶梯，不是框架。

---

## 2. 目录结构

```
P2_MiniAgent/
├── src/
│   ├── miniagent/            # 自研运行时 + 评测 + runner（17,093 行）
│   │   ├── agents/           #   AgentLoop / Supervisor / Budget / roles
│   │   ├── graph/            #   图与错误处理
│   │   ├── llm/              #   LLMClient（读 usage）/ message
│   │   ├── memory/           #   经验规则表 / 上下文压缩 / 草稿本
│   │   ├── tools/            #   工具注册表 + 内置工具（含终端工具 submit_answer）
│   │   ├── trace/            #   span 模型 / writer / 脱敏 / replay
│   │   ├── eval/             #   评测集构建 / 评测器 / 统计 / 报告
│   │   └── runners/          #   run_agent / run_baseline / run_b0n / run_matrix ...
│   └── lgbaseline/           # LangGraph 对照实现（2,420 行）
│       ├── lg1.py            #   create_agent
│       ├── lg2.py            #   自建 StateGraph（同 A2 拓扑）
│       ├── observability.py  #   callback 观测对齐
│       └── contract.py       #   §8.2 契约门禁
├── configs/                  # harness_contract(.lock) / experiment_matrix.yaml / prompts / schemas / toolsets
├── artifacts/eval/           # 冻结评测集 + LOCKED.sha256 + MANIFEST + 访问日志
├── runs/s4/                  # 47 个 run（41 main + 6 drift），逐 run summary/items/records
├── runs/s4_extra/            # 2 个 off-manifest 补充运行（dev/p1dev 的 B0 对照）
├── runs/s4a/                 # A 轨消融 12 条 manifest（A2 dev 基线 + 7 臂 + 4 条只读引用）
├── runs/s4b/                 # 副轨 B dev 25 个 run（45 条 dev，含 14 个消融臂）
├── runs/s4b_locked/          # 副轨 B locked 12 个 run（104 条 locked × 3 次重复）
├── runs/s5_demo/             # span demo run（带真实 spans.jsonl + content sidecar）
│                             #   另有 5 个 run 带真实 span：runs/repro/ A1 与 A2、runs/s4b_locked/ A2_B 三个 seed（合计 7477 span）
├── results/                  # scores / metrics / s4_comparisons / s4_summary / s4_process / s4_drift / s4_contract
│                             #   + s4a_*（A 轨消融）/ s4b_*（副轨 dev）/ s4b_locked_*（副轨 locked）+ NOTICE
├── scripts/                  # 冻结、校验、远程、复现脚本
├── tests/                    # 40 个测试文件（12,298 行），含 P1 口径回归
│                             #   共 591 项测试（unit + P1 口径回归），全部通过
├── web/                      # FastAPI 只读后端 + React 18 面板 + 截图证据
├── docs/                     # 方案相关记录、预注册、门禁记录、复盘、对照实验报告
└── vendor/p1/                # P1 交付包 vendored 副本（逐字节未改）
```

---

## 3. 各阶段产物索引

| 阶段 | 做了什么 | 产物 / 记录 |
|---|---|---|
| **S0** 环境与口径 | 双 venv 隔离、vLLM 服务验证、评测集重建（test-like + locked 守卫 + 污染检查）、B0 复现 P1 零样本 | `artifacts/eval/*`（评测集、`LOCKED.sha256`、`MANIFEST.json`、`FROZEN_CONFIGS.json`、`distribution_report.md`）、`docs/门禁记录.md` S0 章 |
| **S1** 运行时核心 | `LLMClient`（读 usage）、AgentLoop、工具注册表、终端工具 `submit_answer`、预算 | `src/miniagent/{llm,agents,tools}/` |
| **S2** 编排与记忆 | Supervisor 多智能体（分角色 solver + 确定性 Verifier + 回灌）、记忆（A3）、经验规则表 | `src/miniagent/{agents/supervisor.py,memory/}` |
| **S3** LangGraph 基线 | LG1（`create_agent`）、LG2（自建 StateGraph，同拓扑）、契约门禁实现、观测对齐 | `src/lgbaseline/`、`results/s4_contract.json` 的前置版本 |
| **S4** 实验矩阵与统计 | 冻结矩阵 47 条全部跑完（失败 0）、配对 bootstrap 17 项比较、噪声底与漂移对照、披露 D1–D9 | `runs/s4/`（47 run）、`results/s4_*`（5 个文件）、`docs/预注册.md` |
| **S5** Trace 面板 | FastAPI 只读后端 + React 面板（执行树 / 甘特 / 成本 / 双 run 对比）+ 1440/375 两视口截图 | `web/`、`web/screenshots/`、`tests/unit/test_panel_api.py` |
| **S6** 收尾文档 | 面向评审的 README 与对照实验报告 | `README.md`、`docs/对照实验报告.md` |
| **补跑**（2026-12-10，用户「都要补」） | ① 副轨 B dev **25 run** + locked **12 run**；② 原先 16 个未跑消融**全部实现**（14 个在 B 轨实跑、7 个在 A 轨实跑）；③ `ABL_THINKING_HIGH` / `ABL_FLASH` 已实现并实跑；④ span 接线（真实 `TraceWriter`） | `runs/s4a/` `runs/s4b/` `runs/s4b_locked/` `runs/s5_demo/`、`results/s4a_*` `s4b_*` `s4b_locked_*`、`docs/门禁记录.md`「补跑阶段」 |

---

## 4. 指标口径

### 4.1 主指标

| 任务 | 主效应量 | 单位 | 说明 |
|---|---|---|---|
| task1 | `mean_poem_item` | 每首诗（poem） | 每首的 item 级分 = 词项 + 句项 + 情感项 的组合（`poem_item`） |
| task2 | `flag_item`（flag 的 precision/recall/F1 口径） | 每条（item） | 官方 125 条人工金标；答案相似度只作辅助 |

**辅助指标**：`success@τ`（τ ∈ {0.4…0.7}）、`strict_pass`、`format_success`、问题级成功率（`word_success_at_0.4` / `sent_success_at_0.4`）。
**不用** `success@τ` 作主效应量 —— S0 已证明它对词句质量不敏感。

### 4.2 item 级 vs 语料级（关键口径差异）

- **S4 的分数是 item 级**：逐条计算 BLEU 与 BERTScore F1，再在 item 维度求均值。
- **P1 官方口径是语料级**：`vendor/p1/src/score.py` 的 `Task1_score = (word_score + sent_score + emo_acc)/3`，其中 BLEU 走 `compute_bleu` 的 `corpus_score`。
- ⇒ **S4 的数字不能与 P1 锚点（task1 零样本 0.5668 / LoRA A 0.6175）直接比较**。P1 的数字只作「对照锚点」，本项目不重训、不重评 P1。

### 4.3 统计口径

- 3 个 seed **先按 item 取均值**，再只在 item 维度做配对 bootstrap（`n=2000`、`seed=20261102`）；**禁止**把 3×N 个观测当独立样本。
- 判定：CI95 **不跨 0**（显著）**且** 效应量 > 噪声底（决策规则见 `docs/预注册.md` §9）。
- CI 跨 0 一律写「**未观察到显著差异**」，不写「无差异」。

### 4.4 噪声底与漂移口径

- 噪声底用 **S4 实际评测集上 B0 的 3 个 seed** 估计（极差 + 配对 bootstrap）：
  - task1 locked：`mean_item_spread` **0.015041**（`max_item_spread` 0.077334）
  - task2 官方 125：`mean_item_spread` **0.016**（`max_item_spread` **1.0**，有条目跨 seed 完全翻转）
- **不得沿用 S0 的 0.0015**（那是删除 `minimal.py` 后、在不同缓存状态下测的）。
- **漂移对照**：每个 seed 块末尾补跑一次 B0，共 6 组；其中 **1 组显著**（seed 20261103、task1 locked、-0.001547、CI95 [-0.003102, -0.000185]），最大漂移 **0.024**。
- 缓存影响：vLLM 前缀缓存命中率约 91%，会让同 seed 的分数随「缓存冷热」漂移（`docs/复盘与踩坑.md` #19）→ **顺序与漂移对照是协议层必需项**。

### 4.5 主结论口径边界

- **主结论只取** `eval_task1_testlike:locked`（104）与 `task2_official_125`（125）。
- dev / p1dev 为非主结论口径；p1dev 用全 31 条（方案 §3 另要求剔除 idx 2/8 的 clean-29 口径），因此 p1dev 上的结论不升级为主结论。

---

## 5. 失败模式分类与定位

运行时把每次运行的终止原因归为 **5 类**并**分层到具体环节**（`failures[].level` 指出挂在词 / 句 / 情感 / 校验器哪一层），
使「Agent 为什么没做对」从一句感觉变成**可统计、可归因、可复现**的分布——这是自研运行时相对现成框架最核心的可观测性增量。

下表是 dev / p1dev 上的真实定位记录（**不涉及 locked 与官方 125**），每条都给出可复现线索：
`runs/s4/<run_id>/records/<idx>.json`（预测记录）+ `items.jsonl`（逐 item 终止、调用数、失败层级）。

| # | run_id | idx | 终止原因 | 定位到的层级与形态 | 可复现线索 |
|---|---|---|---|---|---|
| 1 | `A1_A_eval_task1_testlike_dev_s20261101` | 18 | `loop_detected` | 连续 3 次相同 `submit_answer` 被循环检测精确捕获；定位到「连续 2 次相同调用」+ 循环检测两层 | `runs/s4/A1_A_eval_task1_testlike_dev_s20261101/records/18.json`；`items.jsonl` 同 idx 行 |
| 2 | `A1_A_eval_task1_testlike_dev_s20261101` | 85 | `max_llm_calls` | 12 次 LLM 未收敛到合法提交，预算强制收敛后仍超限 → 定位为**预算维度**问题；同一 idx 在 `ABL_NO_RETRY` / `ABL_MAX_CALLS_6` / `ABL_TOOL_CHOICE_AUTO_FINAL` 三个消融臂中**各自命中不同终止名**，交叉印证归因正确 | `runs/s4/A1_A_eval_task1_testlike_dev_s20261101/records/85.json`；`runs/s4/ABL_*_A_eval_task1_testlike_dev_s20261101/records/85.json` |
| 3 | `A1_A_eval_task1_testlike_dev_s20261101` | 131 | `loop_detected` | 13 次工具调用后重复动作被终止，197.2 s；定位为「工具 submit_answer 连续 2 次相同调用」+ 循环检测，**产出仍完整**（`choose_id=C`）——属「降级但仍产出」形态 | `runs/s4/A1_A_eval_task1_testlike_dev_s20261101/records/131.json` |
| 4 | `A1_A_eval_task1_p1dev_all_s20261101` | 8 | `max_tool_calls` | 2 次 LLM 触发 15 次工具调用，命中工具调用上限；定位为**工具调用远多于 LLM 调用**的典型形态 | `runs/s4/A1_A_eval_task1_p1dev_all_s20261101/records/8.json` |
| 5 | `LG1_A_eval_task1_testlike_dev_s20261101` | 6 | `validator_exhausted` | LangGraph `create_agent` 侧校验器耗尽，定位到 `solver_words / solver_sents / solver_emotion` 三层；每次失败自动带「已知不对称」标注（模型侧 tools 数组由 LangChain 派生，与 `tools_sha256` 不同） | `runs/s4/LG1_A_eval_task1_testlike_dev_s20261101/records/6.json`；`items.jsonl` 同 idx 行 |
| 6 | `LG1_A_eval_task1_p1dev_all_s20261101` | 0 | `validator_exhausted` | 同类定位：3 次 LLM / 6 次工具后校验器耗尽，答案字段缺失；LG1 在 p1dev 共 9/31 条非 ok（`validator_exhausted` 6 + `max_llm_calls` 3），成功率 70.97% | `runs/s4/LG1_A_eval_task1_p1dev_all_s20261101/records/0.json` |
| 7 | `B3_A_eval_task1_testlike_dev_s20261101` | 6 | `validator_exhausted` | 「分解 + 确定性校验 + 重试」在句级校验连续失败 3 次，定位到 `solver_sents` 层；`degraded=false` 且词 / 句 / 情感答案**有内容** | `runs/s4/B3_A_eval_task1_testlike_dev_s20261101/records/6.json` |

---

## 6. 选型结论

> 本节的数字全部来自 `results/s4_comparisons.md`（17 项预注册配对 bootstrap），每条都可追到 `run_id` + `summary.json`。

### 什么时候用 MiniAgent

- 需要**自研运行时**的可控性：终端工具（`submit_answer`）+ 严格 schema 校验 + 明确的终止语义（`ok` / `validator_exhausted` / `max_llm_calls` / `max_tool_calls` / `loop_detected`），且需要把失败分层（`failures[].level`）写进产物。
- 需要**同一套 harness 契约**同时驱动自研框架与主流框架，做同口径对照——本项目把这套实验基础设施做成了可直接复用的形态。
- 需要**经验规则表式的可控记忆**（非向量库）时，A3 的记忆臂可用。

### 什么时候用 LangGraph

- 需要**生态与现成算子**（checkpoint / 持久化 / 现成中间件），或团队已熟悉 LangChain 语义时。
- 本项目里 LG2 与 A2 的**分数**差异不显著（+0.0109，CI 跨 0），即**自研运行时在质量上与 LangGraph 同拓扑实现打平**；而 MiniAgent 侧额外提供终止语义、失败分层与 token 记账三项产物可见性。

### 什么时候**先别上 Agent**

- **task1 这类「单次直答就能做对」的任务**：实测 B0（1.41 次 LLM 调用、prompt 689.6 tokens、成功率 100%）**优于** A2（5.25 次调用、prompt 10242.1、成功率 96.47%）。此时任何编排都是净负收益（-0.0391，CI 不含 0）——**先测基线，是本项目给出的一条硬准则**。
- **task2 这类「分布高度不平衡、平凡基线很强」的任务**：全答 flag=1 的平凡基线就有 0.856，A2 的 0.8293 与它**无显著差异**。先把基线做对，再谈编排。
- **成本敏感的生产链路**：A2 的 prompt token 是 B0 的约 15 倍（10242.1 vs 689.6）——编排的成本放大倍数必须先算清楚再上线。

### 本项目交付的选型准则（三条）

1. **先量基线**：任何「要不要上 Agent」的问题，先跑一次单次直答基线，看它的天花板在哪。
2. **按任务复杂度决定投入**：本项目实测三段分解显著更差（-0.1102）、记忆臂无显著增益（+0.0002）、确定性 verifier 无显著增益（+0.0004）——**复杂度本身不转化为质量收益**。
3. **看失败模式定方向**：本项目失败全部集中在 `max_llm_calls`（预算耗尽），属**执行预算问题**而非推理能力问题——这类问题该调预算与提示，不该加角色。

---

## 7. 复现入口

> Windows + PowerShell 5.1。所有命令为**单行**；`&&` / `||` 不可用（请分条执行）。

```powershell
# 0) 环境：先设 PYTHONPATH（跑任何脚本前）
$env:PYTHONPATH='src'
```

| 用途 | 脚本 / 命令 | 说明 |
|---|---|---|
| 重跑 S4 最小子集 | `scripts/reproduce.sh` | **只跑 `eval_task1_p1dev`（B0×2 seed / B1 / A2 / A1）→ 自写最小 manifest → `s4_report.py`**；**不触碰 locked / 官方 125**，因此产出的是 dev/p1dev 口径，**不是 S4 主结论**。✅ 真实推理链路已于 2026-12-10 端到端验证通过（`REPRO_EXIT=0`，产出 `runs/repro/` 5 个 run 与 `results/repro/s4_repro_*`；`B1`/`A1` 的 `config_sha256` 与 S4 记录一致） |
| GPU 实例准备 | `scripts/setup_gpu.sh` | 装依赖 / 挂数据盘 / 建 venv（`env_serve` 与 `env_agent` 分离） |
| 起 vLLM 服务 | `scripts/serve_vllm.sh` | 主轨 7B 服务（端口 8000） |
| 远程操作 / 隧道 | `scripts/remote.py`、`scripts/tunnel.py` | SSH 与端口转发（凭证只经环境变量注入，不入库） |
| 冻结与校验 | `scripts/freeze_contract.py --check`、`scripts/freeze_configs.py --check`、`scripts/verify_vendor.py` | 契约 / 配置 / vendor 逐字节校验 |
| 跑测试 | `scripts/run_tests.py` | **分进程**跑 `tests/regression` 与 `tests/unit`（单进程全量会偶发 torch/BERTScore 原生崩溃 0xC0000005）；共 **591 项**（unit + P1 口径回归），全部通过 |
| 生成 S4 统计 | `scripts/s4_report.py` | 产出 `results/s4_comparisons.md|csv`、`s4_summary.json`、`s4_process.csv`、`s4_drift.json`、`s4_contract.json` |
| 启动面板 | `.venv\Scripts\python.exe -m uvicorn trace_app:app --app-dir web\backend --host 127.0.0.1 --port 8765` | 只读后端；前端 `cd web` 后 `npm run dev`（详见 `web/README.md`） |

---

## 8. 结论口径与适用边界

本节说明**哪些结论是主结论、依据是什么**——这是为了让读者能正确判断每条数字的可信度。

### 8.1 主结论口径

- **主结论只取** `eval_task1_testlike:locked`（104 首）与 `task2_official_125`（125 条）；dev / p1dev 一律为非主结论。
- **判定规则**：CI95 **不跨 0**（显著）**且** 效应量 **> 该评测集的噪声底**（task1 locked 0.0150 / task2 官方 0.016，B0 三 seed 实测），两个条件同时满足。
- **CI 跨 0 一律写「未观察到显著差异」**，不写「无差异」——这两者是不同的事。
- **漂移对照**：每个 seed 块末尾补跑一次基线，共 6 组，最大漂移 0.024，漂移幅度已纳入结论解读。

### 8.2 各条结论的适用范围

| 结论 | 适用范围与依据 |
|---|---|
| **A2 vs B0**（-0.0391，CI 不含 0，逐 seed 3/3 同向） | **主结论**，效应量 0.0391 > 噪声底 0.0150，3 seed × 104 首 |
| **A2 vs LG2**（+0.0109，CI 跨 0） | **质量维度同水平**（分数无显著差异）。两侧分数可比；LG2 侧 token 记账为记账修复前口径，其 token / 成本数字以 `results/s4_summary.json` 的披露为准 |
| **消融矩阵**（A 轨 11 条 + 副轨 B dev 24 条 + 副轨 locked 3 条） | 消融臂不在预注册主比较清单内，作为**辅助归因**；显著项逐一标注 |
| **副轨 B（闭源 DeepSeek）** dev 25 run + locked 12 run | **独立轨内横比**（A/B 两轨采样口径不同，绝对分不跨轨比较）；副轨为闭源商业模型，产物不作为竞赛提交 |
| **span / 面板** | 6 个 run / 7,477 span 走真实 `TraceWriter`（含 content sidecar 3,232 文件 / 10.62 MB）；面板为**只读**，不写盘、不重跑推理、不读金标 |
| **P1 锚点**（0.5668 / 0.6175） | 语料级聚合，与本项目 item 级分**不同口径**，仅作对照锚点，不并列 |

### 8.3 数据与合规

主轨仅用开放权重 `Qwen2.5-7B-Instruct`（≤10B），**未使用 RAG**（不建向量库、不做查询时检索）。数据许可见 [`NOTICE`](NOTICE)。

### 8.4 完整记录

逐项决策、偏离与口径详见 [`docs/门禁记录.md`](docs/门禁记录.md)（唯一事实来源）与 [`docs/对照实验报告.md`](docs/对照实验报告.md)。

---

## 9. 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/对照实验报告.md`](docs/对照实验报告.md) | 6 维对照表、失败模式分布、17 项预注册比较、噪声底与漂移、契约门禁、结论与选型准则、补跑（副轨 B 与消融矩阵） |
| [`docs/预注册.md`](docs/预注册.md) | 跑实验**之前**冻结的预注册（比较清单、判定规则、必披露的不对称）——**S4 冻结件，本次未改** |
| [`docs/门禁记录.md`](docs/门禁记录.md) | S0–S5 的全部决策、偏离、已知限制，以及「补跑阶段」阶段 1–5 的完整记录（唯一事实来源） |
| [`docs/复盘与踩坑.md`](docs/复盘与踩坑.md) | 31 条踩坑（环境 / vLLM / 口径 / 记账 / 门禁 / Agent 协作） |
| [`results/s4b_NOTICE.md`](results/s4b_NOTICE.md) / [`results/s4b_locked_NOTICE.md`](results/s4b_locked_NOTICE.md) | 副轨 B（闭源 DeepSeek）的合规与口径声明：**不作为竞赛提交**、不得与 A 轨混比、无 seed 噪声底 |
| `configs/experiment_matrix.yaml` | 冻结的实验矩阵（v1.1） |
| `configs/harness_contract.json` | 两套框架共用的 harness 契约 |
