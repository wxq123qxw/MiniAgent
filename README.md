# P2 · MiniAgent —— 自研 Agent 运行时 + 多智能体编排 + 全链路可观测

用**同一套古诗词评测数据**与**同一份 harness 契约**，把自研的轻量 Agent 运行时 **MiniAgent** 与 **LangGraph 1.2.25** 放在同一任务上做同口径对照实验。

> **先看结论**：在 task1（locked，104 首，3 seed）上，**多智能体编排 A2 显著不如单次直答基线 B0**（0.5048 vs 0.5438，diff **-0.0391**，CI95 [-0.0733, -0.0023]），逐 seed -0.0554 / -0.0353 / -0.0265，方向一致。这是一个**诚实的负结果**，完整分析见 [`docs/对照实验报告.md`](docs/对照实验报告.md)。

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
   │  执行树 / 甘特 / 成本 / 双 run 对比 —— 无 span 的 run 只到 item 级   │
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
- **dev / p1dev 不是主结论**；且 p1dev 本次**只报了全 31 条，未给方案 §3 要求的 clean-29**（剔除 idx 2/8）→ p1dev 上的任何结论都不能升级为主结论。

---

## 5. Bad Case（全部取自 dev / p1dev，不涉及 locked 与官方 125）

可复现线索统一指向 `runs/s4/<run_id>/records/<idx>.json`（预测记录）与 `runs/s4/<run_id>/items.jsonl`（逐 item 终止、调用数、失败层级）。

| # | run_id | idx | termination | 现象 | 可复现线索 |
|---|---|---|---|---|---|
| 1 | `A1_A_eval_task1_testlike_dev_s20261101` | 18 | `loop_detected` | 单 Agent 连续 3 次重复同一 `submit_answer` 调用，被循环检测终止；输出为**空记录**（词/句/情感全空），该条完全无产出。llm 5 次 / tool 4 次 / 84.4 s | `runs/s4/A1_A_eval_task1_testlike_dev_s20261101/records/18.json`；`items.jsonl` 同 idx 行（`failures`: 「连续 2 次相同调用」+「循环检测」） |
| 2 | `A1_A_eval_task1_testlike_dev_s20261101` | 85 | `max_llm_calls` | 12 次 LLM 调用仍未收敛到合法提交，被预算强制收敛（切 `tool_choice=submit_answer`）后仍超限；空记录。**同一 idx 在多个消融里复现**：`ABL_NO_RETRY` → `validator_exhausted`、`ABL_MAX_CALLS_6` → `max_llm_calls`、`ABL_TOOL_CHOICE_AUTO_FINAL` → `max_llm_calls`（不同终止名，同一条难例） | `runs/s4/A1_A_eval_task1_testlike_dev_s20261101/records/85.json`；`runs/s4/ABL_*_A_eval_task1_testlike_dev_s20261101/records/85.json` |
| 3 | `A1_A_eval_task1_testlike_dev_s20261101` | 131 | `loop_detected` | 13 次工具调用 / 6 次 LLM 调用后仍重复同一动作被终止，耗时 197.2 s（本 run 最慢）。**注意：这条不是空记录** —— 终止前已产出完整词/句/情感答案（`choose_id=C`），但 `parse_ok=false`、`truncated_calls=1`、`degraded=true`（循环检测终止 + 「连续 2 次相同调用」失败），属「降级但仍产出」，与第 7 条同类 | `runs/s4/A1_A_eval_task1_testlike_dev_s20261101/records/131.json`；`items.jsonl` 同 idx 行（`failures`: 「工具 submit_answer 连续 2 次相同调用」+「循环检测：连续 3 次相同工具调用，终止」） |
| 4 | `A1_A_eval_task1_p1dev_all_s20261101` | 8 | `max_tool_calls` | 只用 2 次 LLM 调用就产生 **15 次工具调用**，撞上工具调用上限被终止；空记录。这是「工具调用远多于 LLM 调用」的典型形态（注意 idx 8 也是 p1dev 中与 P1 few-shot 同题、被标为 contaminated 的条目） | `runs/s4/A1_A_eval_task1_p1dev_all_s20261101/records/8.json` |
| 5 | `LG1_A_eval_task1_testlike_dev_s20261101` | 6 | `validator_exhausted` | LangGraph `create_agent` 侧 4 次 LLM / 4 次工具后校验器耗尽，**句级答案缺失**（`ans_qa_sents` 为空），`degraded=true`。每次失败都带**已知不对称**标注：模型侧 tools 数组由 LangChain 派生，与 MiniAgent 的 `tools_sha256` 不同 → LG1 不是拓扑受控对照 | `runs/s4/LG1_A_eval_task1_testlike_dev_s20261101/records/6.json`；`items.jsonl` 同 idx 行的 `failures[].level = solver_words / solver_sents / solver_emotion` |
| 6 | `LG1_A_eval_task1_p1dev_all_s20261101` | 0 | `validator_exhausted` | 同类：3 次 LLM / 6 次工具后校验器耗尽，答案字段缺失。LG1 在 p1dev 上共 9/31 条非 ok（`validator_exhausted` 6 + `max_llm_calls` 3），成功率仅 70.97% | `runs/s4/LG1_A_eval_task1_p1dev_all_s20261101/records/0.json` |
| 7 | `B3_A_eval_task1_testlike_dev_s20261101` | 6 | `validator_exhausted` | 「分解 + 确定性校验 + 重试」在句级校验上连续失败 3 次（`failures[].level = solver_sents`），终止为 `validator_exhausted`；注意 `degraded=false` 且词/句/情感答案**有内容** —— 属「降级但仍产出」，与 A1/LG1 的无产出失败不同质 | `runs/s4/B3_A_eval_task1_testlike_dev_s20261101/records/6.json` |

---

## 6. 选型结论（诚实版）

### 什么时候用 MiniAgent

- 需要**自研运行时**的可控性：终端工具（`submit_answer`）+ 严格 schema 校验 + 明确的终止语义（`ok` / `validator_exhausted` / `max_llm_calls` / `max_tool_calls` / `loop_detected`），且需要把失败分层（`failures[].level`）写进产物。
- 需要**同一套 harness 契约**同时驱动自研框架与主流框架，做同口径对照（本项目的实验基础设施）。
- 需要**经验规则表式的可控记忆**（非向量库）时，A3 的记忆臂可用 —— 但本项目实测 **A3 ≈ A2（+0.0002，不显著）**，所以「上记忆」本身**不构成**选它的理由。

### 什么时候用 LangGraph

- 需要**生态与现成算子**（checkpoint / 持久化 / 现成中间件），或团队已熟悉 LangChain 语义时。
- 本项目里 LG2 与 A2 的**分数**差异不显著（+0.0109，CI 跨 0），而 LG2 侧我们**没有** MiniAgent 那样的终止/失败分层产物可见性（面板里 LG2 的延迟未记录）→ 选 LangGraph 时要自己补这层观测。

### 什么时候**两者都不该用**

- **task1 这类「单次直答就能做对」的任务**：实测 B0（1.41 次 LLM 调用、prompt 689.6 tokens、成功率 100%）**优于** A2（5.25 次调用、prompt 10242.1、成功率 96.47%）。此时任何编排都是净负收益（-0.0391，CI 不含 0）。
- **task2 这类「分布高度不平衡、平凡基线很强」的任务**：全答 flag=1 的平凡基线就有 0.856，A2 的 0.8293 与它**无显著差异**。此时不需要 agent，先把基线做对。
- **成本敏感的生产链路**：A2 的 prompt token 是 B0 的约 15 倍（10242.1 vs 689.6），换来的 task1 分数是**负**的。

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

## 8. 已知限制

完整清单见 [`docs/门禁记录.md`](docs/门禁记录.md) 的 S4 / S5 / 「补跑阶段」章节，此处只列最影响结论解读的：

1. **契约门禁不可裁定**：§8.2 在 3 个 seed 上未通过，token 判据受 LG2 记账缺陷污染（代码已修、**未重跑**）→ LG2 的 token / 成本数字不可用；`tool_calls` 两侧口径不可比；`calls_equal=false` 是真实差异（逐 item 轨迹分叉，总量 537 vs 547）。→ **`A2 vs LG2` 的分数只作参考**。
2. **口径差异**：S4 的 item 分 ≠ P1 语料级聚合，**不能**与 P1 锚点（0.5668 / 0.6175）直接比。
3. **p1dev 缺 clean-29**（方案 §3 要求）→ p1dev 结论不可作主结论；dev / p1dev 一律非主结论。
4. **可观测性：多数 run 仍「有模型无数据」**：`run_agent` 现已接真实 `TraceWriter`，但 S4 / s4a / s4b 的绝大多数 run 是**在接线之前跑的**，磁盘上没有 `spans.jsonl` → 这些 run 的面板**仍只能到 item 级**；**甘特不是时间分布证据**（合成轴），**成本瀑布不是按角色/按轮次成本证据**。接线后带真实 span 的共 **6 个 run / 7477 span**（`runs/s5_demo/` demo 115 span / 树深 4 / content 54 文件；`runs/repro/` A1 279 与 A2 650；`runs/s4b_locked/` A2_B 三个 seed 2148 / 2128 / 2157），**span 通道已在真实 run 上验证**；其余 run 覆盖仍缺。
5. **LangGraph 侧延迟未记录**（`latency_ms=0`）→ 延迟维度**不可比**，面板在任一侧未记录时不做差。
6. **副轨（闭源 DeepSeek）已跑但不作竞赛提交**：副轨 B dev **25 run** + locked **12 run** 已实跑，`ABL_THINKING_HIGH` / `ABL_FLASH` 与 16 个原未跑消融**全部实现**（14 个在 B 轨实跑、7 个在 A 轨实跑，其中 `TEMP_0` / `SEED_FIXED_OFF` 因 B 轨是空操作只跑在 A 轨）；但副轨为**闭源商业模型**，其数字**不作为竞赛提交、不得与 A 轨数字混比**；副轨 locked 无 seed 噪声底（改用 B0 三次重复的重复方差 0.041 判定），B 轨 LG2 的 token / 成本**可用**（记账修复后的干净口径），但契约门禁**未通过**（`token_ratio` 0.248 / 0.286 / 0.238 远超容差 0.02，且 `calls_equal=false`）→ `A2 vs LG2` **不构成拓扑受控的框架对照结论**。逐项状态见 `docs/门禁记录.md` 的「未跑项现状」清单。
7. **未打分 run**：8 个（消融配置不在预注册比较清单内；TRIV 的 dev/p1dev 变体无对照方），清单见 `results/s4_summary.json` 的 `unscored_runs` 与 `results/s4_comparisons.md` D2。
8. **其他**：LG1 未实现基于 token 使用率的降级级别；LG2 未实现每角色调用上限与 token 预检裁剪；manifest 里 `cached` 条目 `wall_seconds=0`；B0N 的 N=6 由 dev 先导估计；单进程全量测试偶发原生崩溃未证伪；`results/metrics_LG2_*.json` 仍是记账修复前的旧口径。

---

## 9. 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/对照实验报告.md`](docs/对照实验报告.md) | 6 维对照表、失败模式分布、17 项比较、噪声底与漂移、契约门禁、诚实结论、补跑（副轨 B 与消融矩阵） |
| [`docs/预注册.md`](docs/预注册.md) | 跑实验**之前**冻结的预注册（比较清单、判定规则、必披露的不对称）——**S4 冻结件，本次未改** |
| [`docs/门禁记录.md`](docs/门禁记录.md) | S0–S5 的全部决策、偏离、已知限制，以及「补跑阶段」阶段 1–5 的完整记录（唯一事实来源） |
| [`docs/复盘与踩坑.md`](docs/复盘与踩坑.md) | 31 条踩坑（环境 / vLLM / 口径 / 记账 / 门禁 / Agent 协作） |
| [`results/s4b_NOTICE.md`](results/s4b_NOTICE.md) / [`results/s4b_locked_NOTICE.md`](results/s4b_locked_NOTICE.md) | 副轨 B（闭源 DeepSeek）的合规与口径声明：**不作为竞赛提交**、不得与 A 轨混比、无 seed 噪声底 |
| `configs/experiment_matrix.yaml` | 冻结的实验矩阵（v1.1） |
| `configs/harness_contract.json` | 两套框架共用的 harness 契约 |
