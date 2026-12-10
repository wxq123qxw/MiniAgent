# 副轨 B（DeepSeek）dev 子集 — 产物声明 / NOTICE

> **状态（2026-12-10）：本轮 dev 最小子集已实跑完成**（8 个 run，exit 0），
> 产物见 `runs/s4b/` 与本目录 `results/s4b_*`；`A1` 因副轨 B 工具集缺角色未跑成（见 §8）。
> 下述声明适用于本目录及 `runs/s4b/` 下的**全部副轨 B 产物**。

## 1. 副轨定义与合规标注

- 本目录（`results/s4b_*`）与 `runs/s4b/` 下的**全部产物均为副轨 B（闭源 DeepSeek）产物**。
- DeepSeek 属**闭源商业模型**，**所有副轨 B 产物一律标注「不作为竞赛提交」**；
  副轨 B 的任何数字**不得**用于竞赛提交、不得进入主轨合规结论、不得与开源主轨 Qwen2.5-7B
  的可提交产物混列。
- 主轨合规结论**只取 A 轨**（开源 Qwen2.5-7B-Instruct，≤10B，无查询时检索，无向量库）。

## 2. 口径声明

- 本子集只跑 `eval_task1_testlike` 的 **dev split（45 条）**，属于**dev 口径**，
  **不是 S4 主结论**。S4 主结论只取 `eval_task1_testlike:locked` 与 `task2_official_125`，
  这两处本轮**未跑、也不允许跑**（预注册冻结协议）。
- **不得与 A 轨数字混比**：副轨 B 的模型、采样口径（temperature=0.0、max_tokens=1024、
  thinking=disabled）与 A 轨（temperature=0.2、本地 vLLM）不同，A/B 两轨的分数、成本、
  token 只能各自内部横比（同一轨内不同配置的对比），**不得跨轨比较绝对值**。

## 3. 无 seed 方差 / 无噪声底

- 副轨 B **不向 API 传 seed**（DeepSeek API 无 seed 参数；`configs/tracks.yaml` 的
  `sampling.seed: none`，`configs/harness_contract.json` 的 `sampling.trackB.seed: none`）。
- 因此副轨 B **没有 seed 方差，也就没有噪声底**：`s4_report.py` 的噪声底用 B0 的多 seed
  跨 seed 极差估计，副轨 B 只有单次运行 → **本子集不产出噪声底**，
  任何显著性判定都**不得**引用 A 轨的噪声底数值。
- manifest 里的 `seed=20261101` 仅为**运行标识与 manifest 字段一致性**而保留，
  **不代表**实际采样种子。

## 4. LG2 token 口径（副轨 B 为干净口径）

- 副轨 B 的 LG2 运行在 `src/lgbaseline/lg2.py` **记账修复之后**的代码上，
  其 prompt / completion / cached token 与成本为**干净口径（可用）**。
- 与之相对，A 轨的历史 LG2 token 因修复前的**角色级累计 usage 重复累加（三角累加）**缺陷
  而被放大 → **A 轨历史 LG2 的 token / 成本数字不可用**。
- 因此 A 轨与 B 轨的 LG2 token 数字**本身就不可直接对比**（一个是修复后、一个是修复前口径）。
- MiniAgent 与 LG2 的 `tool_calls` 统计口径仍**不同**（MiniAgent 取每角色最后一次尝试，
  LG2 取 item 级累计）→ `tool_calls` 列**不可比**（该口径差异与记账缺陷无关）。
- **重要更正**：`scripts/s4_report.py` 里那段「LG2 token / 成本不可用（记账缺陷）」「契约门禁
  不可裁定」的披露文案（`LG2_COST_DEFECT` / `LG2_TOOLCALLS_MISMATCH` / 报告 D7 小节 /
  `results/s4b_process.csv` 中 LG2 行的 `cost_metrics_note`）是**按 A 轨历史缺陷写的**，
  **对副轨 B 已过期**：B 轨 LG2 的 prompt / completion / cached token 是记账修复后的**干净口径、
  可用**，其费用按下述价目复算。**正确表述以本 NOTICE 为准**，
  报告脚本中该段 A 轨文案在 B 轨产物里属**已知过期披露**，不得据此认为 B 轨 LG2 token 不可用。

## 5. 契约门禁

- `A2 vs LG2` 的 §8.2 契约门禁在副轨 B 上的结果**只作参考**：门禁判定值
  （`passed` / `calls_equal` / `token_ratio`）按实跑如实记录，
  但 `calls_equal=false` 属真实轨迹分叉，而框架等价性前提须由该门禁自身证实，
  不得直接推出框架层面的结论。
- 本轮实跑值：`passed=false`、`calls_equal=false`（A2 216 次 vs LG2 215 次 LLM 调用）、
  `token_ratio=0.156586`（容差 0.02）→ **门禁未通过**，B 轨的 `A2 vs LG2` 分数比较
  （-0.023901，CI95 [-0.060554, 0.006670]）因此**只作参考，不构成拓扑受控的框架对照结论**。

## 6. 费用口径

- 费用按 `configs/tracks.yaml` 的 `price.models.deepseek-v4-pro` 估算
  （USD / 1M tokens：input_miss=1.32、input_hit=0.044、output=3.96），
  **默认按峰时价保守计价**，并以各 run `summary.json` 的实际
  prompt / completion / cached tokens 复算。
- MiniAgent 侧 run（A2/B0/B0N/B1/B2/B3）由 harness 记录的 `cost_usd` 与上述价目**复算一致**
  （逐 run 完全相等）。
- LangGraph 侧 run（LG1/LG2）的 harness `cost_usd` **恒为 0**（`lgbaseline` 不做计价），
  其费用**只能**按上式由 token 复算得到：`LG1` ≈ 0.6231 USD、`LG2` ≈ 0.5989 USD。
- 本轮 8 个 run 的**总 API 费用 ≈ 2.1031 USD**（含 LG1/LG2 的复算费用）。

## 7. 冻结协议

- 本副轨 B 子集**不涉及** `eval_task1_testlike:locked` 与 `task2_official_125`，
  `artifacts/eval/FROZEN_CONFIGS.json` 白名单**不含任何 B 轨条目**，
  `artifacts/eval/locked_access.log` 中**不得**出现 B 轨 allow 行。
- 本轮实跑后复核：`artifacts/eval/locked_access.log` 中**无** `"track": "B"` 的行。

## 8. 本轮实跑清单与未跑成项

- 实跑成功（均 exit 0、45 条 dev、`summary.json` + `items.jsonl` + `predictions.json` 齐备）：
  `A2`、`B0`、`B0N`（`--n 6`）、`LG2`、`B1`、`B2`、`B3`、`LG1`，
  run_id 形如 `<CONFIG>_B_eval_task1_testlike_dev_s20261101`，清单见 `runs/s4b/manifest.json`。
- **`A1` 未跑成（阻塞）**：`A1` 需要角色 `solver_all`，而 `configs/toolsets/task1_trackB.json`
  的 `roles` 里**没有**该角色（只有 planner / solver_words / solver_sents / solver_emotion /
  assembler / verifier / finalizer），run 直接以 `KeyError: 工具集 'task1_trackB' 里没有角色
  'solver_all'` 退出（exit 1，未产生 run 目录）。
  最小修复 = 在 `configs/toolsets/task1_trackB.json` 补一个与 `task1_trackA.json` 同构的
  `solver_all` 角色（并同步 `configs/harness_contract.json` 的 `tools_sha256_by_role.task1_trackB`
  与 `toolset_sha256`）。**该修复属改 `configs/`，本阶段未做**（冻结约束）。
  因此 `A1 vs B0` 在副轨 B 上**不可计算**（`results/s4b_comparisons.md` 的 D1 小节已显式列出）。
- **运行环境提示**：`lgbaseline`（LG1/LG2）走 `langchain_openai.ChatOpenAI`，
  其 base_url 取环境变量 **`DEEPSEEK_BASE_URL`**（不是 `configs/tracks.yaml` 的 `base_url`）。
  未设该变量时 LG1/LG2 的 45 条**全部**以 `llm_error` 结束（0 token、cost 0、degraded 45）。
  本轮以 `DEEPSEEK_BASE_URL=https://api.deepseek.com/v1` + 用户级 `DEEPSEEK_API_KEY` 重跑成功。
  该配置**只经环境变量**，未改任何仓库文件。
- **报告脚本文案的适用范围**：`results/s4b_comparisons.md` 的 D1/D3/D7 等小节里，
  `s4_report.py` 的部分静态文案是**按 A 轨写的**（例如 `A1 vs B0` 的原因写作「B0 未跑 dev/p1dev」、
  D3 的 p1dev clean-29 说明、D7 的 LG2 记账缺陷说明）。在副轨 B 上：
  `A1 vs B0` 不可计算的**真实原因**是 A1 未跑成（见上），B 轨 LG2 token **可用**，
  B 轨**未跑 p1dev**。凡与本 NOTICE 冲突之处，**以本 NOTICE 为准**。
