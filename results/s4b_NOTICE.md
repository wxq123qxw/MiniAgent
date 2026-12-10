# 副轨 B（DeepSeek）dev 子集 — 产物声明 / NOTICE

> **状态（2026-12-10 更新）：本轮 dev 子集已实跑完成**（**25 个 run**，exit 0），
> 产物见 `runs/s4b/` 与本目录 `results/s4b_*`；`A1` 已在阶段 2a 补跑成功（见 §8）。
> 下述声明适用于本目录及 `runs/s4b/` 下的**全部副轨 B 产物**。

## 1. 副轨定义与合规标注

- 本目录（`results/s4b_*`）与 `runs/s4b/` 下的**全部产物均为副轨 B（闭源 DeepSeek）产物**。
- DeepSeek 属**闭源商业模型**，**所有副轨 B 产物一律标注「不作为竞赛提交」**；
  副轨 B 的任何数字**不得**用于竞赛提交、不得进入主轨合规结论、不得与开源主轨 Qwen2.5-7B
  的可提交产物混列。
- 主轨合规结论**只取 A 轨**（开源 Qwen2.5-7B-Instruct，≤10B，无查询时检索，无向量库）。
- **run 级 `summary.json.compliance` 只是最小标注**（各臂写法不一：多数只写「副轨：闭源 DeepSeek，
  不作为竞赛提交」，个别带消融说明；仅 3 个 run 额外写了「不得与 A 轨数字混比」）。
  **完整口径以本 NOTICE 为准**：副轨 B 产物一律不作为竞赛提交，且**不得与 A 轨数字混比**。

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
- **同样地，报告 `results/s4b_comparisons.md`（以及 `results/s4b_locked_comparisons.md`）的
  D7 小节「LG2 的成本口径不可用（§8.2 契约门禁不可裁定）」是 A 轨口径的静态文案，
  对 B 轨已过期**；B 轨以本 NOTICE（dev）与 `results/s4b_locked_NOTICE.md`（locked）为准。**

## 5. 契约门禁

- `A2 vs LG2` 的 §8.2 契约门禁在副轨 B 上的结果**只作参考**：门禁判定值
  （`passed` / `calls_equal` / `token_ratio`）按实跑如实记录，
  但 `calls_equal=false` 属真实轨迹分叉，而框架等价性前提须由该门禁自身证实，
  不得直接推出框架层面的结论。
- 本轮实跑值：`passed=false`、`calls_equal=false`（A2 216 次 vs LG2 215 次 LLM 调用）、
  `token_ratio=0.156586`（容差 0.02）→ **门禁未通过**。原因有二：**`token_ratio` 远超容差 0.02**
  **且 `calls_equal=false`**。
- 口径统一（与 `results/s4b_locked_NOTICE.md` §5 一致）：**B 轨 LG2 的 token / 成本可用**
  （记账修复后的干净口径）；**门禁未通过 ≠ token 不可用**，而是上述两项判据真的不满足 →
  B 轨的 `A2 vs LG2` 分数比较（-0.023901，CI95 [-0.060554, 0.006670]）因此**不构成拓扑受控的
  框架对照结论**（只作参考）。

## 6. 费用口径

- 费用按 `configs/tracks.yaml` 的 `price.models.deepseek-v4-pro` 估算
  （USD / 1M tokens：input_miss=1.32、input_hit=0.044、output=3.96），
  **默认按峰时价保守计价**，并以各 run `summary.json` 的实际
  prompt / completion / cached tokens 复算。
- MiniAgent 侧 run（A2/B0/B0N/B1/B2/B3）由 harness 记录的 `cost_usd` 与上述价目**复算一致**
  （逐 run 完全相等）。
- LangGraph 侧 run（LG1/LG2）的 harness `cost_usd` **恒为 0**（`lgbaseline` 不做计价），
  其费用**只能**按上式由 token 复算得到：`LG1` ≈ 0.6231 USD、`LG2` ≈ 0.5989 USD。
- 本轮 **25 个 run** 的**总 API 费用 ≈ 6.12 USD**：harness 记账合计 **4.9015 USD**（25 个 run 的 `summary.json.cost_usd` 求和）
  + LG1/LG2 需按 token 复算的 ≈ **1.2220 USD**（harness 侧恒为 0）。

## 7. 冻结协议

- **本节仅适用于本文件所述的 dev 子集**（`eval_task1_testlike` 的 dev split，45 条）。
- dev 子集**不涉及** `eval_task1_testlike:locked` 与 `task2_official_125`。
- **dev 子集不涉及 locked**：副轨 B 的 locked 补跑（白名单扩了 12 条 B 轨 locked 条目、
  `artifacts/eval/locked_access.log` 中有 24 行 `track="B"` 的 allow 行）的口径见
  `results/s4b_locked_NOTICE.md` 与 `docs/门禁记录.md` 的「补跑阶段 · 阶段 5」。
- 因此**本文件不对白名单内容与 locked 日志的全局状态作任何断言**。

## 8. 本轮实跑清单（25 个 run，均 exit 0、45 条 dev）

- 主比较集：`A2`、`B0`、`B0N`（`--n 6`）、`LG2`
- 次比较集：`B1`、`B2`、`B3`、`A1`、`LG1`
- 副轨专属消融（阶段 2b）：`ABL_THINKING_HIGH`、`ABL_FLASH`（见 §9）
- 开关型消融（阶段 3a，7 个）：见 §10
- 新能力型消融（阶段 3b，7 个）：见 §11
- run_id 形如 `<CONFIG>_B_eval_task1_testlike_dev_s20261101`，清单见 `runs/s4b/manifest.json`（**25 条**）。

**历史阻塞已解除（阶段 2a）**：

- `A1` 曾在阶段 1 因 `configs/toolsets/task1_trackB.json` 缺 `solver_all` 角色而 `KeyError` 退出；
  阶段 2a 已补该角色（镜像 A 轨 5 工具）并重新冻结契约（**A 轨指纹逐字节未变**），A1 随后补跑成功。
  因此 `A1 vs B0` 在副轨 B 上**已可计算**（阶段 1 的「不可计算」表述已过期）。
- `lgbaseline`（LG1/LG2）曾需环境变量 `DEEPSEEK_BASE_URL`；阶段 2a 已改为与
  `miniagent.llm.client.backend_from_tracks("B")` 同源，**不再需要该变量**（A 轨行为不变）。

## 9. 副轨专属消融（阶段 2b/2c）

- `ABL_THINKING_HIGH`：base 仍是 A2 拓扑，只在调用层注入 `thinking=True, reasoning_effort="high"`；
  `reasoning_content` 已实证回传（同路径打点 15/15 非空，带历史 9/9 原样回灌且全部 200）。
- `ABL_FLASH`：base 仍是 A2 拓扑，只把模型换成 `deepseek-flash`。
- 两者按矩阵 `ablations.track_only` **只能跑 B 轨**（A 轨跑会 exit 1）。
- 与 base 的比较由 `s4_report.py` 的「消融 vs base」给出（base 取矩阵 `ablations.base` = A2）：
  `ABL_THINKING_HIGH vs A2` **+0.039292，CI95 [0.004575, 0.079077]，显著**；
  `ABL_FLASH vs A2` +0.015276，CI95 [-0.019823, 0.053875]，不显著。
- **固有副作用（必须随数字一起引用）**：`ABL_THINKING_HIGH` 的 `truncated_calls=117`
  —— thinking 吃满 `max_tokens=1024`；未改契约的 max_tokens。
- 副轨 B 无 seed 方差 → 这两条比较**无噪声底可判**（报告已标「无噪声底可比」）。

## 10. 开关型消融（阶段 3a，7 个，B 轨 dev）

- 臂：`ABL_NO_TOOL_ERROR_FEEDBACK`、`ABL_NO_CONTEXT_COMPRESSION`、`ABL_NO_NOTES`、
  `ABL_TOOL_CHOICE_REQUIRED`、`ABL_MAX_CALLS_20`、`ABL_THINKING_LOW`、`ABL_THINKING_MAX`。
- 与 base（A2_B = 0.495614）比较：**`ABL_NO_TOOL_ERROR_FEEDBACK` +0.026799 显著**、
  **`ABL_MAX_CALLS_20` +0.033917 显著**；`NO_CONTEXT_COMPRESSION` +0.012834、`NO_NOTES` +0.017067、
  `TOOL_CHOICE_REQUIRED` +0.008955、`THINKING_LOW` +0.037797、`THINKING_MAX` −0.021051 均不显著。
- **固有副作用**：`ABL_THINKING_MAX` 的 `truncated_calls=154` / `degraded=7`（thinking 吃满 `max_tokens=1024`）；
  `reasoning_effort="max"` 的**服务端档位差异不可观测**（三档探测均 200）。
- 另有两个臂**只实现不跑**（B 轨是空操作）：`ABL_TEMP_0`（B 轨温度已 0.0）、`ABL_SEED_FIXED_OFF`（B 轨不传 seed）。

## 11. 新能力型消融（阶段 3b，7 个，B 轨 dev，**全部限 B 轨**）

- 臂与比较（vs A2_B = 0.495614）：**`ABL_LLM_VERIFIER` +0.019111，CI95 [0.000975, 0.046916]，显著**；
  `ABL_STRICT_TOOLS` +0.019653、`ABL_LLM_ROUTER` +0.008295、`ABL_RETRIEVAL_ON` +0.017980、
  `ABL_LEXICON_LOOKUP` +0.009147、`ABL_ALLUSION_HINTS_TOOL` +0.002281、`ABL_EXPERIENCE_MEMORY` +0.015574 均不显著。
- **合规标注（必须随数字一起引用）**：7 个臂的 `summary.json.compliance` 均含「副轨」+「不作为竞赛提交」且 `flagged_ablation=true`；
  `ABL_RETRIEVAL_ON` 额外标注「**违反禁止 RAG（查询时语料检索）**」、`ABL_EXPERIENCE_MEMORY` 标注「**接入向量记忆（主轨禁止向量库）**」。
- **防泄漏口径**：检索语料只取 `data/{train,test}_task1.json` 的 `title/author/content`（丢弃 `keywords/trans/emotion/qa_*/choose`）；
  词表不含金标且**不提供候选情感标签池工具**；向量记忆只读 `configs/experience_rules.json`，**不读 `artifacts/eval`**；
  `ABL_EXPERIENCE_MEMORY` 用**不依赖模型的 hashing 向量近似**（非语义向量）。
- **真跑暴露并已修的 bug**：`loop.py::_record_from_call` 原先未把 strict 形态的 `[{key,value}]` 归一化回 dict，
  导致 `ABL_STRICT_TOOLS` 的 `parse_ok=0.0`、45 条全部 `max_tool_calls` 终止；修复后 `parse_ok=1.0`（只处理 list，LLM-facing 形态逐键不变）。
- B 轨单 seed → 这 7 条比较**无噪声底可判**。
