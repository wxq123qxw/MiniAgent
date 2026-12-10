# 副轨 B（闭源 DeepSeek）locked 分片 — 产物声明 / NOTICE

> 本目录（`results/s4b_locked*`）与 `runs/s4b_locked/` 下的全部产物均为**副轨 B**：
> 闭源商业模型 DeepSeek（`deepseek-v4-pro`）。**副轨产物一律不作为竞赛提交**，
> **不得与 A 轨（开源 Qwen2.5-7B-Instruct）数字混比**，也不进入主轨合规结论。
> 主轨合规结论只取 A 轨（`eval_task1_testlike:locked` 与 `task2_official_125`）。
> 本轮**未跑、也不允许跑** `task2_official_125`（B 轨白名单里没有任何该评测集的条目）。

## 1. 本轮跑的是什么

- 12 条 run = `A2` / `LG2` / `B0` / `B0N` × seed `20261101` / `20261102` / `20261103`，
  评测集 `eval_task1_testlike`，split `locked`，每条 104 条 item，全部 exit 0。
- `B0N` 一律 `--n 6`（`b0n_n=6`，与冻结白名单一致）。
- 运行器：`miniagent.runners.run_agent`（A2 / LG2）、`miniagent.runners.run_baseline`（B0）、
  `miniagent.runners.run_b0n`（B0N）；统一 `--concurrency 32`。
- 冻结白名单：`artifacts/eval/FROZEN_CONFIGS.json` 现有 35 条（A 轨 23 + B 轨 12）。
  本轮 12 个 run 的 `config_sha256` **逐条命中**白名单（已核对，见 `results/s4b_locked_summary.json`
  与各 run 的 `summary.json`）。

## 2. 3 次重复 ≠ 3 个 seed（重要）

- 副轨 B **不向 DeepSeek API 传 seed**（`sampling.seed = None`，见 `configs/tracks.yaml`）。
  manifest 里的 `seed=20261101/20261102/20261103` **只是运行身份**（用于区分产物目录、
  对齐白名单条目），**不代表三次不同的采样种子**。
- 因此这 3 次是**同配置、同采样口径的重复运行**，度量的是**重复方差**，
  **不是** A 轨那种「换 seed 采样」的 seed 方差。
- 统计口径（`scripts/s4_report.py` 已是此口径）：**先对每个 item 取 3 次的均值，
  再只在 item 维度做配对 bootstrap**（重采样下标两侧共用，n=2000，boot_seed=20261102）。
  CI 跨 0 即「未观察到显著差异」。

## 3. 噪声底口径（本轮报告未产出噪声底，勿误引用）

- `scripts/s4_report.py` 的噪声底函数 `noise_floor(...)` 的 `track` 参数**硬编码为 "A"**
  （`scripts/s4_report.py:1033`），本 manifest 只有 B 轨条目 → **本轮报告的 `noise_floors` 为空
  （0 组）**。`results/s4b_locked_summary.json` 的 `noise_floors: []` 即为此事实，**不得**引用
  A 轨的噪声底数值来判定 B 轨结论。
- 作为替代，本 NOTICE 另给 **B0 三次重复的重复方差**（**不是** A 轨那种 seed 噪声底）：
  - 逐 item 跨 3 次重复的极差：**mean_item_spread = 0.040989**，**max_item_spread = 0.385930**；
  - 第 1 次 vs 第 3 次配对 bootstrap：abs_diff = 0.017895，CI95 = [0.002821, 0.035689]，
    significant = **true**。
  - 解读：重复方差本身就能让两次同配置运行差出约 0.018（CI 不跨 0），
    因此**小于该量级的差异不得当作配置效应**。

## 4. 三条主比较（`results/s4b_locked_comparisons.csv`）

| 比较 | n_items | a_mean | b_mean | abs_diff | CI95_diff | significant |
|---|---|---|---|---|---|---|
| A2 vs B0 | 104 | 0.554536 | 0.555664 | -0.001127 | [-0.023032, 0.02314] | false |
| A2 vs B0N | 104 | 0.554536 | 0.556232 | -0.001695 | [-0.023509, 0.02258] | false |
| A2 vs LG2 | 104 | 0.554536 | 0.547050 | 0.007486 | [-0.015045, 0.02976] | false |

三条**均未观察到显著差异**（CI 均跨 0），且效应量（|abs_diff| ≤ 0.0075）**小于**上面 B0
三次重复的重复方差量级（0.018~0.041）→ **本轮 B 轨 locked 上，A2 与 B0 / B0N / LG2 的差异
不可判为配置效应**（副轨参考性结论，不构成竞赛提交依据）。

## 5. 契约门禁（A2 ↔ LG2，每个 seed 一条，共 3 条）

来源：`results/s4b_locked_contract.json`。

| seed | passed | calls_equal | token_ratio | A2 / LG2 的 LLM 调用 |
|---|---|---|---|---|
| 20261101 | false | false | 0.248216 | 471 / 501 |
| 20261102 | false | false | 0.286476 | 465 / 505 |
| 20261103 | false | false | 0.237635 | 473 / 502 |

- 三条门禁**均未通过**。`calls_equal=false` 是**真实差异**（调用轨迹分叉，总量接近），
  不是记账缺陷造成。
- **口径统一（与 `results/s4b_NOTICE.md` §5 一致）**：**B 轨 LG2 的 token / 成本可用**
  （记账修复后的干净口径，见 §6）→ **门禁未通过的原因不是「token 不可用」，而是两项判据真的不满足**：
  **`token_ratio`（0.248 / 0.286 / 0.238）远超容差 0.02**，**且 `calls_equal=false`**。
- 因此**不得**据本门禁给出「等价性」结论；反过来也**不得**把门禁未通过解释成「LG2 token 不可用」。
  `A2 vs LG2` 的分数比较（+0.007486，CI95 [-0.015045, 0.02976]）**不构成拓扑受控的框架对照结论**，
  只作参考。

## 6. 费用与耗时口径

- harness 记账（各 run `summary.json.cost_usd` 之和）：**2.699077 USD**
  （A2 三次 0.371887 / 0.322325 / 0.329937；B0 三次 0.147176 / 0.076324 / 0.076696；
  B0N 三次 0.458269 / 0.457727 / 0.458736；LG2 三次均为 0）。
- **LG2 需按 token 复算**（`lgbaseline` 不计价）：3 次合计 prompt 3,438,003 / cached 3,256,320 /
  completion 771,062 → 按 `configs/tracks.yaml` 的 `deepseek-v4-pro` 峰时价
  （input_miss 1.32 / input_hit 0.044 / output 3.96 USD per 1M）复算 = **3.436505 USD**
  （未命中 0.239822 + 命中 0.143278 + 输出 3.053406）。
- **本轮总 API 费用 ≈ 6.1356 USD**。
- 耗时：12 条 run 的 `wall_seconds` 之和 = **1382.9 s ≈ 23.0 min**（端到端批次约 26 min）。
- 价格说明：按 `configs/tracks.yaml` 的**峰时价保守计价**，未按调用时间戳做分时重算。
- **口径说明（与脚本静态披露的差异）**：`results/s4b_locked_process.csv` 的 LG2 行沿用脚本的
  静态批注「token/成本不可用（LG2 记账缺陷：角色级累计 usage 被重复累加）」——该批注是
  **A 轨时期**的通用披露；而 B 轨 LG2 走的是记账修复后的路径
  （`src/lgbaseline/lg2.py:896-904` 按**本次调用**的 delta 记账，不再三角累加），
  与本项目既有结论（`results/s4b_NOTICE.md` §4）对 B 轨 LG2 的表述一致：
  **B 轨 LG2 的 token 是干净口径**，因此上述复算可用；**A 轨 LG2 的历史 token / 成本数字仍不可用**。
  同时注意 `tool_calls` 两侧口径不同（MiniAgent 取每角色最后一次调用，LG2 为 item 级累计），
  **不可比**。

## 7. locked 访问日志核验（`artifacts/eval/locked_access.log`）

- 本轮新增 **track="B" 且 decision="allow" 共 24 行**：
  - **12 行**来自运行器（`miniagent.runners.run_agent` 6、`run_baseline` 3、`run_b0n` 3），
    正好对应 12 个 run（run_id 逐条可对）；
  - **12 行**来自打分器（`miniagent.eval.score`，`s4_report` 逐 run 复算 item 分数时产生）。
- **track="B" 的 deny 行：0**；split 全部为 `locked`；
  **没有任何 `task2_official_125` 的 B 轨访问行**。
- 首次放行确认：第一个 run `B0_B_eval_task1_testlike_locked_s20261101`（05:07:38Z）
  exit 0，日志 `decision=allow`，其 `config_sha256` 与白名单 `B0 / track=B / seeds=[20261101]` 条目一致，
  其余 11 条才继续执行。

## 8. 其它披露

- **B0N 的 `summary.json.compliance`**：`src/miniagent/runners/run_b0n.py` 把该字段硬编码为
  主轨文案（`src/` 不在本次改动范围内）。为满足「副轨产物必须自曝副轨口径」的要求，
  本轮**只把这 3 个 run 的 `summary.json.compliance` 改写为「副轨：闭源 DeepSeek，不作为竞赛提交」**，
  该字段之外的所有产物逐字未动。A2 / LG2 / B0 的 compliance 由运行器按 track 直接写出。
- 本轮**未产生漂移对照**（`role=drift` 的 B0 补跑未纳入白名单与本次范围）：
  `results/s4b_locked_drift.json` 为空数组。
- 副轨 B 的采样口径（temperature=0.0 / max_tokens=1024 / thinking=disabled）与 A 轨不同，
  **两轨分数、成本、token 只能各自内部横比，不得跨轨比较绝对值**。
- **报告 `results/s4b_locked_comparisons.md`（以及 `results/s4b_comparisons.md`）的 D7 小节
  「LG2 的成本口径不可用（§8.2 契约门禁不可裁定）」是 A 轨口径的静态文案，对 B 轨已过期；
  B 轨以本 NOTICE 与 `results/s4b_NOTICE.md` 为准**（B 轨 LG2 的 token / 成本可用，
  门禁未通过的原因是 `token_ratio` 超容差 + `calls_equal=false`，不是 token 不可用）**。
- 产物目录：`runs/s4b_locked/`（12 个 run + `manifest.json`）、`results/s4b_locked/`（打分产物）、
  `results/s4b_locked_{comparisons,process,contract,drift,summary}.*`、本文件。
