# 副轨 B 补跑 locked —— 执行简报

> 决策来源：用户 2026-12-10 明确指示「副轨也要跑 locked」（此前主对话的默认口径是副轨只跑 dev 45 条）。
> 本简报只描述**要做什么**与**必须遵守的约束**；具体改法由主对话按它自己写的冻结机制落地。

---

## 1. 范围（不要扩大）

| 项 | 值 |
|---|---|
| eval_set / split | `eval_task1_testlike` / `locked`（104 条） |
| 轨 | B（`deepseek-v4-pro`，并发 32） |
| 配置（4 个 × 3 次重复 = 12 个 run） | `A2_B`、`LG2_B`、`B0_B`、`B0N_B` |
| 明确**不跑** | `A3_B`（记忆臂，dev 已足够；可选，+约 2 元）、`LG1_B`（非拓扑受控对照，dev 已跑）、`TRIV_B`（task2 用）、**`task2_official_125` 的任何 B 轨 run** |

**为什么是这 4 个**：A2 vs LG2 是核心问题（自研 vs LangGraph 同拓扑）；B0 是单次直答基线；
B0N 是计算量对齐对照——**缺了 B0N，"A2 花 5 次调用赢 B0" 这种话在副轨同样站不住**。

⚠️ **注意**：`configs/experiment_matrix.yaml` 里 `B0` 的 `eval_sets` 含 `task2_official_125`，
用 `--scope main` 跑 B0 会顺带把 task2 官方 125 也跑掉。要么给 B 轨单独限定 locked，
要么逐配置显式指定 eval_set/split。**不要让副轨碰到 `task2_official_125`。**

---

## 2. 冻结协议变更（**顺序不可颠倒**）

这是**显式解除锁定后重新冻结**，不是绕过守卫。三步必须按序：

1. **先**扩白名单：`artifacts/eval/FROZEN_CONFIGS.json` 增加 12 条 B 轨 locked 条目
   （`config_sha256` 按契约定义重算：`sha256(canonical_json(resolved_run_config))`，
   resolved_run_config 的键集 = `config_id/track/framework/task/eval_set/split/seeds/
   toolset_sha256/tools_sha256_by_role/system_prompt_sha256/sampling/max_llm_calls/tool_choice`）。
   `freeze_configs.py` 当前只产出 A 轨条目（23 条），**扩它的产出逻辑由主对话确认**。
2. **写留痕**：新增 `artifacts/eval/FROZEN_CONFIGS_AMENDMENT_20261210.json`，记录
   变更原因、变更前后 allowed 摘要、每条新条目的 `config_sha256`、
   `preregistration_ref`（预注册文件 sha256）、`locked_set_sha256`（LOCKED.sha256 内容）。
   同时在 `docs/门禁记录.md` 追加「冻结协议变更记录」一节，写明这是
   「显式解除锁定 → 重新冻结 → 才允许跑」的完整链路。
3. **后**才允许跑任何 B 轨 locked run。**先跑后补白名单 = 事后授权，必须避免。**

`artifacts/eval/locked_access.log` 里会第一次出现 B 轨 allow 行——这是预期的，
但报告里必须解释（副轨 B 在 dev 已先行跑过，locked 是后补的）。

---

## 3. 口径：3 次重复 ≠ 3 个 seed

副轨 **不向 API 传 seed**（`tracks.yaml` / `harness_contract.json` 里 `seed: none`），
所以这 3 次是**「API 侧非确定性的重复」**，不是 seed。

- run 标识沿用 `s20261101 / s20261102 / s20261103`（manifest 字段一致性），但必须在
  summary/报告里标注「非实际采样种子」（沿用 `results/s4b_NOTICE.md` §3 的做法）。
- **统计合成规则必须与 A 轨同构**：先对每个 item 取 3 次重复的**均值**作为该 item 的分数，
  再**只在 item 维度**做配对 bootstrap；不得把 3×N 个观测当独立样本。
- **副轨没有噪声底**（无 seed 方差）→ 任何显著性判定**不得**引用 A 轨的噪声底数值。

---

## 4. 成本与耗时（用 dev 实测 token 外推，104/45 = 2.311×）

| 配置 | dev 45 条实测 | locked 单次（估） | ×3 重复 | wall 单次（估） |
|---|---|---|---|---|
| `A2_B` | prompt 424515 / completion 28057 / $0.2783 | ≈$0.64 | ≈$1.9 | ≈51 s |
| `LG2_B` | prompt 490988 / completion 112298 / **$0.0000** | ≈$1.38※ | ≈$4.15 | ≈175 s |
| `B0_B` | prompt 26915 / completion 6768 / $0.0610 | ≈$0.14 | ≈$0.42 | ≈13 s |
| `B0N_B` | prompt 161490 / completion 40665 / $0.1890 | ≈$0.44 | ≈$1.31 | ≈409 s |
| **合计** | | | **≈$7.8（峰时）** | **每轮 ≈11 min，3 轮 ≈33 min** |

※ `LG2_B` 的 `cost_usd` 是 **0**——**LG 路径没有接计价**（`LG1_B` 同样是 0）。
上表用 token × 峰时价手工重算（input_miss 1.32 / input_hit 0.044 / output 3.96）。
**报告里必须注明这一点**：LG2 的 token 可用、成本需由 token 复算，不能直接引用 `cost_usd`。

**省钱时机**：DeepSeek 峰时 = UTC 01:00–04:00 与 06:00–10:00（周一至五，剔除中国法定节假日）
= **北京时间 09:00–12:00 与 14:00–18:00**，其余为闲时（**半价**）。
现在 09:20 正在峰时；**等到 12:00–14:00 或 18:00 之后再跑，费用约减半（≈$4）**。

挂机时间 33 分钟 × 价格系数，不影响你的额度（API 费用 ≠ MCode 额度）。

---

## 5. 跑完之后必须补进报告的 5 条

1. **副轨 locked 对照表**：A2 vs LG2 / B0 / B0N 的配对 bootstrap 差值 + 95% CI + 显著与否。
2. **与 A 轨的对照关系**：写成「两个模型家族上，自研与 LangGraph 同拓扑的差异分别为
   A 轨 +0.0109（CI 跨 0）、B 轨 X（CI …）」，**不把两轨数字混列成一张表**。
3. **副轨无噪声底** → 显著性判定不引用 A 轨噪声底。
4. **跨轨不可比**：A/B 两轨的采样口径不同（temperature 0.2 vs 0.0、max_tokens 512 vs 1024、
   thinking n/a vs disabled），**绝对分只能各自轨内横比**。
5. **LG2 token 口径**：A 轨历史 LG2 token 因「角色级 usage 三角累加」缺陷不可用，B 轨干净
   → **两轨 LG2 token 本身不可直接对比**。

另外必须更正 `results/s4b_NOTICE.md` 第 3 行那句
「本轮因 DeepSeek 凭证 401 未能完成运行」——**它已经与事实不符**：
实测 key 现在完全可用（`GET /models` 200、`chat/completions` 200、
`GET /user/balance` → `is_available: true`、余额 49.32 CNY），
且副轨 8 个 dev 配置全部跑完（LG2_B 也是 45/45）。
最可能的原因是**跑到一半余额耗尽**（DeepSeek 对余额不足返回 401/402），随后充值恢复。
→ 改成事实陈述（"中途因余额不足中断，充值后补跑完成"），不要留「未跑成」的表述。

---

## 6. 验收与门禁

- 12 个 run 全部有 `summary.json`，`n_failed_items=0`，`items/` 分片数 = 104。
- 副轨 locked 的分数产物落在 `results/s4b/`（与 dev 同目录约定）。
- `artifacts/eval/locked_access.log` 有 12 条 B 轨 allow 记录。
- 更新后的 `FROZEN_CONFIGS.json` 用 `python scripts/freeze_configs.py --check` 通过。
- **最后一次 advisor 审核**（本项目第 4 次门禁），带证据包：白名单 diff + 12 个 run 的
  summary 表 + bootstrap 结果 + 报告新增小节。
- 完成后提交，并把本次「冻结协议变更」写进提交信息与 `docs/门禁记录.md`。

---

## 7. 不要做的事

- 不要为了省事直接手改 `FROZEN_CONFIGS.json` 里的 `config_sha256`——必须重算。
- 不要先跑再补白名单。
- 不要让副轨碰 `task2_official_125`（用户只授权了 locked）。
- 不要把副轨数字混进主轨合规结论（主轨结论只取 A 轨）。
- 不要因为「副轨是可选增强」就把它写得像主结论一样重——它标注为「不作为竞赛提交」。
