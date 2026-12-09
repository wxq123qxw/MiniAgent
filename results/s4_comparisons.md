# S4 计划比较（配对 bootstrap；CI 跨 0 = 未观察到显著差异）

| comparison | eval_set | split | track | unit | n_items | a_mean | b_mean | abs_diff | ci95_diff | significant | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A2 vs B0 | eval_task1_testlike | locked | A | poem | 104 | 0.504763 | 0.543836 | -0.039073 | [-0.073251, -0.002318] | True | 观察到显著差异 |
| A2 vs B0 | task2_official_125 | None | A | item | 125 | 0.829333 | 0.650667 | 0.178667 | [0.096, 0.264] | True | 观察到显著差异 |
| A2 vs B0N | eval_task1_testlike | locked | A | poem | 104 | 0.504763 | 0.519831 | -0.015068 | [-0.048263, 0.0224] | False | 未观察到显著差异 |
| A2 vs LG2 | eval_task1_testlike | locked | A | poem | 104 | 0.504763 | 0.493836 | 0.010927 | [-0.002077, 0.023658] | False | 未观察到显著差异 |
| A3 vs A2 | eval_task1_testlike | locked | A | poem | 104 | 0.504971 | 0.504763 | 0.000208 | [-0.023215, 0.021893] | False | 未观察到显著差异 |
| B1 vs B0 | eval_task1_p1dev | None | A | poem | 31 | 0.587062 | 0.584807 | 0.002256 | [-0.040649, 0.049764] | False | 未观察到显著差异 |
| B1 vs B0 | eval_task1_testlike | dev | A | poem | 45 | 0.537061 | 0.536571 | 0.00049 | [-0.034086, 0.031978] | False | 未观察到显著差异 |
| B2 vs B0 | eval_task1_p1dev | None | A | poem | 31 | 0.474631 | 0.584807 | -0.110176 | [-0.177571, -0.035638] | True | 观察到显著差异 |
| B2 vs B0 | eval_task1_testlike | dev | A | poem | 45 | 0.465609 | 0.536571 | -0.070962 | [-0.132045, -0.007676] | True | 观察到显著差异 |
| B3 vs B2 | eval_task1_p1dev | None | A | poem | 31 | 0.475077 | 0.474631 | 0.000446 | [-0.003225, 0.004191] | False | 未观察到显著差异 |
| B3 vs B2 | eval_task1_testlike | dev | A | poem | 45 | 0.466427 | 0.465609 | 0.000818 | [-0.004993, 0.008114] | False | 未观察到显著差异 |
| A1 vs B0 | eval_task1_p1dev | None | A | poem | 31 | 0.518344 | 0.584807 | -0.066463 | [-0.148079, 0.0096] | False | 未观察到显著差异 |
| A1 vs B0 | eval_task1_testlike | dev | A | poem | 45 | 0.478682 | 0.536571 | -0.057889 | [-0.128974, 0.011498] | False | 未观察到显著差异 |
| LG1 vs A1 | eval_task1_p1dev | None | A | poem | 31 | 0.464196 | 0.518344 | -0.054147 | [-0.132848, 0.022653] | False | 未观察到显著差异 |
| LG1 vs A1 | eval_task1_testlike | dev | A | poem | 45 | 0.433769 | 0.478682 | -0.044913 | [-0.111212, 0.023458] | False | 未观察到显著差异 |
| A2 vs TRIV(all1) | task2_official_125 | None | A | item | 125 | 0.829333 | 0.856 | -0.026667 | [-0.117333, 0.061333] | False | 未观察到显著差异 |
| A2 vs TRIV(all0) | task2_official_125 | None | A | item | 125 | 0.829333 | 0.144 | 0.685333 | [0.597333, 0.776] | True | 观察到显著差异 |

## 披露与限制（独立审计要求）

### D1 不可计算的预注册次比较

下列**预注册**次比较本次**无法计算**（`compare()` 返回 None，被静默丢弃），在此显式列出而非静默：

- **本次没有不可计算的预注册次比较**：原「B1 vs B0 / B2 vs B0 / A1 vs B0」因 B0 缺 dev/p1dev 运行而无法配对，现已由 **off-manifest 补充运行**补齐（见 D9）；`compare()` 对全部计划比较均返回了结果。

### D2 未打分的 run（无 metrics/scores 产物）

下列 run 在 `results/` 里**没有分数产物**（`results/metrics_<run_id>.json` / `results/scores/<run_id>.json`）：

- `ABL_NO_VERIFIER_A_eval_task1_testlike_dev_s20261101`（ABL_NO_VERIFIER @ eval_task1_testlike:dev，seed 20261101）— 本次未产出分数：消融配置不在预注册 §6 的计划比较清单里，因此本轮没有任何配对比较会调用它打分（run 本身已跑完并有 items.jsonl 成本指标）。

- `ABL_MAX_CALLS_6_A_eval_task1_testlike_dev_s20261101`（ABL_MAX_CALLS_6 @ eval_task1_testlike:dev，seed 20261101）— 本次未产出分数：消融配置不在预注册 §6 的计划比较清单里，因此本轮没有任何配对比较会调用它打分（run 本身已跑完并有 items.jsonl 成本指标）。

- `TRIV_all0_A_eval_task2_dev100_all_s20261101`（TRIV @ eval_task2_dev100:None，seed 20261101）— 本次未产出分数：TRIV 只在 task2_official_125 上参与预注册比较（`A2 vs TRIV(all1/all0)`），dev100 / p1dev 的 TRIV 变体无对照方，未触发打分。

- `TRIV_all1_A_eval_task2_dev100_all_s20261101`（TRIV @ eval_task2_dev100:None，seed 20261101）— 本次未产出分数：TRIV 只在 task2_official_125 上参与预注册比较（`A2 vs TRIV(all1/all0)`），dev100 / p1dev 的 TRIV 变体无对照方，未触发打分。

- `TRIV_all0_A_eval_task2_p1dev_all_s20261101`（TRIV @ eval_task2_p1dev:None，seed 20261101）— 本次未产出分数：TRIV 只在 task2_official_125 上参与预注册比较（`A2 vs TRIV(all1/all0)`），dev100 / p1dev 的 TRIV 变体无对照方，未触发打分。

- `TRIV_all1_A_eval_task2_p1dev_all_s20261101`（TRIV @ eval_task2_p1dev:None，seed 20261101）— 本次未产出分数：TRIV 只在 task2_official_125 上参与预注册比较（`A2 vs TRIV(all1/all0)`），dev100 / p1dev 的 TRIV 变体无对照方，未触发打分。

- `ABL_TOOL_CHOICE_AUTO_FINAL_A_eval_task1_testlike_dev_s20261101`（ABL_TOOL_CHOICE_AUTO_FINAL @ eval_task1_testlike:dev，seed 20261101）— 本次未产出分数：消融配置不在预注册 §6 的计划比较清单里，因此本轮没有任何配对比较会调用它打分（run 本身已跑完并有 items.jsonl 成本指标）。

- `ABL_NO_RETRY_A_eval_task1_testlike_dev_s20261101`（ABL_NO_RETRY @ eval_task1_testlike:dev，seed 20261101）— 本次未产出分数：消融配置不在预注册 §6 的计划比较清单里，因此本轮没有任何配对比较会调用它打分（run 本身已跑完并有 items.jsonl 成本指标）。

### D3 p1dev 缺 clean-29 口径

**p1dev 只报了全 31 条，未给 clean-29**：方案 §3 要求任何用到 P1 few-shot 的配置在 p1dev 上同时给「全 31 条（标注 contaminated）」与「clean-29（剔除 idx 2/8）」，主结论用 clean-29。本次 S4 的 p1dev 比较（B1 vs B0@eval_task1_p1dev（n_items=31）、B2 vs B0@eval_task1_p1dev（n_items=31）、B3 vs B2@eval_task1_p1dev（n_items=31）、A1 vs B0@eval_task1_p1dev（n_items=31）、LG1 vs A1@eval_task1_p1dev（n_items=31））**全部是全 31 条口径，clean-29 口径本次未产出**；故 p1dev 上的任何结论都不能作为主结论（主结论只应取 locked / task2_official_125）。

### D4 效应量 vs 噪声底（方案 §9）

对每条**显著**比较，判定效应量 |abs_diff| 与对应 (eval_set, split) 噪声底的关系：

- **A2 vs B0** @ eval_task1_testlike:locked — |abs_diff|=0.039073，噪声底 mean_item_spread=0.015041 → **大于噪声底**

- **A2 vs B0** @ task2_official_125:None — |abs_diff|=0.178667，噪声底 mean_item_spread=0.016 → **大于噪声底**

- **B2 vs B0** @ eval_task1_p1dev:None — |abs_diff|=0.110176，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **B2 vs B0** @ eval_task1_testlike:dev — |abs_diff|=0.070962，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **A2 vs TRIV(all0)** @ task2_official_125:None — |abs_diff|=0.685333，噪声底 mean_item_spread=0.016 → **大于噪声底**

### D5 噪声底标注

- **task2_official_125** — task2_official_125 的 max_item_spread = 1.0（有条目跨 seed 完全翻转）→ 该评测集上的 item 级噪声底不能视为「小幅抖动」，跨 seed 结论受此限制。

### D6 漂移

漂移对照共 6 组，其中 **1 组显著**（seed 20261103 eval_task1_testlike:locked abs_diff=-0.001547 CI95=[-0.003102, -0.000185]）；最大漂移 0.024（量级对比见 drift_vs_main_effects）。

- 最大漂移 0.024 vs 主效应 A2 vs B0（eval_task1_testlike，abs_diff=-0.039073）→ 比值 0.6142

- 最大漂移 0.024 vs 主效应 A2 vs B0（task2_official_125，abs_diff=0.178667）→ 比值 0.1343

- 最大漂移 0.024 vs 主效应 B2 vs B0（eval_task1_p1dev，abs_diff=-0.110176）→ 比值 0.2178

- 最大漂移 0.024 vs 主效应 B2 vs B0（eval_task1_testlike，abs_diff=-0.070962）→ 比值 0.3382

- 最大漂移 0.024 vs 主效应 A2 vs TRIV(all0)（task2_official_125，abs_diff=0.685333）→ 比值 0.035

### D7 LG2 的成本口径不可用（§8.2 契约门禁不可裁定）

§8.2 契约门禁在 3 个 seed 上**未通过**（`passed=false`），且其 **token 判据受记账缺陷污染**（LG2 的 item 级 budget 记账把**角色级累计 usage**重复累加（三角累加）→ prompt/completion token 被放大；token/成本数字不可用。）→ **该门禁对本次 LG2 运行不可裁定**。（tool_calls 两侧口径不同：MiniAgent 只取每角色**最后一次**尝试，LG2 取 item 级累计（实测约 2.0 倍）→ tool_calls 列**不可比**。）`calls_equal=false` 则是**真实差异**（逐 item 轨迹分叉，总量 537 vs 547 接近），不受记账缺陷影响。

`A2 vs LG2` 的**分数**比较（+0.0109，CI95 [-0.0021, 0.0237]）**仅作参考，不构成拓扑受控的框架对照结论**：§8.2 的等价性前提在本次运行上未被证实。LG2 的 token / 成本数字**不可用**。

- 因此 `results/s4_process.csv` 中 **LG2 行的 prompt/completion token 列不可用**、**tool_calls 列不可比**（已在该文件里逐行标注）。

### D8 口径声明

**口径声明**：S4 的 item 分是**逐条（item 级）**计算的 BLEU 与 BERTScore F1 的均值组合（task1 的 `poem_item`），**不是** P1 的**语料级**聚合（`vendor/p1/src/score.py:379-381` 的 `Task1_score = (word_score + sent_score + emo_acc)/3`，其中 BLEU 走 `compute_bleu` 的 corpus_score）。因此 **S4 的数字不能与 §11.6 的 P1 锚点（0.5668 / 0.6175）直接比较**。

### D9 off-manifest 补充运行（不在冻结矩阵内）

下列 B0 运行属于 **off-manifest 补充运行**：**不在冻结矩阵 v1.1**（`configs/experiment_matrix.yaml`）的计划内，**也没有进入** `runs/s4/manifest.json`，目录位于 `runs/s4_extra/`。补充的**唯一目的**是让 dev / p1dev 上的 B0 对照可算，从而解开 D1 里「B1 vs B0 / B2 vs B0 / A1 vs B0」三项原本无法计算的预注册次比较；**不新增任何计划比较，不改动任何已算出的统计量，也不改变任何主结论**。**dev / p1dev 上的结论不是主结论**——主结论只取 locked（`eval_task1_testlike:locked`）与官方 125（`task2_official_125`）上的结果。



本次纳入的补充运行：

- `B0_A_eval_task1_testlike_dev_s20261101`（B0 @ eval_task1_testlike:dev，seed 20261101，unit=poem）— `E:\B\P2_MiniAgent\runs\s4_extra\B0_A_eval_task1_testlike_dev_s20261101`

- `B0_A_eval_task1_p1dev_all_s20261101`（B0 @ eval_task1_p1dev:None，seed 20261101，unit=poem）— `E:\B\P2_MiniAgent\runs\s4_extra\B0_A_eval_task1_p1dev_all_s20261101`
