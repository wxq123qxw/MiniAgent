# S4 计划比较（配对 bootstrap；CI 跨 0 = 未观察到显著差异）

| comparison | eval_set | split | track | unit | n_items | a_mean | b_mean | abs_diff | ci95_diff | significant | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A2 vs B0 | eval_task1_testlike | dev | B | poem | 45 | 0.495614 | 0.512123 | -0.016509 | [-0.052224, 0.016198] | False | 未观察到显著差异 |
| A2 vs B0N | eval_task1_testlike | dev | B | poem | 45 | 0.495614 | 0.525764 | -0.03015 | [-0.065055, 0.001637] | False | 未观察到显著差异 |
| A2 vs LG2 | eval_task1_testlike | dev | B | poem | 45 | 0.495614 | 0.519515 | -0.023901 | [-0.060554, 0.00667] | False | 未观察到显著差异 |
| B1 vs B0 | eval_task1_testlike | dev | B | poem | 45 | 0.588453 | 0.512123 | 0.07633 | [0.046846, 0.11148] | True | 观察到显著差异 |
| B2 vs B0 | eval_task1_testlike | dev | B | poem | 45 | 0.537355 | 0.512123 | 0.025232 | [0.000731, 0.055245] | True | 观察到显著差异 |
| B3 vs B2 | eval_task1_testlike | dev | B | poem | 45 | 0.527588 | 0.537355 | -0.009768 | [-0.026504, 0.000506] | False | 未观察到显著差异 |
| A1 vs B0 | eval_task1_testlike | dev | B | poem | 45 | 0.407464 | 0.512123 | -0.104659 | [-0.191406, -0.017449] | True | 观察到显著差异 |
| LG1 vs A1 | eval_task1_testlike | dev | B | poem | 45 | 0.528095 | 0.407464 | 0.120631 | [0.04202, 0.201336] | True | 观察到显著差异 |
| ABL_THINKING_HIGH vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.534906 | 0.495614 | 0.039292 | [0.004575, 0.079077] | True | 观察到显著差异 |
| ABL_FLASH vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.510889 | 0.495614 | 0.015276 | [-0.019823, 0.053875] | False | 未观察到显著差异 |
| ABL_STRICT_TOOLS vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.515267 | 0.495614 | 0.019653 | [-0.005081, 0.052287] | False | 未观察到显著差异 |
| ABL_LLM_ROUTER vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.503908 | 0.495614 | 0.008295 | [-0.004341, 0.030207] | False | 未观察到显著差异 |
| ABL_LLM_VERIFIER vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.514725 | 0.495614 | 0.019111 | [0.000975, 0.046916] | True | 观察到显著差异 |
| ABL_RETRIEVAL_ON vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.513593 | 0.495614 | 0.01798 | [-0.011489, 0.051693] | False | 未观察到显著差异 |
| ABL_LEXICON_LOOKUP vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.504761 | 0.495614 | 0.009147 | [-0.025075, 0.047652] | False | 未观察到显著差异 |
| ABL_ALLUSION_HINTS_TOOL vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.497894 | 0.495614 | 0.002281 | [-0.022159, 0.030491] | False | 未观察到显著差异 |
| ABL_EXPERIENCE_MEMORY vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.511187 | 0.495614 | 0.015574 | [-0.005197, 0.045936] | False | 未观察到显著差异 |
| ABL_NO_TOOL_ERROR_FEEDBACK vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.522413 | 0.495614 | 0.026799 | [0.002801, 0.057951] | True | 观察到显著差异 |
| ABL_NO_CONTEXT_COMPRESSION vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.508448 | 0.495614 | 0.012834 | [-0.007492, 0.042208] | False | 未观察到显著差异 |
| ABL_NO_NOTES vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.51268 | 0.495614 | 0.017067 | [-0.001712, 0.04608] | False | 未观察到显著差异 |
| ABL_TOOL_CHOICE_REQUIRED vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.504568 | 0.495614 | 0.008955 | [-0.015296, 0.037838] | False | 未观察到显著差异 |
| ABL_MAX_CALLS_20 vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.529531 | 0.495614 | 0.033917 | [0.006991, 0.067496] | True | 观察到显著差异 |
| ABL_THINKING_LOW vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.533411 | 0.495614 | 0.037797 | [-0.001844, 0.080874] | False | 未观察到显著差异 |
| ABL_THINKING_MAX vs A2 | eval_task1_testlike | dev | B | poem | 45 | 0.474562 | 0.495614 | -0.021051 | [-0.071197, 0.02908] | False | 未观察到显著差异 |

## 披露与限制（独立审计要求）

### D1 不可计算的预注册次比较

下列**预注册**次比较本次**无法计算**（`compare()` 返回 None，被静默丢弃），在此显式列出而非静默：

- **A3 vs A2** — A3 只跑在 （无）；A2 只跑在 eval_task1_testlike:dev；两侧无共同 (eval_set, split)，compare() 返回 None。

- **A2 vs TRIV(all1)** — A2 只跑在 eval_task1_testlike:dev；TRIV 只跑在 （无）；两侧无共同 (eval_set, split)，compare() 返回 None。

- **A2 vs TRIV(all0)** — A2 只跑在 eval_task1_testlike:dev；TRIV 只跑在 （无）；两侧无共同 (eval_set, split)，compare() 返回 None。

### D2 未打分的 run（无 metrics/scores 产物）

下列 run 在 `results/` 里**没有分数产物**（`results/metrics_<run_id>.json` / `results/scores/<run_id>.json`）：

### D3 p1dev 缺 clean-29 口径

**p1dev 只报了全 31 条，未给 clean-29**：方案 §3 要求任何用到 P1 few-shot 的配置在 p1dev 上同时给「全 31 条（标注 contaminated）」与「clean-29（剔除 idx 2/8）」，主结论用 clean-29。本次 S4 的 p1dev 比较（）**全部是全 31 条口径，clean-29 口径本次未产出**；故 p1dev 上的任何结论都不能作为主结论（主结论只应取 locked / task2_official_125）。

### D4 效应量 vs 噪声底（方案 §9）

对每条**显著**比较，判定效应量 |abs_diff| 与对应 (eval_set, split) 噪声底的关系：

- **B1 vs B0** @ eval_task1_testlike:dev — |abs_diff|=0.076330，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **B2 vs B0** @ eval_task1_testlike:dev — |abs_diff|=0.025232，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **A1 vs B0** @ eval_task1_testlike:dev — |abs_diff|=0.104659，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **LG1 vs A1** @ eval_task1_testlike:dev — |abs_diff|=0.120631，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **ABL_THINKING_HIGH vs A2** @ eval_task1_testlike:dev — |abs_diff|=0.039292，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **ABL_LLM_VERIFIER vs A2** @ eval_task1_testlike:dev — |abs_diff|=0.019111，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **ABL_NO_TOOL_ERROR_FEEDBACK vs A2** @ eval_task1_testlike:dev — |abs_diff|=0.026799，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

- **ABL_MAX_CALLS_20 vs A2** @ eval_task1_testlike:dev — |abs_diff|=0.033917，噪声底 mean_item_spread=（无） → **无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定**

### D5 噪声底标注

- 本次无 max_item_spread ≥ 1.0 的评测集。

### D6 漂移

漂移对照共 0 组，其中 **0 组显著**（量级对比见 drift_vs_main_effects）。

- 最大漂移 None vs 主效应 B1 vs B0（eval_task1_testlike，abs_diff=0.07633）→ 比值 None

- 最大漂移 None vs 主效应 B2 vs B0（eval_task1_testlike，abs_diff=0.025232）→ 比值 None

- 最大漂移 None vs 主效应 A1 vs B0（eval_task1_testlike，abs_diff=-0.104659）→ 比值 None

- 最大漂移 None vs 主效应 LG1 vs A1（eval_task1_testlike，abs_diff=0.120631）→ 比值 None

- 最大漂移 None vs 主效应 ABL_THINKING_HIGH vs A2（eval_task1_testlike，abs_diff=0.039292）→ 比值 None

- 最大漂移 None vs 主效应 ABL_LLM_VERIFIER vs A2（eval_task1_testlike，abs_diff=0.019111）→ 比值 None

- 最大漂移 None vs 主效应 ABL_NO_TOOL_ERROR_FEEDBACK vs A2（eval_task1_testlike，abs_diff=0.026799）→ 比值 None

- 最大漂移 None vs 主效应 ABL_MAX_CALLS_20 vs A2（eval_task1_testlike，abs_diff=0.033917）→ 比值 None

### D7 LG2 的成本口径不可用（§8.2 契约门禁不可裁定）

§8.2 契约门禁在 3 个 seed 上**未通过**（`passed=false`），且其 **token 判据受记账缺陷污染**（LG2 的 item 级 budget 记账把**角色级累计 usage**重复累加（三角累加）→ prompt/completion token 被放大；token/成本数字不可用。）→ **该门禁对本次 LG2 运行不可裁定**。（tool_calls 两侧口径不同：MiniAgent 只取每角色**最后一次**尝试，LG2 取 item 级累计（实测约 2.0 倍）→ tool_calls 列**不可比**。）`calls_equal=false` 则是**真实差异**（逐 item 轨迹分叉，总量 537 vs 547 接近），不受记账缺陷影响。

`A2 vs LG2` 的**分数**比较（-0.0239，CI95 [-0.0606, 0.0067]）**仅作参考，不构成拓扑受控的框架对照结论**：§8.2 的等价性前提在本次运行上未被证实。LG2 的 token / 成本数字**不可用**。

- 因此 `results/s4_process.csv` 中 **LG2 行的 prompt/completion token 列不可用**、**tool_calls 列不可比**（已在该文件里逐行标注）。

### D8 口径声明

**口径声明**：S4 的 item 分是**逐条（item 级）**计算的 BLEU 与 BERTScore F1 的均值组合（task1 的 `poem_item`），**不是** P1 的**语料级**聚合（`vendor/p1/src/score.py:379-381` 的 `Task1_score = (word_score + sent_score + emo_acc)/3`，其中 BLEU 走 `compute_bleu` 的 corpus_score）。因此 **S4 的数字不能与 §11.6 的 P1 锚点（0.5668 / 0.6175）直接比较**。

### D9 off-manifest 补充运行（不在冻结矩阵内）

下列 B0 运行属于 **off-manifest 补充运行**：**不在冻结矩阵 v1.1**（`configs/experiment_matrix.yaml`）的计划内，**也没有进入** `runs/s4/manifest.json`，目录位于 `runs/s4_extra/`。补充的**唯一目的**是让 dev / p1dev 上的 B0 对照可算，从而解开 D1 里「B1 vs B0 / B2 vs B0 / A1 vs B0」三项原本无法计算的预注册次比较；**不新增任何计划比较，不改动任何已算出的统计量，也不改变任何主结论**。**dev / p1dev 上的结论不是主结论**——主结论只取 locked（`eval_task1_testlike:locked`）与官方 125（`task2_official_125`）上的结果。



- 本次未使用任何 off-manifest 补充运行。
