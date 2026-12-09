# P2 框架对照表（§9.4）

口径：语料级指标转调 vendor/p1 的 `score.py`（与 P1 逐字段一致）；item 级分数只用于阈值成功率与配对 bootstrap，**句级 BLEU 的均值 ≠ 语料级 BLEU**，两者不可互换。

| run_id | config_id | track | framework | task | eval_set | split | seed | n_items | format_success | pass_at_0.5 | pass_at_0.4 | pass_at_0.6 | strict_pass | task1_score | task2_score | flag_acc | flag_precision | flag_recall | flag_f1 | answer_bertscore | answers_compared | mean_llm_calls | mean_tool_calls | mean_tokens | mean_prompt_tokens | mean_completion_tokens | mean_cached_tokens | mean_cost_usd | latency_p50_ms | latency_p95_ms | tool_call_accuracy | degraded_rate | failure_modes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0none_A_task1_p1dev | B0 | A | — | task1 | eval_task1_p1dev | all | — | 31 | 0.9677 | 0.8387 | 0.8387 | 0.6129 | 0.3871 | 0.5705 | — | — | — | — | — | — | — | 1.0000 | 0.0000 | 734.4200 | 628.1000 | 106.3200 | 0.0000 | 0.0000 | 8187.0000 | 10664.0000 | — | 0.0000 | {"ok": 31} |
