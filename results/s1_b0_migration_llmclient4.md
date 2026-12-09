# P2 框架对照表（§9.4）

口径：语料级指标转调 vendor/p1 的 `score.py`（与 P1 逐字段一致）；item 级分数只用于阈值成功率与配对 bootstrap，**句级 BLEU 的均值 ≠ 语料级 BLEU**，两者不可互换。

| run_id | config_id | track | framework | task | eval_set | split | seed | n_items | format_success | pass_at_0.5 | pass_at_0.4 | pass_at_0.6 | strict_pass | task1_score | task2_score | flag_acc | flag_precision | flag_recall | flag_f1 | answer_bertscore | answers_compared | mean_llm_calls | mean_tool_calls | mean_tokens | mean_prompt_tokens | mean_completion_tokens | mean_cached_tokens | mean_cost_usd | latency_p50_ms | latency_p95_ms | tool_call_accuracy | degraded_rate | failure_modes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_A_task1_p1dev_llmclient | B0 | A | — | task1 | eval_task1_p1dev | all | — | 31 | 1.0000 | 0.8710 | 0.8710 | 0.6452 | 0.4516 | 0.5754 | — | — | — | — | — | — | — | 1.0323 | 0.0000 | 737.1600 | 630.9700 | 106.1900 | 0.0000 | 0.0000 | 8202.0000 | 10429.5000 | — | 0.0000 | {"ok": 31} |
| B0_A_task1_p1dev_llmclient2 | B0 | A | — | task1 | eval_task1_p1dev | all | — | 31 | 1.0000 | 0.8710 | 0.8710 | 0.6452 | 0.4194 | 0.5734 | — | — | — | — | — | — | — | 1.0323 | 0.0000 | 736.9400 | 630.9700 | 105.9700 | 0.0000 | 0.0000 | 8186.0000 | 10577.0000 | — | 0.0000 | {"ok": 31} |
| B0_A_task1_p1dev_llmclient3 | B0 | A | — | task1 | eval_task1_p1dev | all | — | 31 | 1.0000 | 0.8710 | 0.8710 | 0.6129 | 0.3871 | 0.5714 | — | — | — | — | — | — | — | 1.0323 | 0.0000 | 737.3500 | 630.9700 | 106.3900 | 0.0000 | 0.0000 | 8358.0000 | 10422.0000 | — | 0.0000 | {"ok": 31} |
| B0_A_task1_p1dev_llmclient4 | B0 | A | — | task1 | eval_task1_p1dev | all | — | 31 | 1.0000 | 0.8710 | 0.8710 | 0.6129 | 0.3871 | 0.5723 | — | — | — | — | — | — | — | 1.0323 | 0.0000 | 737.1900 | 630.9700 | 106.2300 | 0.0000 | 0.0000 | 8140.0000 | 10304.0000 | — | 0.0000 | {"ok": 31} |
