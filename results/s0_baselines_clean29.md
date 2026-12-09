# P2 框架对照表（§9.4）

口径：语料级指标转调 vendor/p1 的 `score.py`（与 P1 逐字段一致）；item 级分数只用于阈值成功率与配对 bootstrap，**句级 BLEU 的均值 ≠ 语料级 BLEU**，两者不可互换。

| run_id | config_id | track | framework | task | eval_set | split | seed | n_items | format_success | pass_at_0.5 | pass_at_0.4 | pass_at_0.6 | strict_pass | task1_score | task2_score | flag_acc | flag_precision | flag_recall | flag_f1 | answer_bertscore | answers_compared | mean_llm_calls | mean_tool_calls | mean_tokens | mean_prompt_tokens | mean_completion_tokens | mean_cached_tokens | mean_cost_usd | latency_p50_ms | latency_p95_ms | tool_call_accuracy | degraded_rate | failure_modes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_A_task1_p1dev | B0 | A | — | task1 | eval_task1_p1dev | all | — | 29 | 1.0000 | 0.8621 | 0.8621 | 0.6552 | 0.4483 | 0.5718 | — | — | — | — | — | — | — | 1.0323 | 0.0000 | 736.7700 | 630.9700 | 105.8100 | 0.0000 | 0.0000 | 8000.0000 | 10054.0000 | — | 0.0000 | {"ok": 31} |
| B1_A_task1_p1dev | B1 | A | — | task1 | eval_task1_p1dev | all | — | 29 | 1.0000 | 0.8966 | 0.8966 | 0.6207 | 0.3448 | 0.5787 | — | — | — | — | — | — | — | 1.0000 | 0.0000 | 4299.4800 | 4196.1000 | 103.3900 | 0.0000 | 0.0000 | 8155.0000 | 9727.0000 | — | 0.0000 | {"ok": 31} |
