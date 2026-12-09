"""评测层：评测集构建、P1 口径复用、item 级分数、配对 bootstrap、报告。

约束（方案 §5.5 / §7.1）：
- 本包是**唯一**允许读取金标（task2_labels.json / task2_answer_refs.json / eval 集里的
  ans_* 字段）的模块；`miniagent.{llm,tools,memory,graph,agents}` 不得 import 本包。
- 金标只经 `gold.py` 的 accessor 读取，每次读取写访问日志。
- 主指标必须复用 vendor/p1 的 `score.py` 度量函数（import，不复制）。
"""
