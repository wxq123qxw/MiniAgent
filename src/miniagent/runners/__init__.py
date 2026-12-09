"""运行器层：把评测集、后端、编排组装成一次可复现的 run。

run 目录约定（方案 §7.10 / §11.4，评测器依赖）：
    runs/<run_id>/config.json       解析后的运行配置（含 config_sha256）
    runs/<run_id>/predictions.json  P1 容器格式：{"task1":[...], "task2":[...]}
    runs/<run_id>/items.jsonl       每行一个 item 的过程指标
    runs/<run_id>/summary.json      run 级汇总
    runs/<run_id>/spans.jsonl       （S1 起）trace span 树
    runs/<run_id>/content/          （S1 起）prompt/response 全文 sidecar
"""
