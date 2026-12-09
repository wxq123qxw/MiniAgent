"""P2 MiniAgent：自研 Agent 运行时 + 多智能体编排 + 全链路可观测。

模块依赖方向（禁止反向）：
    types → trace → llm / tools / memory / graph → agents → runners
    eval 与 api 只依赖 types（eval 额外依赖 vendor/p1 的 P1 度量函数）

P2 只做运行时与编排；P3 的反思/自我改进**不在本项目范围**，只保留三个钩子：
错误回灌通道（tools.registry 的固定错误模板）、episodic 记录（trace + items.jsonl）、
graph.interrupt()。
"""

__version__ = "0.1.0"
