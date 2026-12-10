"""面板必须如实显示的已知限制（根会话指令 + docs/门禁记录.md §S4）。

原则：**不能藏**。每条都带来源，UI 上常驻显示；与某个 run / 某个视图相关的，
再在对应位置重复标注（见 `applies_to`）。
"""
from __future__ import annotations

from typing import Any

__all__ = ["KNOWN_LIMITATIONS", "build_limitations"]

#: 静态清单（措辞与 docs/门禁记录.md §S4 一致，不做粉饰）
KNOWN_LIMITATIONS: list[dict[str, Any]] = [
    {
        "id": "lg2_token_cost_unusable",
        "severity": "blocker",
        "title": "LG2 的 token / 成本数字不可用",
        "detail": (
            "results/metrics_LG2_*.json 是记账缺陷修复**之前**的旧口径（lg2.py 曾把角色级累计 usage "
            "重复累加进 item 级 budget → 三角累加）。契约门禁（§8.2）在 3 个 seed 上未通过，"
            "且**对本次 LG2 运行不可裁定**；A2 vs LG2 的分数比较仅作参考。"
        ),
        "source": "docs/门禁记录.md §S4「门禁结论措辞」；results/s4_summary.json:lg2_contract_disclosure",
        "applies_to": ["run:LG2", "view:cost", "view:compare"],
    },
    {
        "id": "tool_calls_not_comparable",
        "severity": "warn",
        "title": "tool_calls 列两侧口径不可比",
        "detail": (
            "MiniAgent 只取每角色**最后一次**尝试，LG2 取 item 级累计（实测约 2 倍）。"
            "跨框架比较 tool_calls（以及基于它的比率）没有意义。"
        ),
        "source": "docs/门禁记录.md §S4；results/s4_summary.json:lg2_contract_disclosure.tool_calls_column_comparable=false",
        "applies_to": ["run:LG1", "run:LG2", "view:cost", "view:compare"],
    },
    {
        "id": "item_score_caliber",
        "severity": "warn",
        "title": "S4 的 item 分不是 P1 官方语料级口径",
        "detail": (
            "S4 的 item 分是逐条（item 级）BLEU / BERTScore F1 的均值组合，"
            "**不能**与 P1 锚点（0.5668 / 0.6175）直接比较。"
        ),
        "source": "results/s4_summary.json:caliber_statement；docs/门禁记录.md §S4 已知限制 5",
        "applies_to": ["view:summary", "view:items", "view:compare"],
    },
    {
        "id": "main_conclusion_scope",
        "severity": "warn",
        "title": "主结论只在 locked / 官方 125 上",
        "detail": (
            "dev / p1dev 的比较**不是主结论**；p1dev 还缺 clean-29 口径"
            "（用到 P1 few-shot 范例的配置在 p1dev 上必须同时给全 31 条与 clean-29，本次未产出 clean-29）。"
        ),
        "source": "docs/门禁记录.md §S4「新增比较的结论」；results/s4_summary.json:p1dev_clean29_missing",
        "applies_to": ["run:dev", "run:p1dev", "view:summary", "view:compare"],
    },
    {
        "id": "manifest_cached_wall_seconds",
        "severity": "info",
        "title": "manifest 里 cached=true 的条目 wall_seconds 记 0",
        "detail": "真实耗时在各 run 自己的 summary.json 里（面板的 run 卡片用的是 summary.json）。",
        "source": "docs/门禁记录.md §S4 已知限制 3；runs/s4/manifest.json",
        "applies_to": ["view:summary"],
    },
    {
        "id": "locked_access_log_actor_test",
        "severity": "info",
        "title": "locked_access.log 里有 actor=test 的守卫自测行",
        "detail": (
            "日志里 `actor=test` 的行是守卫自测夹具，不是真实评测访问。"
            "该日志会被各阶段的测试与运行持续追加，**行数会变**，因此此处不写死具体数字；"
            "以 `artifacts/eval/locked_access.log` 的当前内容为准。"
        ),
        "source": "artifacts/eval/locked_access.log（面板不读该文件，此处只做定性披露）",
        "applies_to": ["view:summary"],
    },
    {
        "id": "no_spans_on_disk",
        "severity": "blocker",
        "title": "S4 / s4a / s4b 的 run 没有 spans.jsonl（无角色级 / 单次调用级明细）",
        "detail": (
            "S4 运行使用 NullTraceWriter（src/miniagent/runners/run_agent.py），磁盘上只有 run / item 级聚合指标。"
            "**实测**：S4 的 47 个 run 全部 `spans_available=false`；`runs/s4a`（A 轨消融）与 "
            "`runs/s4b`（副轨 B）里的 run 同样**没有** span（它们是在真实 TraceWriter 接线**之前**跑的）。"
            "因此这些 run 的执行树与甘特**只能到 item 级**；角色"
            "（solver_words / solver_sents / solver_emotion）与单次 LLM / 工具调用的起止时间、token 明细"
            "**未落盘，本面板无法展示**。"
            "**已变化**：阶段 4 把真实 TraceWriter 接进 run_agent 之后，`runs/s5_demo/` 下的 1 个 demo run "
            "**带真实 span**（115 个 span、树最大深度 4、content sidecar 54 个文件）——"
            "span 通道（spans.jsonl + content sidecar）**已在真实 run 上验证**，不再只是合成夹具。"
            "但这只覆盖 demo run，S4 / s4a / s4b 的绝大多数 run 仍无 span。"
            "**不得**把甘特当时间分布证据（对无 span 的 run，横轴是按 idx 首尾相接的合成轴），"
            "**不得**把成本瀑布当按角色 / 按轮次的成本证据。"
        ),
        "source": "src/miniagent/runners/run_agent.py（NullTraceWriter）；runs/s4、runs/s4a、runs/s4b 无 spans.jsonl；runs/s5_demo 有",
        "applies_to": ["view:tree", "view:gantt", "view:cost"],
    },
    {
        "id": "role_breakdown_unavailable",
        "severity": "warn",
        "title": "成本无法按角色分解",
        "detail": "磁盘上没有角色级 token / 调用记账；成本瀑布只能按 run / item / 配置分解。",
        "source": "runs/**/items.jsonl 字段集（无角色字段）",
        "applies_to": ["view:cost"],
    },
    {
        "id": "langgraph_latency_not_recorded",
        "severity": "warn",
        "title": "LG1 / LG2 的延迟记 0（未测量）",
        "detail": "LangGraph 侧 item 的 latency_ms 与 summary 的 P50/P95 均为 0，不能与 MiniAgent 的延迟比较。",
        "source": "runs/s4/LG*_*/items.jsonl、summary.json",
        "applies_to": ["run:LG1", "run:LG2", "view:gantt", "view:summary"],
    },
    {
        "id": "gold_not_exposed",
        "severity": "info",
        "title": "面板不读 artifacts/eval，但 item 明细里的题干词/句来自 run 产物",
        "detail": (
            "面板完全不读 `artifacts/eval/`（避免绕过 locked 守卫与访问日志）；方案 §12 的 "
            "`GET /api/eval/{set}/gold` 在本实现里固定返回 403。"
            "**但 item 明细里的题干词/句来自 run 产物**：预测记录 `records/<idx>.json` 的键就是题干词/句"
            "（模型输出，不是金标）；item 分里的 `l1a_problems` / `l1b_problems` 文本"
            "（P1 打分器形如「缺少词条: {w}」「缺少句条: {s}」）**已在 API 层剔除，只保留 "
            "`l1a_problems_count` / `l1b_problems_count` 计数**。"
        ),
        "source": "web/backend/dataload.py 模块 docstring；web/backend/trace_app.py",
        "applies_to": ["view:items"],
    },
]


def build_limitations(store: Any) -> dict[str, Any]:
    """静态清单 + 从 `results/s4_summary.json` 取的原文声明（原文优先，不改写）。"""
    s4 = store.s4_summary()
    lg2 = s4.get("lg2_contract_disclosure") or {}
    statements = [
        {
            "id": "s4.lg2_contract",
            "title": "§8.2 契约门禁（原样引用）",
            "text": lg2.get("statement", ""),
        },
        {
            "id": "s4.a2_vs_lg2",
            "title": "A2 vs LG2 分数比较（原样引用）",
            "text": lg2.get("a2_vs_lg2_score_comparison_note", ""),
        },
        {
            "id": "s4.caliber",
            "title": "item 分口径（原样引用）",
            "text": s4.get("caliber_statement", ""),
        },
        {
            "id": "s4.p1dev_clean29",
            "title": "p1dev 缺 clean-29（原样引用）",
            "text": (s4.get("p1dev_clean29_missing") or {}).get("statement", ""),
        },
        {
            "id": "s4.drift",
            "title": "漂移对照（原样引用）",
            "text": (s4.get("drift_disclosure") or {}).get("statement", ""),
        },
    ]
    statements = [s for s in statements if s["text"]]
    return {
        "limitations": KNOWN_LIMITATIONS,
        "statements": statements,
        "s4_flags": {
            "n_entries": s4.get("n_entries"),
            "n_comparisons": s4.get("n_comparisons"),
            "n_significant": s4.get("n_significant"),
            "contract_all_passed": s4.get("contract_all_passed"),
            "lg2_cost_numbers_usable": lg2.get("lg2_cost_numbers_usable"),
            "lg2_token_columns_usable": lg2.get("lg2_token_columns_usable"),
            "tool_calls_column_comparable": lg2.get("tool_calls_column_comparable"),
            "unscored_runs": [r.get("run_id") for r in (s4.get("unscored_runs") or [])],
        },
    }
