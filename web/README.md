# S5 · Trace 面板（只读）

FastAPI 后端 + React 18 / TS / Vite / Tailwind v3 前端。
**只读**读取 `runs/` 与 `results/`：不写盘、不重跑任何推理、不读金标、不依赖 GPU / 外网、不 import `miniagent`。

## 启动（单行）

```powershell
E:\B\P2_MiniAgent\.venv\Scripts\python.exe -m uvicorn trace_app:app --app-dir E:\B\P2_MiniAgent\web\backend --host 127.0.0.1 --port 8765
```

然后浏览器打开 <http://127.0.0.1:8765/>（后端直接托管 `web/dist`）。

前端首次构建（`web/dist` 被 `.gitignore` 忽略，不入库）：

```powershell
npm --prefix E:\B\P2_MiniAgent\web install; npm --prefix E:\B\P2_MiniAgent\web run build
```

开发模式（vite 5173，`/api` 代理到 8765）：

```powershell
npm --prefix E:\B\P2_MiniAgent\web run dev
```

自检（真实 HTTP 打后端，退出码非 0 = 有 FAIL）：

```powershell
E:\B\P2_MiniAgent\.venv\Scripts\python.exe E:\B\P2_MiniAgent\web\selfcheck.py http://127.0.0.1:8765
```

面板测试：

```powershell
$env:PYTHONPATH='E:\B\P2_MiniAgent\src'; E:\B\P2_MiniAgent\.venv\Scripts\python.exe -m pytest E:\B\P2_MiniAgent\tests\unit\test_panel_api.py -q
```

## 三个视图的数据来源（如实标注）

| 视图 | 数据来源 | 关键口径 |
|---|---|---|
| 执行树 | `items.jsonl` + `records/<idx>.json` + `results/metrics_*.json` 的 item 分；有 `spans.jsonl` 时自动切到真实 span 树 | **S4 的 47 个 run 全部没有 `spans.jsonl`**（`run_agent.py` 用 `NullTraceWriter`）→ 树只能到 item 级；LLM / 工具节点是 item 级**聚合计数** |
| 甘特 | 同上；有 span 时是真实墙钟时间轴 | 无 span 时横轴是**按 idx 顺序首尾相接的合成轴**（run 是并发跑的），并显示「item 耗时之和 / 墙钟」的隐含并发；`latency_ms=0` 的条目标灰并写「未记录」 |
| 成本瀑布 | `summary.json` + `items.jsonl`，按 run / item / 配置分解 | **按角色分解不可用**（磁盘上没有角色级记账）；LG2 的 token / 成本数字标为不可用并加删除线 |

## 已知限制在 UI 上的位置

- 页面顶部**常驻**「已知限制 N 条」条：10 条限制的标题全部常显，点「展开详情与原文」看详情、来源与 `results/s4_summary.json` 的原文声明。
- Run 卡片：LG2 的 token/成本不可用（红）、LG 延迟未记录、manifest `cached=true` 的 wall_seconds=0、非主结论口径（dev/p1dev）、item 分口径。
- 成本瀑布：LG2 行标「token 不可用」；跨框架时提示 tool_calls 不可比；角色级分解显示「不可用」。
- 甘特 / 执行树：顶部横幅说明数据来源与合成轴。
- Run 列表：LG2 徽标「token 不可用」、无 span 的 run 徽标「无 span」、未打分的 run 徽标「未打分」。

## 实跑证据（headless，审计 P1-1）

```powershell
node E:\B\P2_MiniAgent\web\shots.mjs
```

脚本自己起后端 → 用 playwright-core + 本机 Edge（headless，不下载浏览器二进制）→ 在 **1440×900** 与 **375×812**
两个视口各截 4 张（run 列表首屏 / 执行树 / 甘特 / 成本瀑布）→ 捕获 console error/warning 与 pageerror →
写 `web/screenshots/console.json`（每个视口的计数与消息）。退出码非 0 = 有 error / pageerror 或浏览器不可用。

当前产物：`web/screenshots/{runlist,tree,gantt,cost}-{1440,375}.png` + `console.json`
（实测 `total_errors=0`、`total_warnings=0`、浏览器 `channel:msedge`）。

## API（只读）

`GET /api/health` · `/api/runs` · `/api/runs/{id}/summary` · `/items` · `/items/{idx}` · `/tree?idx=` · `/spans` ·
`/spans/{span_id}/content` · `/gantt` · `/cost?top_n=` · `/api/compare?a=&b=&idx=` · `/api/limitations` · `/api/comparisons`

`GET /api/eval/{set}/gold` **固定 403**（面板不读 `artifacts/eval/`）。

口径细节（审计修复后）：

- item 分里的 `l1a_problems` / `l1b_problems`（P1 打分器会带出 locked 题干词/句）**在 API 层剔除**，只返回
  `l1a_problems_count` / `l1b_problems_count`。
- `/api/compare`：任一侧 `latency_recorded=false` → `latency_ms` 的 `delta=null` + `comparable=false`，并追加一条
  「延迟未记录，不做差」的 note。
- `/api/runs`：单个 run 的 `summary.json` / `config.json` / `metrics_*.json` 损坏时**不整表 500**，该 run 标记
  `corrupted=true` + `error`，且 `token_usable=false`；详情接口返回 404 + 「数据损坏」。
- `/api/runs/{id}/gantt`：延迟未记录时 `implied_concurrency=null`（不是 0.0）。

## 与方案的两处有意偏离

1. 后端在 `web/backend/`，不是 `src/miniagent/api/trace_app.py` —— 本轮写入范围限定 `web/`（+ 面板测试），不改 `src/miniagent/`。
2. 金标端点不实现（固定 403），而不是「默认关闭 + 环境变量开启」：开启它就要读 `artifacts/eval/` 并写访问日志，与本轮只读约束冲突。

## 本轮略过

- 导出、失败高亮的独立筛选器（Item 表已有「只看异常」）、双 run 的 overlay 图形对比（只做了 item 级指标对比 + 预测记录并排）。
- `framer-motion`（未装；面板无动画需求）。
- 375px 宽只做了响应式布局（`flex-col lg:flex-row`、表格 `overflow-x-auto`）—— **已用 headless 在 375×812 实跑验证**（见「实跑证据」）。

## 目录

```
web/
  backend/{dataload.py,views.py,limitations.py,trace_app.py}   只读数据层 + 视图 + FastAPI
  src/                                                          React 前端
  selfcheck.py                                                  真实 HTTP 自检
  shots.mjs                                                     headless 截图 + console 捕获
  screenshots/                                                  实跑证据（8 张 PNG + console.json）
  dist/                                                         构建产物（gitignore）
```
