# 副轨 B（DeepSeek）dev 子集 — 产物声明 / NOTICE

> **状态（2026-12-10）：本轮因 DeepSeek 凭证 401 未能完成运行。**
> 下述声明适用于本目录及 `runs/s4b/` 下**将来产出**的全部副轨 B 产物。

## 1. 副轨定义与合规标注

- 本目录（`results/s4b_*`）与 `runs/s4b/` 下的**全部产物均为副轨 B（闭源 DeepSeek）产物**。
- DeepSeek 属**闭源商业模型**，**所有副轨 B 产物一律标注「不作为竞赛提交」**；
  副轨 B 的任何数字**不得**用于竞赛提交、不得进入主轨合规结论、不得与开源主轨 Qwen2.5-7B
  的可提交产物混列。
- 主轨合规结论**只取 A 轨**（开源 Qwen2.5-7B-Instruct，≤10B，无查询时检索，无向量库）。

## 2. 口径声明

- 本子集只跑 `eval_task1_testlike` 的 **dev split（45 条）**，属于**dev 口径**，
  **不是 S4 主结论**。S4 主结论只取 `eval_task1_testlike:locked` 与 `task2_official_125`，
  这两处本轮**未跑、也不允许跑**（预注册冻结协议）。
- **不得与 A 轨数字混比**：副轨 B 的模型、采样口径（temperature=0.0、max_tokens=1024、
  thinking=disabled）与 A 轨（temperature=0.2、本地 vLLM）不同，A/B 两轨的分数、成本、
  token 只能各自内部横比（同一轨内不同配置的对比），**不得跨轨比较绝对值**。

## 3. 无 seed 方差 / 无噪声底

- 副轨 B **不向 API 传 seed**（DeepSeek API 无 seed 参数；`configs/tracks.yaml` 的
  `sampling.seed: none`，`configs/harness_contract.json` 的 `sampling.trackB.seed: none`）。
- 因此副轨 B **没有 seed 方差，也就没有噪声底**：`s4_report.py` 的噪声底用 B0 的多 seed
  跨 seed 极差估计，副轨 B 只有单次运行 → **本子集不产出噪声底**，
  任何显著性判定都**不得**引用 A 轨的噪声底数值。
- manifest 里的 `seed=20261101` 仅为**运行标识与 manifest 字段一致性**而保留，
  **不代表**实际采样种子。

## 4. LG2 token 口径（副轨 B 为干净口径）

- 副轨 B 的 LG2 运行在 `src/lgbaseline/lg2.py` **记账修复之后**的代码上，
  其 prompt / completion / cached token 与成本为**干净口径（可用）**。
- 与之相对，A 轨的历史 LG2 token 因修复前的**角色级累计 usage 重复累加（三角累加）**缺陷
  而被放大 → **A 轨历史 LG2 的 token / 成本数字不可用**。
- 因此 A 轨与 B 轨的 LG2 token 数字**本身就不可直接对比**（一个是修复后、一个是修复前口径）。
- MiniAgent 与 LG2 的 `tool_calls` 统计口径仍**不同**（MiniAgent 取每角色最后一次尝试，
  LG2 取 item 级累计）→ `tool_calls` 列**不可比**（该口径差异与记账缺陷无关）。

## 5. 契约门禁

- `A2 vs LG2` 的 §8.2 契约门禁在副轨 B 上的结果**只作参考**：门禁判定值
  （`passed` / `calls_equal` / `token_ratio`）按实跑如实记录，
  但 `calls_equal=false` 属真实轨迹分叉，而框架等价性前提须由该门禁自身证实，
  不得直接推出框架层面的结论。

## 6. 费用口径

- 费用按 `configs/tracks.yaml` 的 `price.models.deepseek-v4-pro` 估算
  （USD / 1M tokens：input_miss=1.32、input_hit=0.044、output=3.96），
  **默认按峰时价保守计价**，并以各 run `summary.json` 的实际
  prompt / completion / cached tokens 复算。

## 7. 冻结协议

- 本副轨 B 子集**不涉及** `eval_task1_testlike:locked` 与 `task2_official_125`，
  `artifacts/eval/FROZEN_CONFIGS.json` 白名单**不含任何 B 轨条目**，
  `artifacts/eval/locked_access.log` 中**不得**出现 B 轨 allow 行。
