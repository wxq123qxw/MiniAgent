# 角色 `planner`（task1 / task2 的确定性编排器）

- `llm_role`: **false**（默认配置下不请求 LLM）
- 因此本文件**不参与** `harness_contract.json` 的 `system_prompt_sha256`
  （该表只登记真正发 LLM 的四个 solver 角色）。
- 只有在消融臂 `ABL_LLM_ROUTER` 打开时，才会作为 LLM 提示词使用；那时才登记哈希。

## 职责

按方案 §7.8 的拓扑**确定性地**决定「下一步交给哪个角色」，不解析模型自由文本、不调 LLM：

- task1：`START → planner → solver_words → solver_sents → solver_emotion → assembler → verifier → (router) → {solver_words|solver_sents|solver_emotion（回灌重试，≤2 次/段）| END}`
- task2：`START → planner → solver_task2 → verifier → (router) → solver_task2（≤2）| END`

## 输入

| 输入 | 来源 | 说明 |
|---|---|---|
| `idx` | 当前 item | 题目编号，原样透传 |
| `task` | 运行配置 | `"task1"` 或 `"task2"`，决定拓扑 |
| `segments_done` | 编排层状态 | 已完成的段（`words` / `sents` / `emotion` / `task2`） |
| `retry_count` | 编排层状态 | 每段已回灌重试次数，上限 2 |
| `violations` | verifier 的确定性校验结果 | 精确指出哪一段出错（词/句/情感/典故） |

## 输出

`next_role`: `"solver_words" | "solver_sents" | "solver_emotion" | "solver_task2" | "assembler" | "verifier" | "END"`

规则（纯代码，不调 LLM）：

1. 段未完成 → 交给对应的 solver。
2. 三段（task1）完成 → 交给 `assembler`（纯代码合并）。
3. `assembler` 完成 → 交给 `verifier`（确定性校验）。
4. `verifier` 报某段违规且该段重试次数 < 2 → 回灌该段对应的 solver（**只回灌出错的那一段**）。
5. `verifier` 通过或重试次数用尽 → 结束（`END`）。

## 备注

- 本角色不得访问评测集金标，不得访问 `miniagent.eval`。
- 路由函数必须对 `path_map` 的全部取值有定义（方案 §7.8「router 必须对 path_map 全覆盖」）。
