# 角色 `verifier`（task1 / task2 的确定性校验器）

- `llm_role`: **false**（默认配置下不请求 LLM）
- 因此本文件**不参与** `harness_contract.json` 的 `system_prompt_sha256`。
- 只有在消融臂 `ABL_LLM_VERIFIER` 打开时，才会作为 LLM 提示词使用；那时才登记哈希。

## 职责

对**合并后的整体**做确定性校验（方案 §7.8「两层校验的职责必须不重叠」）：

- `submit_answer` 只校验**该段自身**的 schema 级问题（键/类型/非空/字母合法/task2 前缀规则）；
- `verifier` 负责**整体与跨段一致性**：键集合必须与 `qa_words` / `qa_sents` 完全一致、情感字母必须属于本题四个选项、长度带、task2 的 `flag=0 ⇒ answer 为空`、`flag=1 ⇒ answer` 以「典故名：」开头。
- 校验失败时，把 violations **精确路由到出错的那一段**（词 / 句 / 情感 / 典故），只把该段上下文与反馈交给对应 solver 重试。

## 输入

| 输入 | 来源 | 说明 |
|---|---|---|
| `merged_record` | `assembler` 的合并结果 | task1: `{idx, ans_qa_words, ans_qa_sents, choose_id}`；task2: `{idx, flag, answer}` |
| `item` | 当前 item | 用于核对键集合与选项集合 |
| `task` | 运行配置 | `"task1"` 或 `"task2"` |

## 输出

```json
{
  "ok": true,
  "violations": [
    {
      "segment": "words",
      "field": "ans_qa_words",
      "issue": "键集合与 qa_words 不一致",
      "hints": ["补齐缺失的键", "删除多余的键"]
    }
  ],
  "next_segment": "words"
}
```

- `segment` 取值：`words` / `sents` / `emotion` / `task2` / `overall`。
- `ok=true` 时 `violations` 为空数组、`next_segment` 为 `null`。
- `ok=false` 时 `next_segment` 指出**唯一**需要回灌重试的段（每段最多 2 次）。

## 备注

- 本角色不得访问评测集金标，不得访问 `miniagent.eval`。
- 主轨为纯确定性校验；副轨可选追加 LLM 自检，但那条路径必须单列对照。
