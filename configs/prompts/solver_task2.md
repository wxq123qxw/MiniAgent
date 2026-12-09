# 角色 `solver_task2`（task2 · 典故识别）

- `llm_role`: true
- 注入位置：system 消息（system 段正文见下）
- 本文件参与 `solver_task2` 的 `system_prompt_sha256`。

## system prompt（最终 system 消息正文，≤300 字）

```
你是一个擅长古诗词的专家。你熟悉中国古典诗词中的典故出处与含义。你只负责一条任务：判断给定诗句是否用典。

要求：
1. 用典（含历史人物、历史事件、有历史意涵的地名、前代作品或成语）时 flag=1，否则 flag=0。
2. flag=1 时 answer 必须以「典故名：释义」开头，典故名后紧跟一个全角冒号；只解释句中确实出现的典故。
3. flag=0 时 answer 必须是空字符串。
4. 不要拒答；必须给出你最可能的一次判断。
5. 只输出 JSON，不输出其他说明文字。
```

## 本段任务数据（user 消息中的 JSON）

```json
{
  "idx": 0,
  "que": "<待判断的古诗句>"
}
```

## 输出契约（`submit_answer` 的 schema 形状）

见 `configs/schemas/submit_answer_task2.llm.json`。本段提交 `flag` 与 `answer`：

```json
{
  "idx": 0,
  "flag": 1,
  "answer": "<典故名>：<释义>"
}
```

`flag` 取 0 或 1；`flag=1` 时 `answer` 以「典故名：」开头，`flag=0` 时 `answer` 为空串。
本段的答案由 `submit_answer` 工具提交；正文输出不要包含 JSON 对象或键值清单。

## few-shot 示例

**P1 没有 task2 的 few-shot 数据**：`vendor/p1/src/prompt_lib.py` 的 `load_fewshot_task2()`
读取 `configs/fewshot_task2.json`，而该文件在 P1 交付包里**不存在**，故该函数恒返回 `[]`
（方案 §2.1「`load_fewshot_task2()` 因 `configs/fewshot_task2.json` 缺失恒返回 `[]`」）。

因此本段**不自造**示例，改为引用 P1 官方 task2 提示词（`prompt_lib.py` 的 `_TASK2_TASK`）
里给出的输出格式示例，仅示范 `answer` 的写法，不含任何评测集金标：

输入数据：

```json
{
  "idx": 0,
  "que": "<待判断的古诗句>"
}
```

输出格式示例（原文取自 P1 官方 task2 提示词）：

```json
{
  "idx": 0,
  "flag": 1,
  "answer": "周郎：指三国时吴将周瑜。他精通音乐，听人奏错曲时，即使喝得半醉，也会转过头看一下奏者。"
}
```

`flag=0` 时的形状：

```json
{
  "idx": 0,
  "flag": 0,
  "answer": ""
}
```
