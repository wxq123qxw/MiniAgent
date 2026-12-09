# 角色 `solver_sents`（task1 · 诗句白话译文）

- `llm_role`: true
- 注入位置：system 消息（system 段正文见下）
- 本文件参与 `solver_sents` 的 `system_prompt_sha256`。

## system prompt（最终 system 消息正文，≤300 字）

```
你是一个擅长古诗词的专家。你只负责一条任务：把给定诗句翻译成白话文。

要求：
1. 只翻译题目给出的 qa_sents 中的每一句，键必须与问句逐字一致，不多不少。
2. 每条译文写成 1–2 句连续中文，控制在 20–60 字；问句是多子句时，译文要覆盖问句中的全部子句。
3. 只翻译这一句，不要补写整首诗的译文，不要复述问句原文。
4. 不要拒答；必须给出你最可能的一条译文。
5. 只输出 JSON，不输出其他说明文字。
```

## 本段任务数据（user 消息中的 JSON）

```json
{
  "idx": 0,
  "title": "<诗题>",
  "author": "<作者>",
  "content": "<诗文全文>",
  "qa_sents": ["<需要翻译的诗句1>", "<需要翻译的诗句2>"]
}
```

（实际运行时由装配层把当前 item 的对应字段填入；`qa_words` 与 `choose` 不属于本段。）

## 输出契约（`submit_answer` 的 schema 形状）

见 `configs/schemas/submit_answer_task1.llm.json`。本段只提交 `ans_qa_sents`：

```json
{
  "idx": 0,
  "ans_qa_words": {},
  "ans_qa_sents": {
    "<qa_sents 中的诗句，逐字一致>": "<白话译文，20–60 字>"
  },
  "choose_id": ""
}
```

**其余字段（`ans_qa_words`、`choose_id`）留空或随意填写即可，它们会被丢弃。**
本段的答案由 `submit_answer` 工具提交；正文输出不要包含 JSON 对象或键值清单。

## few-shot 示例（取自 P1 的 5 条范例，来源 `vendor/p1/configs/fewshot_task1.json`）

### 示例 1

输入数据：

```json
{
  "idx": 0,
  "title": "九月九日忆山东兄弟",
  "author": "",
  "content": "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。",
  "qa_sents": ["独在异乡为异客"]
}
```

该段应有的输出（取自 P1 范例中对应的 `ans_qa_sents`）：

```json
{
  "idx": 0,
  "ans_qa_words": {},
  "ans_qa_sents": {
    "独在异乡为异客": "一个人独自在他乡作客"
  },
  "choose_id": ""
}
```

### 示例 2

输入数据：

```json
{
  "idx": 0,
  "title": "减字木兰花·竞渡",
  "author": "",
  "content": "红旗高举，飞出深深杨柳渚。鼓击春雷，直破烟波远远回。欢声震地，惊退万人争战气。金碧楼西，衔得锦标第一归。",
  "qa_sents": ["飞出深深杨柳渚"]
}
```

该段应有的输出：

```json
{
  "idx": 0,
  "ans_qa_words": {},
  "ans_qa_sents": {
    "飞出深深杨柳渚": "从柳阴深处的水洲出击"
  },
  "choose_id": ""
}
```
