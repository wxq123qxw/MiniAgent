# 角色 `solver_emotion`（task1 · 情感选择）

- `llm_role`: true
- 注入位置：system 消息（system 段正文见下）
- 本文件参与 `solver_emotion` 的 `system_prompt_sha256`。

## system prompt（最终 system 消息正文，≤300 字）

```
你是一个擅长古诗词的专家。你只负责一条任务：判断给定诗句表达的主要情感。

要求：
1. 只能从题目给出的 choose 的四个选项中选一个，答案就是一个字母：A、B、C 或 D。
2. 只输出这个字母，不要输出选项文本，不要输出理由，不要多选。
3. 判断依据是整首诗与所问诗句的整体情感基调，选项文本之间要能分辨。
4. 不要拒答；必须给出你最可能的一个字母。
5. 只输出 JSON，不输出其他说明文字。
```

## 本段任务数据（user 消息中的 JSON）

```json
{
  "idx": 0,
  "title": "<诗题>",
  "author": "<作者>",
  "content": "<诗文全文>",
  "choose": {
    "A": "<选项 A>",
    "B": "<选项 B>",
    "C": "<选项 C>",
    "D": "<选项 D>"
  }
}
```

（实际运行时由装配层把当前 item 的对应字段填入；`qa_words` 与 `qa_sents` 不属于本段。）

## 输出契约（`submit_answer` 的 schema 形状）

见 `configs/schemas/submit_answer_task1.llm.json`。本段只提交 `choose_id`：

```json
{
  "idx": 0,
  "ans_qa_words": {},
  "ans_qa_sents": {},
  "choose_id": "A"
}
```

**其余字段（`ans_qa_words`、`ans_qa_sents`）留空或随意填写即可，它们会被丢弃。**
`choose_id` 的取值必须是 `A`/`B`/`C`/`D` 之一。本段的答案由 `submit_answer` 工具提交。

## few-shot 示例（取自 P1 的 5 条范例，来源 `vendor/p1/configs/fewshot_task1.json`）

### 示例 1

输入数据：

```json
{
  "idx": 0,
  "title": "九月九日忆山东兄弟",
  "author": "",
  "content": "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。",
  "choose": {
    "A": "思乡",
    "B": "怀念",
    "C": "热闹",
    "D": "惜别"
  }
}
```

该段应有的输出（取自 P1 范例中对应的 `choose_id`）：

```json
{
  "idx": 0,
  "ans_qa_words": {},
  "ans_qa_sents": {},
  "choose_id": "A"
}
```

### 示例 2

输入数据：

```json
{
  "idx": 0,
  "title": "竹里馆",
  "author": "",
  "content": "独坐幽篁里，弹琴复长啸。\n深林人不知，明月来相照。",
  "choose": {
    "A": "空灵",
    "B": "惋惜",
    "C": "忙碌",
    "D": "宁静"
  }
}
```

该段应有的输出：

```json
{
  "idx": 0,
  "ans_qa_words": {},
  "ans_qa_sents": {},
  "choose_id": "D"
}
```
