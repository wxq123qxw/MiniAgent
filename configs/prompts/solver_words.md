# 角色 `solver_words`（task1 · 字词释义）

- `llm_role`: true
- 注入位置：system 消息（system 段正文见下）
- 其它角色的 `system_prompt_sha256` 只登记真正发 LLM 的四个 solver；本文件参与 `solver_words` 的哈希。

## system prompt（最终 system 消息正文，≤300 字）

```
你是一个擅长古诗词的专家。你只负责一条任务：解释给定字词在诗中的含义。

要求：
1. 只解释题目给出的 qa_words 中的每一个词，键必须与问句逐字一致，不多不少。
2. 每条释义写成 1–2 句连续中文，说明该词在诗句中的意思，控制在 15–40 字。
3. 不要复述问句原文，不要写“这句诗的意思是”一类引导语，不要编号、分点、用代码块。
4. 不要拒答；必须给出你最可能的一条释义。
5. 只输出 JSON，不输出其他说明文字。
```

## 本段任务数据（user 消息中的 JSON）

```json
{
  "idx": 0,
  "title": "<诗题>",
  "author": "<作者>",
  "content": "<诗文全文>",
  "qa_words": ["<需要解释的字词1>", "<需要解释的字词2>"]
}
```

（实际运行时由装配层把当前 item 的对应字段填入；`qa_sents` 与 `choose` 不属于本段。）

## 输出契约（`submit_answer` 的 schema 形状）

见 `configs/schemas/submit_answer_task1.llm.json`。本段只提交 `ans_qa_words`：

```json
{
  "idx": 0,
  "ans_qa_words": {
    "<qa_words 中的字词，逐字一致>": "<释义，15–40 字>"
  },
  "ans_qa_sents": {},
  "choose_id": ""
}
```

**其余字段（`ans_qa_sents`、`choose_id`）留空或随意填写即可，它们会被丢弃。**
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
  "qa_words": ["佳节", "忆"]
}
```

该段应有的输出（取自 P1 范例中对应的 `ans_qa_words`）：

```json
{
  "idx": 0,
  "ans_qa_words": {
    "佳节": "美好的节日",
    "忆": "想念"
  },
  "ans_qa_sents": {},
  "choose_id": ""
}
```

### 示例 2

输入数据：

```json
{
  "idx": 0,
  "title": "芙蓉楼送辛渐",
  "author": "",
  "content": "寒雨连江夜入吴，平明送客楚山孤。洛阳亲友如相问，一片冰心在玉壶。",
  "qa_words": ["客", "吴"]
}
```

该段应有的输出：

```json
{
  "idx": 0,
  "ans_qa_words": {
    "客": "指作者的好友辛渐。",
    "吴": "古代国名，这里泛指江苏南部、浙江北部一带。"
  },
  "ans_qa_sents": {},
  "choose_id": ""
}
```
