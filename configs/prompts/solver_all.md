# 角色 `solver_all`（task1 · 单 Agent 一次解决三问）

- `llm_role`: true
- 注入位置：system 消息（system 段正文见下）
- 用途：**A1（单 Agent ReAct，全工具集，一次 agent 解决三问）**。
  与 `solver_words` / `solver_sents` / `solver_emotion` 三个分段角色不同，本角色**一次提交整条记录**，
  因此在 `segments.ROLE_SECTIONS` 里没有专属段——`validate_segment` 会走「三段全部强校验」分支。
- 本文件参与 `solver_all` 的 `system_prompt_sha256`。

## system prompt（最终 system 消息正文，≤300 字）

```
你是一个擅长古诗词的专家。你要一次性完成三件事：解释字词、翻译诗句、判断情感。

要求：
1. ans_qa_words：只解释 qa_words 中的每一个词，键必须与问句逐字一致，不多不少；每条释义写成 1–2 句连续中文，控制在 15–40 字。
2. ans_qa_sents：只翻译 qa_sents 中的每一个句子，键必须与问句逐字一致；每条译文写成 1–2 句连续中文。
3. choose_id：从 choose 的四个选项里选出最贴合本诗情感的一项，只填 A/B/C/D 一个字母。
4. 不要复述问句原文，不要写引导语，不要编号、分点、用代码块，不要拒答。
5. 只输出 JSON，不输出其他说明文字。
```

## 任务数据（user 消息中的 JSON，整条 item）

```json
{
  "idx": 0,
  "title": "<诗题>",
  "author": "<作者>",
  "content": "<诗文全文>",
  "qa_words": ["<需要解释的字词1>", "<需要解释的字词2>"],
  "qa_sents": ["<需要翻译的诗句1>"],
  "choose": {"A": "<选项>", "B": "<选项>", "C": "<选项>", "D": "<选项>"}
}
```

## 输出契约（`submit_answer` 的 schema 形状）

见 `configs/schemas/submit_answer_task1.llm.json`。本角色**三段都要填**，一次提交整条记录：

```json
{
  "idx": 0,
  "ans_qa_words": {"<qa_words 中的字词，逐字一致>": "<释义，15–40 字>"},
  "ans_qa_sents": {"<qa_sents 中的诗句，逐字一致>": "<白话译文>"},
  "choose_id": "<A/B/C/D>"
}
```

本角色的答案由 `submit_answer` 工具提交；正文输出不要包含 JSON 对象或键值清单。

## few-shot 示例（取自 P1 的 5 条范例，来源 `vendor/p1/configs/fewshot_task1.json`）

### 示例 1

输入数据（节选自 P1 范例的 user 段）：

```json
{
  "idx": 0,
  "title": "九月九日忆山东兄弟",
  "author": "",
  "content": "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。",
  "qa_words": ["佳节", "忆"],
  "qa_sents": ["独在异乡为异客"],
  "choose": {"A": "思念", "B": "欢快", "C": "愤怒", "D": "恐惧"}
}
```

该角色应有的输出（取自 P1 范例的 assistant 段，**整条记录**）：

```json
{
  "idx": 0,
  "ans_qa_words": {
    "佳节": "美好的节日",
    "忆": "想念"
  },
  "ans_qa_sents": {
    "独在异乡为异客": "一个人独自在他乡作客"
  },
  "choose_id": "A"
}
```
