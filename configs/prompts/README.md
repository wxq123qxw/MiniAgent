# `configs/prompts/` —— 角色提示词说明

本目录是 S2 阶段交付的角色提示词，**不是**官方 prompt 的副本。
方案 §7.8 要求「必须记录这些 prompt 与官方 prompt 的差异」，本文即该记录。

## 1. 文件清单与角色属性

| 文件 | 角色 | `llm_role` | 参与 `system_prompt_sha256` |
|---|---|---|---|
| `solver_words.md` | task1 字词释义 | true | 是 |
| `solver_sents.md` | task1 诗句译文 | true | 是 |
| `solver_emotion.md` | task1 情感选择 | true | 是 |
| `solver_task2.md` | task2 典故识别 | true | 是 |
| `planner.md` | 确定性编排器 | **false** | 否 |
| `verifier.md` | 确定性校验器 | **false** | 否 |

`planner` / `verifier` 在默认配置下 `llm_role=false`，不请求 LLM，所以它们的文件只写清
**职责与输入输出契约**，不是会被当作 LLM 指令的长文；只有在 `ABL_LLM_ROUTER` /
`ABL_LLM_VERIFIER` 消融臂打开时才作为提示词使用，届时才登记哈希
（与 `configs/harness_contract.json` 的 `system_prompt_sha256_note` 一致）。

## 2. 每个 solver 文件的结构

1. **system prompt**（最终 system 消息正文，≤300 字）——模型真正看到的那段文字；
2. **本段任务数据 JSON**——该段收到的字段（其余字段不属于本段）；
3. **输出契约**——`submit_answer` 的 schema 形状（见
   `configs/schemas/submit_answer_task1.llm.json` / `submit_answer_task2.llm.json`），
   并明确写出该角色**只提交自己那一段**；
4. **few-shot 示例**——只取 P1 的 5 条范例中**属于该段**的部分。

## 3. 与官方 prompt 的差异（逐条）

官方 prompt 的真源：`vendor/p1/src/prompt_lib.py` 的 `OFFICIAL_SYSTEM_PROMPT` 与
`TASK2_SYSTEM_PROMPT`（**只读引用，不得修改 vendor**）。

| # | 差异点 | 官方 prompt | 本目录的角色 prompt | 理由 |
|---|---|---|---|---|
| D1 | system prompt 长度 | 官方 task1 system 仅 1 句（`你是一个擅长古诗词的专家。`），task2 多一句典故说明 | 每个 solver 是一段 ≤300 字的职责说明 + 5 条可执行约束 | 角色隔离后每个 solver 的任务更窄，需要写清「只做这一段」「长度带」「不要复述」「不要拒答」等约束 |
| D2 | 任务范围 | 官方一条记录要求同时产出 `ans_qa_words` + `ans_qa_sents` + `choose_id` | 每个 solver **只填自己那一段**：`solver_words` 只管 `ans_qa_words`，`solver_sents` 只管 `ans_qa_sents`，`solver_emotion` 只管 `choose_id`，`solver_task2` 交 `flag`/`answer` | 方案 §7.8 的角色隔离；并明确告诉模型「其余字段留空或随意，它们会被丢弃」 |
| D3 | 数据块内容 | 官方把整条 item 的 7 个字段（`idx,title,author,content,qa_words,qa_sents,choose`）一起塞进一个 JSON 块 | 每个 solver 只收到本段需要的字段 | 减少无关上下文；同时保证「不写整条要求」 |
| D4 | 输出通道 | 官方要求「仅返回 JSON 格式的结果」（模型自由输出 JSON） | 每个 solver 的答案由**终端工具 `submit_answer`** 提交（正文不得输出 JSON 对象 / 键值清单，见 `experience_rules.json` ER11） | 方案 §1 关键设计决策 5：终止信号用终端工具而非解析文本，消除「模型是最终答案还是没调工具」的歧义 |
| D5 | 输出示例的粒度 | 官方输出示例是通用占位符（`词语1`/`句子1`），且三段一起给 | 每个 solver 的示例只含自己那一段的键值对 | 与 D2 同源；示例即该段契约 |
| D6 | 情感输出 | 官方把 `choose_id` 与两段释义并列在同一 JSON 里 | `solver_emotion` 只输出一个字母（`A`/`B`/`C`/`D`），不输出选项文本与理由 | 与 ER03 / ER05 一致 |
| D7 | task2 的典故约束 | 官方 task2 提示词已含「`answer` 必须以 `<典故名>：<释义>` 开头」「`flag=0` 时 `answer` 为空」「只解释句中确实出现的典故」 | `solver_task2` 保留这三条硬规则（与 ER07 一致），其余改为角色化表述 | 官方这三条是**机器判定式**，必须保留 |
| D8 | task2 的 few-shot | 官方 `load_fewshot_task2()` 因 `configs/fewshot_task2.json` 缺失恒返回 `[]`（P1 无 task2 few-shot） | `solver_task2.md` **不自造**示例，改为引用 P1 官方 task2 提示词里的输出格式示例（`_TASK2_TASK`），只示范 `answer` 写法 | 「few-shot 只能取自 P1 的 5 条范例，不得自造」的硬要求；P1 无 task2 范例时只能留空并说明 |
| D9 | 长度带与格式禁令 | 官方 prompt 没有长度带（`style="strict"` 只加两条松散注记），长度带在 `configs/experience_rules.json` 的 ER01–ER14 | 每个 solver 的 system prompt 内写入与本段相关的长度带与格式约束（词 15–40 字、句 20–60 字） | 方案 §7.9 规定经验规则表整段注入 system prompt；本目录只写**该段相关**的部分，规则表全文由装配层注入，两者不冲突 |
| D10 | 合规措辞 | 官方 prompt 未提检索 | 本目录的 prompt **不含**任何「检索/查询/查资料/上网」类措辞，也不含外部知识入口 | 主轨禁止 RAG（方案 §1.2）；prompt 不得诱导模型去检索外部知识 |

## 4. few-shot 的来源与合规说明

- task1 三个 solver 的示例**全部取自** `vendor/p1/configs/fewshot_task1.json`
  （P1 的 5 条范例，标题依次为：九月九日忆山东兄弟 / 芙蓉楼送辛渐 / 减字木兰花·竞渡 /
  竹里馆 / 登鹳雀楼）。每个 solver 挑其中 **1–2 条**并**只截取自己那一段**的
  输入与输出。
- 这 5 首按方案 §2.1 的要求**必须从评测集中排除**，因此示例不含评测集金标。
- 本目录的 prompt **不含**任何评测集（`test-like` / `locked` / `task2_official_125`）
  的题目与答案；`configs/experience_rules.json` 的内容约束同样适用（禁含诗歌内容知识）。
- `solver_task2.md` 没有 P1 可用的 task2 few-shot（见 D8），因此**没有**示例答案，
  只有格式示例。

## 5. 与评测口径的关系（必读）

B0 / B1 基线**逐字节复用官方 prompt**（`prompt_lib.build_task1_user` /
`build_task1_messages`）；agent 各角色用的是本目录的新 prompt。
因此 **B2 / B3（分解但无工具 / 无 agent）是隔离「prompt 变化」与「编排收益」的关键对照**
（方案 §7.8）。任何用 agent 结果与 B0/B1 直接相减的结论，必须先说明这部分 prompt 差异。
