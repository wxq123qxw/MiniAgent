"""提示词构造与训练集查表组件。

包含四部分：
1. 官方基线提示词（逐字复刻官方 run.py 的结构），用于 S0 口径校验；
2. few-shot 消息构造，用于 S2 提示工程基线；
3. 训练集查表字典（可开关的确定性组件）；
4. 典故触发词表（启发式线索，用于 task2 标注辅助与可选增强消融）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from common import DATA_DIR, load_data

# ---------------------------------------------------------------- 系统提示

#: 官方基线脚本使用的系统提示，原文照录。
OFFICIAL_SYSTEM_PROMPT = "你是一个擅长古诗词的专家。"

#: task2 的系统提示，在官方基础上补充输出规范。
TASK2_SYSTEM_PROMPT = (
    "你是一个擅长古诗词的专家。你熟悉中国古典诗词中的典故出处与含义。"
)

# ---------------------------------------------------------------- task1 提示词

#: 官方基线用户提示词：**逐字复刻**官方 `CCPA 2025/run.py` 的那个 f-string。
#:
#: 复刻时连以下细节都照抄，因为它们确实原样发给了模型：
#: - 每行 8 个空格的前导缩进 —— 那是官方源码里 f-string 块的缩进，官方就是这么发的；
#: - 行尾两个空格 —— Markdown 硬换行；
#: - JSON 输出示例用「词语1 / 句子1」这类**通用占位符**，不是本首诗的真实词条；
#: - 输出示例外面**没有** ``` 围栏。
#:
#: `tests/test_prompt_fidelity.py` 会独立重建官方提示词并断言逐字节相等。
_OFFICIAL_TASK1_TEMPLATE = (
    "\n"
    "        我会给你提供一个 JSON 数据，格式如下：\n"
    "        - **\"title\"**：古诗词的标题  \n"
    "        - **\"author\"**：古诗词的作者  \n"
    "        - **\"content\"**：古诗词的内容  \n"
    "        - **\"qa_words\"**：古诗词中需要翻译的词语  \n"
    "        - **\"qa_sents\"**：古诗词中需要提供白话文译文的句子  \n"
    "        - **\"choose\"**：一个包含多个选项的字典，每个选项代表该诗词可能表达的情感  \n"
    "\n"
    "        这是我的数据：\n"
    "        ```json\n"
    "        {data}\n"
    "        ```\n"
    "\n"
    "        ### 你的任务：\n"
    "        请你根据提供的数据，生成如下 JSON 格式的结果：\n"
    "        - **\"ans_qa_words\"**：对 `\"qa_words\"` 词语的含义进行解释  \n"
    "        - **\"ans_qa_sents\"**：对 `\"qa_sents\"` 句子提供白话文译文  \n"
    "        - **\"choose_id\"**：从 `\"choose\"` 选项中选择最符合该古诗词情感的标号，仅输出对应的字母  \n"
    "\n"
    "        ### **输出格式示例：**\n"
    "        {{\n"
    "            \"idx\": {idx},\n"
    "            \"ans_qa_words\": {{\n"
    "                \"词语1\": \"词语1的含义\",\n"
    "                \"词语2\": \"词语2的含义\",\n"
    "                \"词语3\": \"词语3的含义\"\n"
    "            }},\n"
    "            \"ans_qa_sents\": {{\n"
    "                \"句子1\": \"句子1的白话文翻译\",\n"
    "                \"句子2\": \"句子2的白话文翻译\"\n"
    "            }},\n"
    "            \"choose_id\": \"\"\n"
    "        }}\n"
    "        ### **注意事项：**\n"
    "        1. **仅返回 JSON 结果，不需要额外解释或输出其他内容。**  \n"
    "        2. **请确保 `\"choose_id\"` 只输出选项的字母，不要附加其他文本。**  \n"
    "        3. **请保持输出格式整洁，符合 JSON 规范。**  \n"
    "        "
)

#: strict 风格在官方提示词末尾追加的两条约束（用于 S2/S3 受控实验）。
_STRICT_EXTRA_NOTES = (
    "        4. **词条释义必须是一句话，直接给出含义，不要写“这句诗的意思是”一类的引导语。**  \n"
    "        5. **诗句译文只翻译该句，不要补写整首诗的译文。**  \n"
)


def build_task1_user(item: dict[str, Any], style: str = "baseline") -> str:
    """构造 task1 的用户提示。

    style="baseline" **逐字复刻官方**（见 ``_OFFICIAL_TASK1_TEMPLATE`` 的注释）；
    style="strict" 在其基础上追加两条长度与格式约束（用于 S2/S3 受控实验）。
    """
    # 官方是 `json.dumps(item, ...)` **整条传入**，所以数据块里包含 item 自身的
    # 全部字段与原始键序。test_task1.json 的键序是
    #   idx, title, author, content, qa_words, qa_sents, choose
    # 这里逐字段按同样顺序重建，保证提示词逐字节等于官方。
    payload = {
        "idx": item.get("idx", 0),
        "title": item.get("title", ""),
        "author": item.get("author", ""),
        "content": item.get("content", ""),
        "qa_words": item.get("qa_words", []),
        "qa_sents": item.get("qa_sents", []),
        "choose": item.get("choose", {}),
    }
    prompt = _OFFICIAL_TASK1_TEMPLATE.format(
        data=json.dumps(payload, ensure_ascii=False, indent=4),
        idx=item.get("idx", 0),
    )
    if style == "strict":
        # 插到最后一条注意事项之后、模板末尾缩进之前
        marker = "        3. **请保持输出格式整洁，符合 JSON 规范。**  \n"
        head, sep, tail = prompt.partition(marker)
        if sep:
            prompt = head + sep + _STRICT_EXTRA_NOTES + tail
    return prompt


def build_task1_messages(
    item: dict[str, Any],
    exemplars: Sequence[dict[str, Any]] | None = None,
    style: str = "baseline",
) -> list[dict[str, str]]:
    """构造完整的 task1 消息序列。exemplars 为 [{user, assistant}] 形式。"""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": OFFICIAL_SYSTEM_PROMPT}
    ]
    for ex in exemplars or []:
        messages.append({"role": "user", "content": ex["user"]})
        messages.append({"role": "assistant", "content": ex["assistant"]})
    messages.append({"role": "user", "content": build_task1_user(item, style=style)})
    return messages


# ---------------------------------------------------------------- task2 提示词

_TASK2_FIELDS = """- **"que"**：待判断的古诗句"""

_TASK2_TASK = """### 你的任务：
判断该诗句中是否使用了典故。
- 若诗句中用典（引用历史人物、历史事件、具有历史意涵的地名、前代文学作品或成语），"flag" 置 1，并在 "answer" 中解释该典故；
- 若诗句中没有用典，"flag" 置 0，"answer" 为空字符串。

### **输出格式示例：**
```json
{
    "idx": 0,
    "flag": 1,
    "answer": "周郎：指三国时吴将周瑜。他精通音乐，听人奏错曲时，即使喝得半醉，也会转过头看一下奏者。"
}
```

### **注意事项：**
1. **仅返回 JSON 结果，不需要额外解释或输出其他内容。**
2. **"answer" 必须以“<典故名>：<释义>”的格式开头，典故名后紧跟一个全角冒号。**
3. **"flag" 为 0 时，"answer" 必须是空字符串。**
4. **只解释诗句中确实出现的典故，不要罗列与本句无关的典故。**"""


def build_task2_user(item: dict[str, Any], with_lexicon: bool = False) -> str:
    payload = {"que": item.get("que", "")}
    parts = [
        "我会给你提供一个 JSON 数据，格式如下：",
        _TASK2_FIELDS,
        "这是我的数据：",
        "```json\n" + json.dumps(payload, ensure_ascii=False, indent=4) + "\n```",
        "",
        _TASK2_TASK,
    ]
    if with_lexicon:
        parts.insert(
            -1,
            "### **常见典故线索（供参考，不构成用典的充分条件）：**\n"
            + format_lexicon_for_prompt(ALLUSION_LEXICON),
        )
    return "\n".join(parts)


def build_task2_messages(
    item: dict[str, Any],
    exemplars: Sequence[dict[str, Any]] | None = None,
    with_lexicon: bool = False,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": TASK2_SYSTEM_PROMPT}
    ]
    for ex in exemplars or []:
        messages.append({"role": "user", "content": ex["user"]})
        messages.append({"role": "assistant", "content": ex["assistant"]})
    messages.append(
        {"role": "user", "content": build_task2_user(item, with_lexicon=with_lexicon)}
    )
    return messages


# ---------------------------------------------------------------- 查表字典


class LookupDict:
    """训练集内部词典。用于把训练集里已出现过的词条直接映射到官方释义。

    这是公开参赛作品使用过的同款策略（见 gitee ccl25-eval-poetry），
    不涉及推理时的外部语料检索，因此与“禁止 RAG”不冲突；但本项目把它
    做成可开关组件，并在报告中单独给出开关前后的分数。
    """

    def __init__(self) -> None:
        self.word: dict[str, str] = {}
        self.sentence: dict[str, str] = {}

    @classmethod
    def from_train(cls, train_task1: list[dict[str, Any]] | None = None) -> "LookupDict":
        items = train_task1 if train_task1 is not None else load_data("train_task1.json")
        obj = cls()
        for poem in items:
            for word, definition in (poem.get("keywords") or {}).items():
                obj.word.setdefault(word, definition)
            trans = poem.get("trans") or ""
            if trans:
                obj.sentence.setdefault(trans.strip(), trans.strip())
        return obj

    def lookup_word(self, word: str) -> str | None:
        value = self.word.get(word)
        if value and value.strip():
            return value
        return None

    def coverage(self, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        total = 0
        hit = 0
        for item in items:
            for word in item.get("qa_words", []):
                total += 1
                if self.lookup_word(word):
                    hit += 1
        return {
            "total_words": total,
            "hit_words": hit,
            "coverage": round(hit / total, 4) if total else 0.0,
            "dict_size": len(self.word),
        }


# ---------------------------------------------------------------- 典故词表

#: 典故触发词表。这是**启发式线索**，用于给人工标注提供候选、给负样本
#: 采样做初筛、以及可选的提示词增强消融；它本身不作为金标。
#: 分四类：人物（含字号别称）、典事、地名（前代历史意涵）、前代作品引用。
#: 词表内容放在 configs/allusion_lexicon.json，便于单独扩充与版本管理。
def _load_lexicon() -> dict[str, list[str]]:
    path = Path(__file__).resolve().parent.parent / "configs" / "allusion_lexicon.json"
    if path.exists():
        obj = json.loads(path.read_text(encoding="utf-8"))
        return {k: list(v) for k, v in obj.items() if isinstance(v, list)}
    return {"人物": [], "典事": [], "地名": [], "作品": []}


ALLUSION_LEXICON: dict[str, list[str]] = _load_lexicon()


def lexicon_hits(text: str, lexicon: dict[str, list[str]] | None = None) -> list[str]:
    """返回文本命中的典故线索词。"""
    lex = lexicon if lexicon is not None else ALLUSION_LEXICON
    hits: list[str] = []
    for group in lex.values():
        for term in group:
            if term and term in text:
                hits.append(term)
    return sorted(set(hits))


def format_lexicon_for_prompt(lexicon: dict[str, list[str]]) -> str:
    """把词表压成提示词可用的紧凑形式。"""
    lines = []
    for group, terms in lexicon.items():
        lines.append(f"- {group}：" + "、".join(terms[:60]))
    return "\n".join(lines)


def load_fewshot_task1() -> list[dict[str, str]]:
    """读取冻结的 task1 few-shot 范例。"""
    path = DATA_DIR.parent / "configs" / "fewshot_task1.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def load_fewshot_task2() -> list[dict[str, str]]:
    path = DATA_DIR.parent / "configs" / "fewshot_task2.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))
