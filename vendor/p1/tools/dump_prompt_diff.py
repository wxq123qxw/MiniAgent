"""导出「我们的基线提示词」与「官方 run.py 重建提示词」的完整 diff。"""
from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prompt_lib import build_task1_messages  # noqa: E402

GOLD = json.loads((ROOT / "artifacts" / "dev_task1.json").read_text(encoding="utf-8"))["records"]


def official_prompt(item: dict) -> str:
    """按官方 run.py 原文逐字重建。"""
    tmpl = (
        "\n"
        "        我会给你提供一个 JSON 数据，格式如下：\n"
        "        - **\"title\"**：古诗词的标题\n"
        "        - **\"author\"**：古诗词的作者\n"
        "        - **\"content\"**：古诗词的内容\n"
        "        - **\"qa_words\"**：古诗词中需要翻译的词语\n"
        "        - **\"qa_sents\"**：古诗词中需要提供白话文译文的句子\n"
        "        - **\"choose\"**：一个包含多个选项的字典，每个选项代表该诗词可能表达的情感\n"
        "\n"
        "        这是我的数据：\n"
        "        ```json\n"
        "        {data}\n"
        "        ```\n"
        "\n"
        "        ### 你的任务：\n"
        "        请你根据提供的数据，生成如下 JSON 格式的结果：\n"
        "        - **\"ans_qa_words\"**：对 `\"qa_words\"` 词语的含义进行解释\n"
        "        - **\"ans_qa_sents\"**：对 `\"qa_sents\"` 句子提供白话文译文\n"
        "        - **\"choose_id\"**：从 `\"choose\"` 选项中选择最符合该古诗词情感的标号，仅输出对应的字母\n"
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
        "        1. **仅返回 JSON 结果，不需要额外解释或输出其他内容。**\n"
        "        2. **请确保 `\"choose_id\"` 只输出选项的字母，不要附加其他文本。**\n"
        "        3. **请保持输出格式整洁，符合 JSON 规范。**\n"
        "        "
    )
    return tmpl.format(
        data=json.dumps(item, ensure_ascii=False, indent=4),
        idx=item.get("idx", 0),
    )


def norm(s: str) -> str:
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def main() -> None:
    out_lines = []
    same_cnt = 0
    for g in GOLD:
        item = {
            "title": g["title"],
            "author": g.get("author", ""),
            "content": g["content"],
            "qa_words": g["qa_words"],
            "qa_sents": g["qa_sents"],
            "choose": g["choose"],
        }
        off = norm(official_prompt(item))
        ours = norm(build_task1_messages(item, exemplars=None, style="baseline")[1]["content"])
        if off == ours:
            same_cnt += 1
            continue
        out_lines.append(f"===== idx={g['idx']} =====")
        out_lines.extend(
            difflib.unified_diff(
                off.splitlines(), ours.splitlines(), "官方", "我们", lineterm="", n=1
            )
        )
        out_lines.append("")
        if len(out_lines) > 120:
            break
    (ROOT / "_pull" / "prompt_diff.txt").write_text(
        "\n".join(out_lines), encoding="utf-8"
    )
    print(f"31 条中逐字一致: {same_cnt}，不一致: {len(GOLD) - same_cnt}")
    print(f"diff 已写入 _pull/prompt_diff.txt（{len(out_lines)} 行）")


if __name__ == "__main__":
    main()
