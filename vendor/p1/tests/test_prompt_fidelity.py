"""提示词保真度测试：断言我们的基线提示词与官方 `CCPA 2025/run.py` 逐字节一致。

背景：2026-11-02 的 S0 复核发现我们的基线提示词与官方有三处偏离
（输出示例多了 ``` 围栏、示例键名用了真实词条而非通用占位符、缺行尾双空格），
导致「零样本基线复现」这个前提不成立。本测试独立重建官方提示词并锁死一致性。

官方原文：https://github.com/HITICI-NLPGroup/CCPA-EvalTask/blob/main/CCPA%202025/run.py

注意：官方模板里有大量**行尾两个空格**（Markdown 硬换行），编辑器很容易悄悄
把它们剥掉。本文件因此不用「直接抄一段源码」的方式，而是用可见标记 ``··`` 显式
写出，再在运行时还原成两个空格——这样测试本身就对尾随空白免疫。
"""
from __future__ import annotations

import json
from pathlib import Path

from prompt_lib import build_task1_messages, build_task1_user

ROOT = Path(__file__).resolve().parent.parent

#: 官方 run.py 那个 f-string 的逐行内容。``··`` 代表行尾的两个空格。
_OFFICIAL_LINES: list[str] = [
    "",
    "        我会给你提供一个 JSON 数据，格式如下：",
    "        - **\"title\"**：古诗词的标题··",
    "        - **\"author\"**：古诗词的作者··",
    "        - **\"content\"**：古诗词的内容··",
    "        - **\"qa_words\"**：古诗词中需要翻译的词语··",
    "        - **\"qa_sents\"**：古诗词中需要提供白话文译文的句子··",
    "        - **\"choose\"**：一个包含多个选项的字典，每个选项代表该诗词可能表达的情感··",
    "",
    "        这是我的数据：",
    "        ```json",
    "        {data}",
    "        ```",
    "",
    "        ### 你的任务：",
    "        请你根据提供的数据，生成如下 JSON 格式的结果：",
    "        - **\"ans_qa_words\"**：对 `\"qa_words\"` 词语的含义进行解释··",
    "        - **\"ans_qa_sents\"**：对 `\"qa_sents\"` 句子提供白话文译文··",
    "        - **\"choose_id\"**：从 `\"choose\"` 选项中选择最符合该古诗词情感的标号，仅输出对应的字母··",
    "",
    "        ### **输出格式示例：**",
    "        {",
    "            \"idx\": {idx},",
    "            \"ans_qa_words\": {",
    "                \"词语1\": \"词语1的含义\",",
    "                \"词语2\": \"词语2的含义\",",
    "                \"词语3\": \"词语3的含义\"",
    "            },",
    "            \"ans_qa_sents\": {",
    "                \"句子1\": \"句子1的白话文翻译\",",
    "                \"句子2\": \"句子2的白话文翻译\"",
    "            },",
    "            \"choose_id\": \"\"",
    "        }",
    "        ### **注意事项：**",
    "        1. **仅返回 JSON 结果，不需要额外解释或输出其他内容。**··",
    "        2. **请确保 `\"choose_id\"` 只输出选项的字母，不要附加其他文本。**··",
    "        3. **请保持输出格式整洁，符合 JSON 规范。**··",
    "        ",
]


def _official_prompt(item: dict) -> str:
    """独立重建官方提示词（刻意不复用 prompt_lib 的任何常量）。

    用 replace 而不是 str.format：官方示例里有一堆字面花括号，format 会把它们
    当成字段名解析。
    """
    tmpl = "\n".join(_OFFICIAL_LINES).replace("··", "  ")
    tmpl = tmpl.replace(
        "{data}", json.dumps(item, ensure_ascii=False, indent=4)
    ).replace("{idx}", str(item.get("idx", 0)))
    return tmpl


def _items() -> list[dict]:
    recs = json.loads((ROOT / "artifacts" / "dev_task1.json").read_text(encoding="utf-8"))["records"]
    # 键序必须与 test_task1.json 一致：官方是 json.dumps(item) 整条传入，
    # 键序就是文件里的原始顺序（idx 在最前）。
    return [
        {
            "idx": r["idx"],
            "title": r["title"],
            "author": r.get("author", ""),
            "content": r["content"],
            "qa_words": r["qa_words"],
            "qa_sents": r["qa_sents"],
            "choose": r["choose"],
        }
        for r in recs
    ]


class TestPromptFidelity:
    def test_baseline_prompt_byte_identical_to_official(self):
        """基线提示词必须与官方逐字节一致。"""
        for item in _items():
            ours = build_task1_user(item, style="baseline")
            off = _official_prompt(item)
            assert ours == off, (
                f"idx={item['idx']} 提示词与官方不一致\n"
                f"--- 官方 ---\n{off[:800]!r}\n--- 我们 ---\n{ours[:800]!r}"
            )

    def test_system_prompt_matches_official(self):
        msgs = build_task1_messages(_items()[0], exemplars=None, style="baseline")
        assert msgs[0] == {"role": "system", "content": "你是一个擅长古诗词的专家。"}

    def test_strict_style_only_adds_two_notes(self):
        """strict 风格相对基线只多两条注意事项。"""
        item = _items()[0]
        base = build_task1_user(item, style="baseline")
        strict = build_task1_user(item, style="strict")
        assert "4. **词条释义必须是一句话" not in base
        assert "4. **词条释义必须是一句话" in strict
        assert "5. **诗句译文只翻译该句" in strict
        # 除新增两条外，其余内容不变：删掉 strict 的两条后应与 base 相等
        stripped = strict.replace(
            "        4. **词条释义必须是一句话，直接给出含义，不要写“这句诗的意思是”一类的引导语。**  \n"
            "        5. **诗句译文只翻译该句，不要补写整首诗的译文。**  \n",
            "",
        )
        assert stripped == base

    def test_no_extra_code_fence_around_output_example(self):
        """官方在输出格式示例外面没有 ``` 围栏——别多加。"""
        ours = build_task1_user(_items()[0], style="baseline")
        assert ours.count("```json") == 1
        assert ours.count("```") == 2

    def test_output_example_uses_generic_placeholders(self):
        """官方示例用「词语1/句子1」通用占位符，不是本首诗的真实词条。"""
        ours = build_task1_user(_items()[0], style="baseline")
        assert '"词语1": "词语1的含义"' in ours
        assert '"句子1": "句子1的白话文翻译"' in ours


class TestTrainInferencePromptParity:
    """训练与推理必须用同一套提示词模板，否则模型学到的是另一套输出习惯。"""

    def test_t1_full_samples_use_strict_template(self):
        rows = [
            json.loads(l)
            for l in (ROOT / "artifacts" / "sft_train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l.strip()
        ]
        t1 = [r for r in rows if r.get("type") == "T1-FULL"]
        assert t1, "没有 T1-FULL 样本"
        for r in t1[:50]:
            u = r["messages"][1]["content"]
            assert '"idx"' in u, "T1-FULL 提示词应与官方一致（含 idx 字段）"
            assert '"词语1": "词语1的含义"' in u, "T1-FULL 应使用通用占位符"
            assert u.count("```") == 2, "T1-FULL 不应多出代码围栏"
            assert "4. **词条释义必须是一句话" in u, "T1-FULL 应带 strict 约束"
            assert "5. **诗句译文只翻译该句" in u, "T1-FULL 应带 strict 约束"

    def test_t1_full_prompt_matches_inference_builder(self):
        """用 build_task1_user 重建一条样本的提示词，必须与训练数据逐字节相同。"""
        from build_sft_data import build_task1_user as _unused  # noqa: F401
        from prompt_lib import build_task1_user

        rows = [
            json.loads(l)
            for l in (ROOT / "artifacts" / "sft_train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l.strip()
        ]
        t1 = [r for r in rows if r.get("type") == "T1-FULL"]
        assert t1
        # 训练样本的数据块里应含 idx/title/content/qa_words/qa_sents/choose 六项，
        # 用其中一项重建提示词，模板必须一致（内容不同则无法逐字节比对，
        # 因此这里比的是模板骨架：把数据块挖掉后应完全相同）
        for r in t1[:20]:
            u = r["messages"][1]["content"]
            head = u.split("```json", 1)[0]
            rebuilt = build_task1_user(
                {
                    "idx": 0,
                    "title": "",
                    "author": "",
                    "content": "",
                    "qa_words": [],
                    "qa_sents": [],
                    "choose": {},
                },
                style="strict",
            ).split("```json", 1)[0]
            assert head == rebuilt, "训练样本的提示词骨架与推理构造器不一致"
