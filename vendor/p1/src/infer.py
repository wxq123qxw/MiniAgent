"""批量推理：vLLM OpenAI 兼容接口 + 五级降级链 + 分片续跑。

降级链（任一级成功即止）：
  1 主路径   微调模型一次性返回完整 JSON
  2 解析修复 直接 json.loads → 去围栏 → 去尾逗号 → 中文引号替换 → 平衡括号
             → 正则提取字段
  3 字段补齐 只缺情感字母 / 只缺某个词义 / 只缺某句译文时，各自单独补一次
  4 查表回退 词条在训练集 keywords 中精确命中时直接填入官方释义
  5 弃权     字段置空串，该条记入 failed.jsonl 并保留原始响应

分片写入 preds/<tag>/part_<idx>.json，续跑时只补缺失分片，因此进程被杀不会
丢掉已完成的结果。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    LOG,
    PRED_DIR,
    extract_json_object,
    load_data,
    write_json,
)
from prompt_lib import (
    LookupDict,
    build_task1_messages,
    build_task2_messages,
    load_fewshot_task1,
    load_fewshot_task2,
)

LETTERS = ("A", "B", "C", "D")


# ---------------------------------------------------------------- 客户端


class VLLMClient:
    """极简异步客户端，带重试与退避。"""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "VLLMClient":
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def chat(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        assert self._client is not None
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = await self._client.post(
                    f"{self.base_url}/v1/chat/completions", json=payload
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.retries - 1:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError(f"请求失败({self.retries} 次重试): {last_err}")


# ---------------------------------------------------------------- 单条处理


def _first_sentence(text: str) -> str:
    return text.strip()


async def fill_task1(
    client: VLLMClient,
    item: dict[str, Any],
    mode: str,
    lookup: LookupDict | None,
    use_lookup: bool,
    max_tokens: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """返回 (预测记录, 失败明细)。"""
    failures: list[dict[str, Any]] = []
    exemplars = load_fewshot_task1() if mode == "fewshot" else None
    messages = build_task1_messages(item, exemplars=exemplars, style="strict" if mode == "strict" else "baseline")
    raw = ""
    try:
        raw = await client.chat(messages, temperature=0.2, max_tokens=max_tokens)
    except Exception as exc:  # noqa: BLE001
        failures.append({"level": "main", "error": str(exc)})

    parsed = extract_json_object(raw) or {}
    record: dict[str, Any] = {
        "idx": item.get("idx"),
        "ans_qa_words": {},
        "ans_qa_sents": {},
        "choose_id": "",
        "raw": raw,
    }

    words = parsed.get("ans_qa_words")
    if isinstance(words, dict):
        record["ans_qa_words"] = {k: str(v) for k, v in words.items()}
    sents = parsed.get("ans_qa_sents")
    if isinstance(sents, dict):
        record["ans_qa_sents"] = {k: str(v) for k, v in sents.items()}
    choose = parsed.get("choose_id")
    if isinstance(choose, str) and choose.strip().upper() in LETTERS:
        record["choose_id"] = choose.strip().upper()

    # 级别 3：字段级补齐
    if not record["choose_id"]:
        sub = await _ask_choice(client, item, mode, max_tokens)
        if sub:
            record["choose_id"] = sub
        else:
            failures.append({"level": "field_choose_id", "raw": raw[:400]})

    for w in item.get("qa_words", []):
        if not str(record["ans_qa_words"].get(w, "")).strip():
            sub = await _ask_word(client, item, w, mode, max_tokens)
            if sub:
                record["ans_qa_words"][w] = sub
            else:
                failures.append({"level": "field_word", "word": w, "raw": raw[:400]})

    for s in item.get("qa_sents", []):
        if not str(record["ans_qa_sents"].get(s, "")).strip():
            sub = await _ask_sent(client, item, s, mode, max_tokens)
            if sub:
                record["ans_qa_sents"][s] = sub
            else:
                failures.append({"level": "field_sent", "sent": s, "raw": raw[:400]})

    # 级别 4：查表回退
    if use_lookup and lookup is not None:
        for w in item.get("qa_words", []):
            if not str(record["ans_qa_words"].get(w, "")).strip():
                hit = lookup.lookup_word(w)
                if hit:
                    record["ans_qa_words"][w] = hit
                    failures.append({"level": "lookup_fallback", "word": w})

    # 只保留被问到的键，避免多余键影响提交结构
    record["ans_qa_words"] = {
        w: record["ans_qa_words"].get(w, "") for w in item.get("qa_words", [])
    }
    record["ans_qa_sents"] = {
        s: record["ans_qa_sents"].get(s, "") for s in item.get("qa_sents", [])
    }
    record.pop("raw", None)
    return record, failures


async def _ask_choice(client: VLLMClient, item: dict[str, Any], mode: str, max_tokens: int) -> str:
    payload = {
        "title": item.get("title", ""),
        "content": item.get("content", ""),
        "choose": item.get("choose", {}),
    }
    msgs = [
        {"role": "system", "content": "你是一个擅长古诗词的专家。"},
        {
            "role": "user",
            "content": "判断下面这首诗表达的情感，最符合的选项是哪一个？只输出 A、B、C 或 D 一个字母。\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]
    try:
        raw = await client.chat(msgs, temperature=0.0, max_tokens=16)
    except Exception:
        return ""
    for ch in raw.strip():
        if ch.upper() in LETTERS:
            return ch.upper()
    return ""


async def _ask_word(
    client: VLLMClient, item: dict[str, Any], word: str, mode: str, max_tokens: int
) -> str:
    payload = {
        "title": item.get("title", ""),
        "content": item.get("content", ""),
        "word": word,
    }
    msgs = [
        {"role": "system", "content": "你是一个擅长古诗词的专家。"},
        {
            "role": "user",
            "content": "解释下面古诗中这个词的含义，只输出释义本身，一句话。\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]
    try:
        raw = await client.chat(msgs, temperature=0.2, max_tokens=128)
    except Exception:
        return ""
    out = raw.strip().split("\n")[0].strip()
    return out.strip('"').strip()


async def _ask_sent(
    client: VLLMClient, item: dict[str, Any], sent: str, mode: str, max_tokens: int
) -> str:
    payload = {
        "title": item.get("title", ""),
        "content": item.get("content", ""),
        "sent": sent,
    }
    msgs = [
        {"role": "system", "content": "你是一个擅长古诗词的专家。"},
        {
            "role": "user",
            "content": "把下面这句古诗翻译成白话文，只输出译文本身。\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]
    try:
        raw = await client.chat(msgs, temperature=0.2, max_tokens=256)
    except Exception:
        return ""
    return raw.strip().split("\n")[0].strip()


async def fill_task2(
    client: VLLMClient,
    item: dict[str, Any],
    mode: str,
    with_lexicon: bool,
    max_tokens: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    failures: list[dict[str, Any]] = []
    exemplars = load_fewshot_task2() if mode == "fewshot" else None
    messages = build_task2_messages(item, exemplars=exemplars, with_lexicon=with_lexicon)
    raw = ""
    try:
        raw = await client.chat(messages, temperature=0.2, max_tokens=max_tokens)
    except Exception as exc:  # noqa: BLE001
        failures.append({"level": "main", "error": str(exc)})
    parsed = extract_json_object(raw) or {}
    flag = parsed.get("flag")
    if flag not in (0, 1):
        m = raw.strip()
        if "0" in m and "1" not in m:
            flag = 0
        elif "1" in m:
            flag = 1
        else:
            flag = 0
            failures.append({"level": "flag_parse", "raw": raw[:400]})
    answer = str(parsed.get("answer", "") or "")
    if not answer.strip():
        answer = raw.strip() if flag == 1 and "{" not in raw else ""
    return {"idx": item.get("idx"), "flag": int(flag), "answer": answer}, failures


# ---------------------------------------------------------------- 批处理


async def run_task1(
    client: VLLMClient,
    items: list[dict[str, Any]],
    out_dir: Path,
    mode: str,
    use_lookup: bool,
    max_tokens: int,
    concurrency: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lookup = LookupDict.from_train() if use_lookup else None
    sem = asyncio.Semaphore(concurrency)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    async def one(item: dict[str, Any]) -> None:
        shard = out_dir / f"part_{item['idx']}.json"
        if shard.exists():
            records.append(json.loads(shard.read_text(encoding="utf-8")))
            return
        async with sem:
            rec, fails = await fill_task1(
                client, item, mode, lookup, use_lookup, max_tokens
            )
        # 只持久化「非退化」结果：全空且无选项的结果说明这一轮整体失败
        # （例如服务中途崩溃），若把它存成 shard，下次续跑会直接复用这份空结果，
        # 于是修好服务后重跑仍然拿到同样的假分数。
        has_content = bool(rec.get("choose_id")) or any(
            str(v).strip() for v in (rec.get("ans_qa_words") or {}).values()
        ) or any(str(v).strip() for v in (rec.get("ans_qa_sents") or {}).values())
        if has_content:
            shard.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        records.append(rec)
        for f in fails:
            failures.append({"idx": item.get("idx"), **f})

    await asyncio.gather(*(one(it) for it in items))
    records.sort(key=lambda r: r.get("idx", 0))
    return records, failures


async def run_task2(
    client: VLLMClient,
    items: list[dict[str, Any]],
    out_dir: Path,
    mode: str,
    with_lexicon: bool,
    max_tokens: int,
    concurrency: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sem = asyncio.Semaphore(concurrency)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    async def one(item: dict[str, Any]) -> None:
        shard = out_dir / f"part_{item['idx']}.json"
        if shard.exists():
            records.append(json.loads(shard.read_text(encoding="utf-8")))
            return
        async with sem:
            rec, fails = await fill_task2(client, item, mode, with_lexicon, max_tokens)
        # 与 task1 同理：判为含典故却没有答案，说明这一轮失败了，别存成 shard
        if not (rec.get("flag") == 1 and not str(rec.get("answer", "")).strip()):
            shard.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        records.append(rec)
        for f in fails:
            failures.append({"idx": item.get("idx"), **f})

    await asyncio.gather(*(one(it) for it in items))
    records.sort(key=lambda r: r.get("idx", 0))
    return records, failures


async def main_async(args: argparse.Namespace) -> None:
    task1_items = load_data("test_task1.json")
    task2_items = load_data("test_task2.json")
    if args.split == "dev":
        task1_items = json.loads(
            (ARTIFACTS_DIR / "dev_task1.json").read_text(encoding="utf-8")
        )["records"]
        task2_items = json.loads(
            (ARTIFACTS_DIR / "dev_task2.json").read_text(encoding="utf-8")
        )["dev"]

    out_dir = PRED_DIR / args.tag
    if args.fresh and out_dir.exists():
        # 显式重来：清掉上一轮的分片（分片续跑机制会复用已存在的 part_*.json）
        import shutil

        shutil.rmtree(out_dir)
        LOG.info("已清空旧分片: %s", out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    async with VLLMClient(args.endpoint, args.model, timeout=args.timeout) as client:
        health = await client.chat(
            [{"role": "user", "content": "ok"}], temperature=0.0, max_tokens=4
        )
        LOG.info("服务连通: %s", health.strip()[:40])

        t0 = time.time()
        rec1, fail1 = await run_task1(
            client, task1_items, out_dir / "task1", args.mode, args.use_lookup,
            args.max_tokens, args.concurrency,
        )
        LOG.info("task1 完成 %d 条, 用时 %.1fs", len(rec1), time.time() - t0)

        t1 = time.time()
        rec2, fail2 = await run_task2(
            client, task2_items, out_dir / "task2", args.mode, args.with_lexicon,
            args.max_tokens, args.concurrency,
        )
        LOG.info("task2 完成 %d 条, 用时 %.1fs", len(rec2), time.time() - t1)

    payload = {"task1": rec1, "task2": rec2}
    write_json(out_dir / "predictions.json", payload, force=True)
    if fail1 or fail2:
        with (out_dir / "failed.jsonl").open("w", encoding="utf-8") as fh:
            for f in fail1 + fail2:
                fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    LOG.info(
        "预测已写入 %s；降级触发 %d 次（task1 %d / task2 %d）",
        out_dir / "predictions.json", len(fail1) + len(fail2), len(fail1), len(fail2),
    )


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。抽出来是为了让测试能直接断言关键默认值。"""
    ap = argparse.ArgumentParser(description="批量推理")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="poetry")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--mode", default="baseline", choices=["baseline", "fewshot", "strict"])
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    # 查表组件：**默认关闭，必须显式开启**。
    # 官方基线是纯零样本，若默认开启，词条分会被训练集词典兜底成虚高
    # （实测 word_score 被抬到 0.97，而模型实际一条都没答对）。
    # S0 基线必须不带查表；S2 起才按需开启，并同时跑一版关闭的做对照。
    ap.add_argument(
        "--use-lookup",
        dest="use_lookup",
        action="store_true",
        help="允许用训练集词典为漏答的词条兜底（默认关闭）",
    )
    ap.add_argument("--with-lexicon", action="store_true", help="task2 提示词加入典故线索表")
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="清空该 tag 的旧分片重跑（分片续跑默认会复用已存在的 part_*.json）",
    )
    ap.add_argument("--concurrency", type=int, default=16)
    # 与官方基线一致（官方 run.py 用 max_new_tokens=520）
    ap.add_argument("--max-tokens", type=int, default=520)
    ap.add_argument("--timeout", type=float, default=120.0)
    return ap


def main() -> None:
    args = build_parser().parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
