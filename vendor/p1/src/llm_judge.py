"""LLM-as-Judge 辅助评测（可选维度，不计入官方口径总分）。

已知偏置与缓解（Zheng et al., MT-Bench, arXiv:2306.05685）：
  - 位置偏置：成对比较时交换 A/B 各评一次取均值，并统计位置一致率作为
    裁判自身可靠性的体检指标；
  - 冗长偏置：点评式评分前先展示参考答案并显式要求按信息密度而非长度打分，
    同时在结果里给出预测与参考的长度比，供事后判断是否被长度带偏；
  - 自我增强偏置：裁判模型必须与被测模型不同家族。

裁判只作为辅助信号。任何一维的裁判分数都不进入官方 BLEU/BERTScore/Accuracy 口径。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

import httpx

from common import (
    ARTIFACTS_DIR,
    LOG,
    REPORT_DIR,
    load_data,
    write_json,
)

JUDGE_SYSTEM = (
    "你是一位严谨的古诗词理解评测专家。你只依据给定的参考内容打分，"
    "不看回答的长度，只看内容是否准确、忠实、到位。"
)

POINTWISE_TPL = """请按下面的细则，对"待评回答"打分。

【题目】
{prompt}

【参考答案】
{reference}

【待评回答】
{candidate}

### 评分维度（每项 1–5 分，1 最差、5 最好）
- 准确性：解释的内容是否与参考一致，有无事实性错误或臆造
- 忠实性：是否严格围绕所问的词语或句子作答，有无答非所问
- 完整度：关键信息是否覆盖完整，有无关键遗漏

### 要求
1. **只依据内容质量打分，不要因为回答更长就给更高分。**
2. **只输出 JSON，不要任何解释文字。**

输出格式：
{{"accuracy": <1-5的整数>, "faithfulness": <1-5的整数>, "completeness": <1-5的整数>}}"""

PAIRWISE_TPL = """请比较两个回答哪一个更好。

【题目】
{prompt}

【参考答案】
{reference}

【回答 A】
{a}

【回答 B】
{b}

### 要求
1. 逐维度比较：准确性、忠实性、完整度。
2. **不要因为某个回答更长就认为它更好。**
3. **只输出 JSON，不要解释。**

输出格式：
{{"winner": "A" 或 "B" 或 "TIE", "accuracy": "<A 更好|B 更好|平>", "faithfulness": "...", "completeness": "..."}}"""

_SCORE_RE = re.compile(r'"(\w+)"\s*:\s*"?([1-5])"?')
_WINNER_RE = re.compile(r'"winner"\s*:\s*"?([AB]|TIE)"?', re.IGNORECASE)


class Judge:
    def __init__(self, endpoint: str, model: str, timeout: float = 180.0):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def ask(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 256,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.endpoint}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    async def pointwise(self, prompt: str, reference: str, candidate: str) -> dict[str, int]:
        raw = await self.ask(
            POINTWISE_TPL.format(prompt=prompt, reference=reference, candidate=candidate)
        )
        return {k: int(v) for k, v in _SCORE_RE.findall(raw)}

    async def pairwise(self, prompt: str, reference: str, a: str, b: str) -> str:
        raw = await self.ask(PAIRWISE_TPL.format(prompt=prompt, reference=reference, a=a, b=b))
        m = _WINNER_RE.search(raw)
        return (m.group(1).upper() if m else "TIE")


async def run_pointwise(judge: Judge, samples: list[dict[str, Any]], concurrency: int = 8) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = []

    async def one(s: dict[str, Any]) -> None:
        async with sem:
            try:
                scores = await judge.pointwise(s["prompt"], s["reference"], s["candidate"])
            except Exception as exc:  # noqa: BLE001
                scores = {}
                s["error"] = str(exc)
        results.append({**s, "scores": scores})

    await asyncio.gather(*(one(s) for s in samples))
    dims = ("accuracy", "faithfulness", "completeness")
    means: dict[str, float] = {}
    per_dim_n: dict[str, int] = {}
    for d in dims:
        vals = [r["scores"][d] for r in results if d in r.get("scores", {})]
        per_dim_n[d] = len(vals)
        means[d] = round(sum(vals) / len(vals), 4) if vals else 0.0
    lengths = [
        (len(r["candidate"]), len(r["reference"]))
        for r in results
        if r.get("candidate") is not None
    ]
    ratio = (
        round(sum(c / max(1, ref) for c, ref in lengths) / len(lengths), 4)
        if lengths
        else 0.0
    )
    # 覆盖率自证：n 是样本总数，n_scored 是裁判真正给出分数的条数。
    # 两者差距大 = 裁判输出格式没被解析到，必须在报告里显式披露。
    n_scored = sum(1 for r in results if r.get("scores"))
    return {
        "mode": "pointwise",
        "n": len(results),
        "n_scored": n_scored,
        "n_failed": len(results) - n_scored,
        "parse_rate": round(n_scored / len(results), 4) if results else 0.0,
        "per_dim_n": per_dim_n,
        "means": means,
        "overall": round(sum(means.values()) / len(dims), 4) if means else 0.0,
        "length_ratio_pred_over_ref": ratio,
        "items": results,
    }


async def run_pairwise(
    judge: Judge, samples: list[dict[str, Any]], concurrency: int = 8
) -> dict[str, Any]:
    """交换 A/B 位置各评一次，取均值；同时统计位置一致率。"""
    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = []

    async def one(s: dict[str, Any]) -> None:
        async with sem:
            try:
                w1 = await judge.pairwise(s["prompt"], s["reference"], s["a"], s["b"])
                w2 = await judge.pairwise(s["prompt"], s["reference"], s["b"], s["a"])
            except Exception as exc:  # noqa: BLE001
                w1 = w2 = "ERR"
                s["error"] = str(exc)
        # w2 的 A/B 已对调，折算回原顺序
        flipped = {"A": "B", "B": "A"}.get(w2, w2)
        agree = 1.0 if w1 == flipped else 0.0
        if w1 == "TIE" or flipped == "TIE":
            score = 0.5
        elif w1 == "A":
            score = 1.0
        else:
            score = 0.0
        results.append({**s, "winner_order1": w1, "winner_order2": flipped, "agreement": agree, "score_a": score})

    await asyncio.gather(*(one(s) for s in samples))
    valid = [r for r in results if r.get("winner_order1") not in (None, "ERR")]
    return {
        "mode": "pairwise",
        "n": len(results),
        "n_valid": len(valid),
        "parse_rate": round(len(valid) / len(results), 4) if results else 0.0,
        "score_a": round(sum(r["score_a"] for r in valid) / len(valid), 4) if valid else 0.0,
        "position_agreement_rate": round(sum(r["agreement"] for r in valid) / len(valid), 4)
        if valid
        else 0.0,
        "items": results,
    }


def collect_task1_samples(preds: list[dict[str, Any]], gold: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from prompt_lib import build_task1_user

    by_idx = {p.get("idx"): p for p in preds}
    samples: list[dict[str, Any]] = []
    for g in gold:
        p = by_idx.get(g.get("idx"))
        if not p:
            continue
        item = {
            "idx": g.get("idx"),
            "title": g.get("title", ""),
            "author": g.get("author", ""),
            "content": g.get("content", ""),
            "qa_words": g.get("qa_words", []),
            "qa_sents": g.get("qa_sents", []),
            "choose": g.get("choose", {}),
        }
        prompt = build_task1_user(item, style="strict")
        ref_parts = []
        cand_parts = []
        for w, ref in (g.get("ans_qa_words") or {}).items():
            ref_parts.append(f"{w}：{ref}")
            cand_parts.append(f"{w}：{(p.get('ans_qa_words') or {}).get(w, '')}")
        for s, ref in (g.get("ans_qa_sents") or {}).items():
            ref_parts.append(f"{s} → {ref}")
            cand_parts.append(f"{s} → {(p.get('ans_qa_sents') or {}).get(s, '')}")
        samples.append(
            {
                "idx": g.get("idx"),
                "prompt": prompt,
                "reference": "\n".join(ref_parts),
                "candidate": "\n".join(cand_parts),
            }
        )
    return samples


def collect_task2_samples(preds: list[dict[str, Any]], gold: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_idx = {p.get("idx"): p for p in preds}
    samples: list[dict[str, Any]] = []
    for g in gold:
        if int(g.get("flag", 0)) != 1:
            continue
        p = by_idx.get(g.get("idx"))
        if not p:
            continue
        samples.append(
            {
                "idx": g.get("idx"),
                "prompt": f"诗句：{g.get('que','')}\n判断是否含典故并解释。",
                "reference": g.get("answer", ""),
                "candidate": p.get("answer", ""),
            }
        )
    return samples


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM 裁判辅助评测")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8100")
    ap.add_argument("--model", required=True, help="裁判模型，需与被测模型不同家族")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold-task1", default=str(ARTIFACTS_DIR / "dev_task1.json"))
    ap.add_argument("--gold-task2", default=str(ARTIFACTS_DIR / "dev_task2.json"))
    ap.add_argument("--mode", default="pointwise", choices=["pointwise", "pairwise"])
    ap.add_argument("--pred-b", default=None, help="pairwise 模式的对照系统")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    # 与 score.py / make_submission.py 保持一致的 CLI 约定：--force 允许覆盖已存在的产物。
    # 实际写入走 write_json(..., force=True)，此参数只是让三个脚本的参数表长得一样。
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的产物文件")
    args = ap.parse_args()

    preds = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    if isinstance(preds, list):
        preds = {"task1": preds, "task2": []}

    gold1 = json.loads(Path(args.gold_task1).read_text(encoding="utf-8"))
    gold1_records = gold1["records"] if isinstance(gold1, dict) else gold1
    gold2 = json.loads(Path(args.gold_task2).read_text(encoding="utf-8"))["dev"]

    samples = collect_task1_samples(preds.get("task1") or [], gold1_records)
    samples += collect_task2_samples(preds.get("task2") or [], gold2)
    if args.limit:
        samples = samples[: args.limit]

    judge = Judge(args.endpoint, args.model)
    if args.mode == "pointwise":
        result = asyncio.run(run_pointwise(judge, samples, args.concurrency))
    else:
        if not args.pred_b:
            raise SystemExit("pairwise 模式需要 --pred-b")
        other = json.loads(Path(args.pred_b).read_text(encoding="utf-8"))
        if isinstance(other, list):
            other = {"task1": other, "task2": []}
        a_map = {r.get("idx"): r for r in (preds.get("task1") or [])}
        b_map = {r.get("idx"): r for r in (other.get("task1") or [])}
        pair_samples = []
        for s in samples:
            i = s["idx"]
            a_rec = a_map.get(i) or {}
            b_rec = b_map.get(i) or {}
            cand_a = " ".join(str(v) for v in (a_rec.get("ans_qa_words") or {}).values())
            cand_b = " ".join(str(v) for v in (b_rec.get("ans_qa_words") or {}).values())
            if cand_a or cand_b:
                pair_samples.append(
                    {"idx": i, "prompt": s["prompt"], "reference": s["reference"], "a": cand_a, "b": cand_b}
                )
        result = asyncio.run(run_pairwise(judge, pair_samples, args.concurrency))

    out = Path(args.out) if args.out else REPORT_DIR / f"judge_{args.mode}_{Path(args.pred).stem}.json"
    write_json(out, result, force=True)
    LOG.info(
        "裁判结果: %s", json.dumps({k: v for k, v in result.items() if k != "items"}, ensure_ascii=False)
    )
    LOG.info("已写入 %s", out)


if __name__ == "__main__":
    main()
