"""复刻官方评分器，并扩展现代评测指标。

官方口径（CCL 2026 任务九）：
  字词理解分 = (BLEU + BERTScore) / 2
  诗句理解分 = (BLEU + BERTScore) / 2
  情感理解分 = Accuracy
  典故识别分 = (flag_Accuracy + BERTScore) / 2
  Task1 = (字词分 + 诗句分 + 情感分) / 3
  Task2 = 典故识别分

聚合方式（taskB 与总分的加权公式）由 CCL 2025 的两组公开分数反解验证，
见 `assert_published_aggregation()`，每次运行前都会断言一次。

在官方三项之外追加：chrF/chrF++/TER、ROUGE-1/2/L、BERTScore P/R 分解、
词义关键义素 F1、诗句语义覆盖度、情感混淆矩阵与 macro-F1、flag 的 P/R/F1。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from common import (
    ARTIFACTS_DIR,
    LOG,
    REPORT_DIR,
    confusion_metrics,
    rouge_l,
    rouge_n,
    semantic_coverage,
    token_f1,
    write_json,
)

# ---------------------------------------------------------------- 官方锚点

#: CCL 2025 公开的两组分数，用于回归断言聚合公式。
PUBLISHED_ROWS = [
    {
        "name": "CCL25 baseline Qwen2.5-7B zero-shot",
        "taskA_emo": 0.771,
        "bleu_words": 0.230,
        "bleu_sents": 0.241,
        "sim_words": 0.873,
        "sim_sents": 0.911,
        "taskB": 0.564,
        "total": 0.667,
    },
    {
        "name": "CCL25 rank7 Qwen2.5-14B QLoRA",
        "taskA_emo": 0.847,
        "bleu_words": 0.306,
        "bleu_sents": 0.275,
        "sim_words": 0.880,
        "sim_sents": 0.867,
        "taskB": 0.582,
        "total": 0.7147,
    },
]


def taskB_score(bleu_words: float, bleu_sents: float, sim_words: float, sim_sents: float) -> float:
    return 0.5 * ((bleu_words + bleu_sents) / 2) + 0.5 * ((sim_words + sim_sents) / 2)


def total_score(taskA: float, taskB: float) -> float:
    return 0.5 * taskA + 0.5 * taskB


def assert_published_aggregation(tol: float = 2e-3) -> list[dict[str, Any]]:
    """用两组公开分数回归验证聚合公式。返回每组的复算结果。"""
    results = []
    for row in PUBLISHED_ROWS:
        got_b = taskB_score(
            row["bleu_words"], row["bleu_sents"], row["sim_words"], row["sim_sents"]
        )
        got_total = total_score(row["taskA_emo"], got_b)
        if abs(got_b - row["taskB"]) > tol:
            raise AssertionError(
                f"聚合公式回归失败[{row['name']}]: taskB 复算 {got_b:.4f} != 公布 {row['taskB']}"
            )
        if abs(got_total - row["total"]) > tol:
            raise AssertionError(
                f"聚合公式回归失败[{row['name']}]: 总分复算 {got_total:.4f} != 公布 {row['total']}"
            )
        results.append(
            {
                "name": row["name"],
                "taskB_recomputed": round(got_b, 4),
                "taskB_published": row["taskB"],
                "total_recomputed": round(got_total, 4),
                "total_published": row["total"],
            }
        )
    return results


# ---------------------------------------------------------------- BLEU


def _sacrebleu_version() -> str:
    try:
        import sacrebleu

        return sacrebleu.__version__
    except Exception:
        return "unknown"


def compute_bleu(
    preds: Sequence[str], refs: Sequence[str], tokenize: str = "zh", use_effective_order: bool = False
) -> dict[str, Any]:
    """语料级 BLEU，返回 0–1 的分数与可复现 signature。"""
    from sacrebleu.metrics import BLEU

    if not preds:
        return {"score": 0.0, "signature": None, "n": 0}
    bleu = BLEU(tokenize=tokenize, effective_order=use_effective_order)
    result = bleu.corpus_score(list(preds), [list(refs)])
    return {
        "score": round(result.score / 100.0, 4),
        "signature": str(bleu.get_signature()),
        "n": len(preds),
    }


def compute_chrf(
    preds: Sequence[str], refs: Sequence[str], word_order: int = 0
) -> dict[str, Any]:
    from sacrebleu.metrics import CHRF

    if not preds:
        return {"score": 0.0, "signature": None, "n": 0}
    chrf = CHRF(word_order=word_order)
    result = chrf.corpus_score(list(preds), [list(refs)])
    return {
        "score": round(result.score / 100.0, 4),
        "signature": str(chrf.get_signature()),
        "n": len(preds),
    }


def compute_ter(preds: Sequence[str], refs: Sequence[str]) -> dict[str, Any]:
    from sacrebleu.metrics import TER

    if not preds:
        return {"score": 0.0, "signature": None, "n": 0}
    ter = TER()
    result = ter.corpus_score(list(preds), [list(refs)])
    return {
        "score": round(result.score / 100.0, 4),
        "signature": str(ter.get_signature()),
        "n": len(preds),
    }


def compute_bleu_confidence(
    preds: Sequence[str], refs: Sequence[str], tokenize: str = "zh", n_bootstrap: int = 1000
) -> dict[str, Any]:
    """bootstrap 置信区间（sacreBLEU 内置实现）。"""
    from sacrebleu.metrics import BLEU

    if not preds:
        return {}
    bleu = BLEU(tokenize=tokenize)
    result = bleu.corpus_score(list(preds), [list(refs)], n_bootstrap=n_bootstrap)
    return {
        "score": round(result.score / 100.0, 4),
        "ci95": [round(v / 100.0, 4) for v in (result._score_ci_low, result._score_ci_high)]
        if hasattr(result, "_score_ci_low")
        else None,
        "signature": str(bleu.get_signature()),
    }


# ---------------------------------------------------------------- BERTScore

_BERT_CACHE: dict[str, Any] = {}


def patch_bertscore_compat() -> str:
    """兼容 transformers v5 的空串分支。

    bert_score<=0.3.12 的 `utils.sent_encode` 在句子为空串时调用
    `tokenizer.build_inputs_with_special_tokens([])`；transformers v5 已移除该
    方法（slow tokenizer 不再暴露），一旦模型对某个词条/诗句漏答产生空预测，
    BERTScore 就会直接抛 AttributeError。

    这里只拦截空串分支，并用行为等价的写法替代：
    BERT 系列的 `build_inputs_with_special_tokens([])` == `[CLS] [SEP]`，
    而 `tokenizer.encode("", add_special_tokens=True)` 恰好产出同一组 token id，
    因此补丁不改变任何非空预测的打分结果，也不改变空预测在旧版本下的得分。
    """
    import bert_score.utils as bsu

    if getattr(bsu, "_mcode_compat_patched", False):
        return "already-patched"

    original = bsu.sent_encode

    def sent_encode_compat(tokenizer, sent):
        if isinstance(sent, str) and sent.strip() == "":
            if hasattr(tokenizer, "build_inputs_with_special_tokens"):
                return original(tokenizer, sent)
            try:
                return tokenizer.encode(
                    "",
                    add_special_tokens=True,
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                )
            except Exception:  # pragma: no cover - 兜底：极端 tokenizer 行为
                return [tokenizer.cls_token_id, tokenizer.sep_token_id]
        return original(tokenizer, sent)

    bsu.sent_encode = sent_encode_compat
    bsu._mcode_compat_patched = True
    return "patched-empty-branch"


def compute_bertscore(
    preds: Sequence[str],
    refs: Sequence[str],
    device: str = "cpu",
    rescale: bool = False,
    batch_size: int = 64,
) -> dict[str, Any]:
    """中文 BERTScore。lang='zh' 对应 bert-base-chinese。"""
    if not preds:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "n": 0}
    import bert_score

    patch_bertscore_compat()

    key = f"{device}|{rescale}|{batch_size}"
    if key not in _BERT_CACHE:
        _BERT_CACHE[key] = bert_score.BERTScorer(
            lang="zh", rescale_with_baseline=rescale, batch_size=batch_size, device=device
        )
    scorer = _BERT_CACHE[key]
    P, R, F = scorer.score(list(preds), list(refs))
    return {
        "f1": round(float(F.mean()), 4),
        "precision": round(float(P.mean()), 4),
        "recall": round(float(R.mean()), 4),
        "hash": str(scorer.hash),
        "n": len(preds),
    }


# ---------------------------------------------------------------- task1 评分


def score_task1(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    device: str = "cpu",
    with_bert: bool = True,
    with_sensitivity: bool = True,
) -> dict[str, Any]:
    by_idx = {p.get("idx"): p for p in predictions}

    word_preds: list[str] = []
    word_refs: list[str] = []
    sent_preds: list[str] = []
    sent_refs: list[str] = []
    emotion_pairs: list[tuple[str, str]] = []
    word_f1s: list[float] = []
    sent_covs: list[float] = []

    for gold in gold_records:
        pred = by_idx.get(gold.get("idx"))
        if pred is None:
            continue
        pw = pred.get("ans_qa_words") or {}
        ps = pred.get("ans_qa_sents") or {}
        for w, ref in (gold.get("ans_qa_words") or {}).items():
            p = str(pw.get(w, ""))
            word_preds.append(p)
            word_refs.append(ref)
            word_f1s.append(token_f1(p, ref))
        for s, ref in (gold.get("ans_qa_sents") or {}).items():
            p = str(ps.get(s, ""))
            sent_preds.append(p)
            sent_refs.append(ref)
            sent_covs.append(semantic_coverage(p, ref))
        gold_letter = str(gold.get("choose_id", "")).upper()
        pred_letter = str(pred.get("choose_id", "")).strip().upper()
        emotion_pairs.append((gold_letter, pred_letter if pred_letter else "NONE"))

    bleu_words = compute_bleu(word_preds, word_refs, tokenize="zh")
    bleu_sents = compute_bleu(sent_preds, sent_refs, tokenize="zh")
    bert_words = (
        compute_bertscore(word_preds, word_refs, device=device) if with_bert else {"f1": 0.0, "precision": 0.0, "recall": 0.0, "n": 0}
    )
    bert_sents = (
        compute_bertscore(sent_preds, sent_refs, device=device) if with_bert else {"f1": 0.0, "precision": 0.0, "recall": 0.0, "n": 0}
    )

    emotion = confusion_metrics(emotion_pairs)

    out: dict[str, Any] = {
        "counts": {
            "words": len(word_preds),
            "sentences": len(sent_preds),
            "emotion": len(emotion_pairs),
        },
        # 覆盖度自证：预测条数 / 金标条数 / 实际配上的条数。
        # 三个数写进产物，任何「拿错金标去配预测」的问题都会立刻暴露。
        "coverage": {
            "n_predictions": len(predictions),
            "n_gold_records": len(gold_records),
            "n_matched_records": len(emotion_pairs),
        },
        "bleu_words": bleu_words["score"],
        "bleu_sents": bleu_sents["score"],
        "sim_words": bert_words["f1"],
        "sim_sents": bert_sents["f1"],
        "emo_acc": emotion["accuracy"],
        "word_score": round((bleu_words["score"] + bert_words["f1"]) / 2, 4),
        "sent_score": round((bleu_sents["score"] + bert_sents["f1"]) / 2, 4),
        "signatures": {
            "bleu_words": bleu_words["signature"],
            "bleu_sents": bleu_sents["signature"],
            "bert_words": bert_words.get("hash"),
            "bert_sents": bert_sents.get("hash"),
        },
        "detail": {
            "bertscore_words": bert_words,
            "bertscore_sents": bert_sents,
            "emotion": emotion,
            "word_key_token_f1": round(sum(word_f1s) / len(word_f1s), 4) if word_f1s else 0.0,
            "sentence_semantic_coverage": round(sum(sent_covs) / len(sent_covs), 4) if sent_covs else 0.0,
            "rouge_words": {
                "rouge1": round(sum(rouge_n(p, r, 1) for p, r in zip(word_preds, word_refs)) / len(word_preds), 4)
                if word_preds
                else 0.0,
                "rouge2": round(sum(rouge_n(p, r, 2) for p, r in zip(word_preds, word_refs)) / len(word_preds), 4)
                if word_preds
                else 0.0,
                "rougeL": round(sum(rouge_l(p, r) for p, r in zip(word_preds, word_refs)) / len(word_preds), 4)
                if word_preds
                else 0.0,
            },
            "rouge_sents": {
                "rouge1": round(sum(rouge_n(p, r, 1) for p, r in zip(sent_preds, sent_refs)) / len(sent_preds), 4)
                if sent_preds
                else 0.0,
                "rouge2": round(sum(rouge_n(p, r, 2) for p, r in zip(sent_preds, sent_refs)) / len(sent_preds), 4)
                if sent_preds
                else 0.0,
                "rougeL": round(sum(rouge_l(p, r) for p, r in zip(sent_preds, sent_refs)) / len(sent_preds), 4)
                if sent_preds
                else 0.0,
            },
            "chrf_words": compute_chrf(word_preds, word_refs),
            "chrfpp_words": compute_chrf(word_preds, word_refs, word_order=2),
            "chrf_sents": compute_chrf(sent_preds, sent_refs),
            "chrfpp_sents": compute_chrf(sent_preds, sent_refs, word_order=2),
            "ter_sents": compute_ter(sent_preds, sent_refs),
        },
    }

    if with_sensitivity:
        out["sensitivity"] = {
            "bleu_words_jieba": compute_bleu(word_preds, word_refs, tokenize="zh", use_effective_order=True),
            "bleu_words_word_level": _bleu_jieba(word_preds, word_refs),
            "bleu_sents_word_level": _bleu_jieba(sent_preds, sent_refs),
        }
        if with_bert:
            out["sensitivity"]["sim_words_rescaled"] = compute_bertscore(
                word_preds, word_refs, device=device, rescale=True
            )["f1"]
            out["sensitivity"]["sim_sents_rescaled"] = compute_bertscore(
                sent_preds, sent_refs, device=device, rescale=True
            )["f1"]

    out["Task1_score"] = round(
        (out["word_score"] + out["sent_score"] + out["emo_acc"]) / 3, 4
    )
    return out


def _bleu_jieba(preds: Sequence[str], refs: Sequence[str]) -> dict[str, Any]:
    """jieba 词级切分的 BLEU，作为分词敏感性对照。"""
    from sacrebleu.metrics import BLEU

    if not preds:
        return {"score": 0.0, "signature": None, "n": 0}
    try:
        import jieba
    except Exception:
        return {"score": None, "signature": None, "n": 0}
    tok = lambda s: " ".join(jieba.lcut(s))  # noqa: E731
    bleu = BLEU(tokenize="none", effective_order=True)
    result = bleu.corpus_score([tok(p) for p in preds], [[tok(r) for r in refs]])
    return {
        "score": round(result.score / 100.0, 4),
        "signature": str(bleu.get_signature()),
        "n": len(preds),
    }


# ---------------------------------------------------------------- task2 评分


def score_task2(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    device: str = "cpu",
    with_bert: bool = True,
    answer_refs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """评 task2。

    `answer_refs`：参考答案代理 {idx: 参考答案文本}。官方测试集的参考答案私有持有，
    我们的人工标注只有 flag + reason（一句话注解）。传入代理后，
    答案相似度才有可解释的值；不传则只评 flag，并在产物里显式标注答案不可评。
    """
    by_idx = {p.get("idx"): p for p in predictions}
    pairs: list[tuple[str, str]] = []
    answer_preds: list[str] = []
    answer_refs_list: list[str] = []
    n_ref_from_proxy = 0

    for gold in gold_records:
        pred = by_idx.get(gold.get("idx"))
        if pred is None:
            continue
        gflag = int(gold.get("flag", 0))
        pflag = pred.get("flag")
        pflag = int(pflag) if pflag in (0, 1) else -1
        pairs.append((str(gflag), str(pflag)))
        if gflag == 1 and pflag == 1:
            ref = str(gold.get("answer", ""))
            src = "gold"
            if not ref and answer_refs:
                ref = str(answer_refs.get(str(gold.get("idx")), ""))
                src = "annotation_proxy"
            if ref:
                hyp = str(pred.get("answer", ""))
                if src == "annotation_proxy":
                    n_ref_from_proxy += 1
                answer_preds.append(hyp)
                answer_refs_list.append(ref)

    flag = confusion_metrics(pairs)
    tp = sum(1 for g, p in pairs if g == "1" and p == "1")
    fp = sum(1 for g, p in pairs if g == "0" and p == "1")
    fn = sum(1 for g, p in pairs if g == "1" and p == "0")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    bert = (
        compute_bertscore(answer_preds, answer_refs_list, device=device)
        if with_bert and answer_preds
        else {"f1": 0.0, "precision": 0.0, "recall": 0.0, "n": 0}
    )

    out = {
        "counts": {
            "total": len(pairs),
            "answers_compared": len(answer_preds),
            "n_ref_from_annotation_proxy": n_ref_from_proxy,
        },
        # 覆盖度自证（同 task1）
        "coverage": {
            "n_predictions": len(predictions),
            "n_gold_records": len(gold_records),
            "n_matched_records": len(pairs),
        },
        "flag_acc": flag["accuracy"],
        "flag_precision": round(prec, 4),
        "flag_recall": round(rec, 4),
        "flag_f1": round(f1, 4),
        "answer_bertscore": bert["f1"],
        "answer_bertscore_detail": bert,
        "flag_detail": flag,
        "Task2_score": round((flag["accuracy"] + bert["f1"]) / 2, 4),
    }
    if not answer_preds:
        # 没有可比对的答案条目时必须说清楚原因，否则 Task2_score = flag_acc/2
        # 会被误读成「模型答案质量差」，而实际是「尺子缺了参考答案」。
        out["answer_unavailable_reason"] = (
            "无可比对的答案条目：官方参考答案私有持有，人工标注只含 flag + reason；"
            "如需答案相似度请用 --answer-refs 提供参考答案代理。"
        )
    return out


def score_task2_uncertain(
    predictions: list[dict[str, Any]],
    label_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """在 125 条人工标注上分别给出含与不含 uncertain 档的 flag 准确率。"""
    by_idx = {p.get("idx"): p for p in predictions}
    strict_pairs: list[tuple[str, str]] = []
    loose_pairs: list[tuple[str, str]] = []
    for rec in label_records:
        pred = by_idx.get(rec.get("idx"))
        if pred is None:
            continue
        gflag = int(rec.get("flag", 0))
        pflag = pred.get("flag")
        pflag = int(pflag) if pflag in (0, 1) else -1
        strict_pairs.append((str(gflag), str(pflag)))
        if not rec.get("uncertain"):
            loose_pairs.append((str(gflag), str(pflag)))
    return {
        "n_all": len(strict_pairs),
        "n_without_uncertain": len(loose_pairs),
        "flag_acc_all": confusion_metrics(strict_pairs)["accuracy"],
        "flag_acc_without_uncertain": confusion_metrics(loose_pairs)["accuracy"],
    }


# ---------------------------------------------------------------- 汇总


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    t1 = payload.get("task1")
    t2 = payload.get("task2")
    out: dict[str, Any] = {}
    # task1 可能整体不可评（测试集没有 ans_* 金标），此时只报 task2 并标注原因
    if t1 and t1.get("available", True):
        out["Task1_score"] = t1["Task1_score"]
        out["word_score"] = t1["word_score"]
        out["sent_score"] = t1["sent_score"]
        out["emo_acc"] = t1["emo_acc"]
    elif t1 and not t1.get("available", True):
        out["Task1_score"] = None
        out["Task1_unavailable_reason"] = t1.get("reason", "")
    if t2:
        out["Task2_score"] = t2["Task2_score"]
        out["flag_acc"] = t2["flag_acc"]
        out["answer_bertscore"] = t2["answer_bertscore"]
    if t1 and t2 and t1.get("available", True):
        out["Score_2task"] = round((out["Task1_score"] + out["Task2_score"]) / 2, 4)
    elif t1 and not t1.get("available", True):
        out["Score_2task"] = None
        out["Score_2task_unavailable_reason"] = "task1 无金标，无法聚合"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="评测打分")
    ap.add_argument("--pred", required=True, help="预测文件，含 task1/task2 两个数组")
    ap.add_argument("--gold-task1", default=str(ARTIFACTS_DIR / "dev_task1.json"))
    ap.add_argument("--gold-task2", default=str(ARTIFACTS_DIR / "dev_task2.json"))
    ap.add_argument("--labels-task2", default=str(ARTIFACTS_DIR / "task2_labels.json"))
    ap.add_argument(
        "--answer-refs",
        default="",
        help=(
            "参考答案代理文件（JSON，含 refs: {idx: 参考答案}）。"
            "官方测试集参考答案私有持有；不传则测试集 task2 只评 flag，"
            "答案相似度会被记为 0 并标注不可评原因。"
        ),
    )
    ap.add_argument(
        "--split",
        default="dev",
        choices=["dev", "test"],
        help=(
            "dev：验证集（task1/task2 都有金标）；"
            "test：官方测试集——task1 **没有 ans_* 金标，本地不可评**，"
            "task2 用 125 条人工标注（轨道 B）评"
        ),
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-bert", action="store_true", help="跳过 BERTScore（仅用于快速冒烟）")
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    regression = assert_published_aggregation()
    LOG.info("官方聚合公式回归断言通过（%d 组公开分数）", len(regression))

    pred_path = Path(args.pred)
    preds = json.loads(pred_path.read_text(encoding="utf-8"))
    if isinstance(preds, list):
        preds = {"task1": preds}

    payload: dict[str, Any] = {
        "pred_file": str(pred_path),
        "device": args.device,
        "split": args.split,
        "sacrebleu_version": _sacrebleu_version(),
        "aggregation_regression": regression,
    }

    if args.split == "test":
        # 官方测试集的 task1 **没有任何 ans_* 金标**（参考答案由主办方私有持有），
        # 所以本地无法给 task1 打分。这里明确标记为不可评，**绝不能拿验证集金标
        # 去配测试集预测**——两者的 idx 空间虽然重叠，但根本不是同一批数据。
        payload["task1"] = {
            "available": False,
            "reason": (
                "官方 test_task1.json 不含 ans_qa_words / ans_qa_sents / choose_id，"
                "参考答案由主办方私有持有，本地无法评测 task1；"
                "task1 的结论性分数来自验证集（轨道 A）。"
            ),
            "n_predictions": len(preds.get("task1") or []),
        }
    elif preds.get("task1"):
        gold1 = json.loads(Path(args.gold_task1).read_text(encoding="utf-8"))
        records = gold1["records"] if isinstance(gold1, dict) else gold1
        payload["task1"] = score_task1(
            preds["task1"],
            records,
            device=args.device,
            with_bert=not args.no_bert,
            with_sensitivity=not args.no_sensitivity,
        )

    if preds.get("task2"):
        answer_refs_map: dict[str, str] = {}
        if args.answer_refs:
            ref_path = Path(args.answer_refs)
            if ref_path.exists():
                blob = json.loads(ref_path.read_text(encoding="utf-8"))
                answer_refs_map = blob.get("refs", blob) if isinstance(blob, dict) else {}
                LOG.info(
                    "载入参考答案代理 %s（%d 条）", ref_path.name, len(answer_refs_map)
                )
            else:
                LOG.warning("参考答案代理文件不存在：%s", ref_path)

        if args.split == "test":
            # 测试集 task2 的金标 = 我们对 125 条的人工标注（轨道 B）
            labels_path = Path(args.labels_task2)
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            payload["task2"] = score_task2(
                preds["task2"],
                labels["records"],
                device=args.device,
                with_bert=not args.no_bert,
                answer_refs=answer_refs_map,
            )
            payload["task2"]["gold_source"] = "artifacts/task2_labels.json（125 条人工标注）"
            if answer_refs_map:
                payload["task2"]["answer_ref_source"] = (
                    "人工标注 reason 作参考答案代理（官方参考答案私有；"
                    "绝对值与轨道 A 不可比，仅用于系统间横向对比）"
                )
            payload["task2"]["trackB_flag_on_125"] = score_task2_uncertain(
                preds["task2"], labels["records"]
            )
        else:
            gold2 = json.loads(Path(args.gold_task2).read_text(encoding="utf-8"))
            payload["task2"] = score_task2(
                preds["task2"],
                gold2["dev"],
                device=args.device,
                with_bert=not args.no_bert,
                answer_refs=answer_refs_map,
            )
            labels_path = Path(args.labels_task2)
            if labels_path.exists():
                labels = json.loads(labels_path.read_text(encoding="utf-8"))
                payload["task2"]["trackB_flag_on_125"] = score_task2_uncertain(
                    preds["task2"], labels["records"]
                )

    payload["summary"] = summarize(payload)
    out = Path(args.out) if args.out else REPORT_DIR / f"metrics_{pred_path.stem}.json"
    write_json(out, payload, force=args.force)
    LOG.info("指标汇总: %s", json.dumps(payload["summary"], ensure_ascii=False))
    LOG.info("已写入 %s", out)


if __name__ == "__main__":
    main()
