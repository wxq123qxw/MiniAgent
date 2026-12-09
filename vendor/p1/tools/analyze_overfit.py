"""按金标长度分层，分析 task1 生成型指标在零样本 / LoRA 各组上的表现。

要回答的问题：
  1. 微调强度增大时，task1 生成子任务（字词/诗句）为什么回落？——是过拟合还是被金标质量卡住？
  2. 自建验证集的 Task1 分数天花板在哪？——短金标（如「深 → 暗淡」）是否是结构性瓶颈？

分层口径与报告第 5.2 节一致：<4 字 / 4–7 字 / ≥8 字。

用法：
    python tools/analyze_overfit.py                    # 表格输出
    python tools/analyze_overfit.py --markdown         # Markdown 表格
    python tools/analyze_overfit.py --json out.json    # 同时落盘明细
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import token_f1  # noqa: E402

ART = ROOT / "artifacts"
PRED_DIR = ROOT / "preds"

# 标签 → 预测文件标签（兼容服务器 preds/<tag>/predictions.json 与本地 preds/<tag>_predictions.json）
GROUPS = [
    ("零样本", "zero_shot"),
    ("LoRA A", "lora_A"),
    ("LoRA B", "lora_B"),
    ("LoRA C", "lora_C"),
]


def find_pred_file(tag: str) -> Path | None:
    for cand in (PRED_DIR / tag / "predictions.json", PRED_DIR / f"{tag}_predictions.json"):
        if cand.exists():
            return cand
    return None

STRATA = [
    ("<4 字", 0, 3),
    ("4–7 字", 4, 7),
    ("≥8 字", 8, 10 ** 6),
]


def stratum_of(n: int) -> str:
    for name, lo, hi in STRATA:
        if lo <= n <= hi:
            return name
    return "≥8 字"


def collect(gold: list[dict], preds: list[dict]) -> list[tuple[str, str, str]]:
    """返回 (分层, 预测, 金标) 三元组列表（字词级）。"""
    by_idx = {p.get("idx"): p for p in preds}
    out = []
    for g in gold:
        p = by_idx.get(g.get("idx"))
        if p is None:
            continue
        pw = p.get("ans_qa_words") or {}
        for w, ref in (g.get("ans_qa_words") or {}).items():
            out.append((stratum_of(len(str(ref))), str(pw.get(w, "")), str(ref)))
    return out


def corpus_bleu(pairs: list[tuple[str, str]]) -> float:
    """按语料级 sacreBLEU 算一层（与官方口径一致，不是逐条平均）。

    sacreBLEU 原始分制是 0–100，这里统一换算成 0–1 小数，
    与 reports/metrics_*.json 里的字段保持同一量纲。
    """
    if not pairs:
        return 0.0
    import sacrebleu

    preds = [p for p, _ in pairs]
    refs = [[r for _, r in pairs]]
    return sacrebleu.corpus_bleu(preds, refs, tokenize="zh").score / 100.0


def bert_f1(pairs: list[tuple[str, str]], device: str = "cpu") -> float:
    if not pairs:
        return 0.0
    from score import compute_bertscore

    preds = [p for p, _ in pairs]
    refs = [r for _, r in pairs]
    return compute_bertscore(preds, refs, device=device)["f1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    gold = json.loads((ART / "dev_task1.json").read_text(encoding="utf-8"))["records"]

    rows = []
    detail = {}
    for label, tag in GROUPS:
        p = find_pred_file(tag)
        if p is None:
            print(f"[跳过] 缺少预测文件：{tag}")
            continue
        preds = json.loads(p.read_text(encoding="utf-8"))["task1"]
        items = collect(gold, preds)
        per_stratum = {}
        for sname, _, _ in STRATA:
            sub = [(pr, rf) for st, pr, rf in items if st == sname]
            if not sub:
                continue
            per_stratum[sname] = {
                "n": len(sub),
                "bleu": round(corpus_bleu(sub), 4),
                "bert_f1": round(bert_f1(sub, args.device), 4),
                "token_f1": round(sum(token_f1(pr, rf) for pr, rf in sub) / len(sub), 4),
                "avg_ref_len": round(sum(len(rf) for _, rf in sub) / len(sub), 2),
                # 决定性变量：预测长度。官方 BLEU 不做长度归一化，
                # 模型输出长度一旦与参考长度错位，分数就会系统性漂移。
                "avg_pred_len": round(sum(len(pr) for pr, _ in sub) / len(sub), 2),
            }
        detail[label] = per_stratum
        rows.append((label, per_stratum))

    # ---- 第二张表：短金标的拖累量化 ----
    # 验证集 27.6% 的字词金标短于 4 字（如「深 → 暗淡」）。
    # 官方 BLEU 不做长度归一化，这类金标把语料级 BLEU 系统性压低。
    # 这里做一次「剔除 <4 字金标」的对照，量化这部分拖累有多大。
    drop_rows = []
    for label, tag in GROUPS:
        p = find_pred_file(tag)
        if p is None:
            continue
        preds = json.loads(p.read_text(encoding="utf-8"))["task1"]
        items = collect(gold, preds)
        full = [(pr, rf) for _, pr, rf in items]
        kept = [(pr, rf) for _, pr, rf in items if len(rf) >= 4]
        row = [label, str(len(full)), str(len(kept))]
        for name, sub in (("full", full), ("kept", kept)):
            row += [f"{corpus_bleu(sub):.4f}", f"{bert_f1(sub, args.device):.4f}"]
        row += [f"{(corpus_bleu(kept) / corpus_bleu(full) - 1) * 100:.1f}%"
                if corpus_bleu(full) else "-"]
        drop_rows.append(row)

    # ---- 输出 ----
    header = ["组别", "分层", "n", "金标均长", "预测均长", "BLEU", "BERTScore", "关键义素F1"]
    table = [header]
    for label, per in rows:
        for sname in [s[0] for s in STRATA]:
            if sname not in per:
                continue
            d = per[sname]
            table.append([label, sname, str(d["n"]), str(d["avg_ref_len"]),
                          str(d["avg_pred_len"]),
                          f"{d['bleu']:.4f}", f"{d['bert_f1']:.4f}", f"{d['token_f1']:.4f}"])

    if args.markdown:
        print("| " + " | ".join(table[0]) + " |")
        print("|" + "|".join(["---"] * len(table[0])) + "|")
        for r in table[1:]:
            print("| " + " | ".join(r) + " |")
    else:
        widths = [max(len(str(r[i])) for r in table) for i in range(len(table[0]))]
        for r in table:
            print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))

    if drop_rows:
        dh = ["组别", "全量n", "剔除后n", "BLEU全量", "sim全量", "BLEU剔除后", "sim剔除后", "BLEU增幅"]
        if args.markdown:
            print()
            print("| " + " | ".join(dh) + " |")
            print("|" + "|".join(["---"] * len(dh)) + "|")
            for r in drop_rows:
                print("| " + " | ".join(r) + " |")
        else:
            print()
            widths = [max(len(str(r[i])) for r in drop_rows + [dh]) for i in range(len(dh))]
            for r in [dh] + drop_rows:
                print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n明细已写入 {out}")


if __name__ == "__main__":
    main()
