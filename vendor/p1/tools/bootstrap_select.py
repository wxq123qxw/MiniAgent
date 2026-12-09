"""配对 bootstrap：验证集上各 LoRA 组之间的分差是否显著。

背景：验证集只有 31 首诗 / 20 条 task2 记录，单条 task2 记录就值 5% 的 flag_acc。
      单看 Score_2task 的点估计（A 0.7253 / B 0.7466，差 0.0213）无法判断这是真实提升还是噪声。
      本脚本用**配对** bootstrap（各组共用同一批重采样下标）给出：
        - 每组 Score_2task 的 95% 置信区间
        - 组间差值的 95% 置信区间
        - P(甲 > 乙)

实现要点（与 src/score.py 口径严格一致）：
  - BLEU 是语料级 sacreBLEU，每次重采样后重算；
  - BERTScore 语料分 = 逐条 F1 的均值（bert_score 的 corpus 分就是这个口径），
    所以预计算逐条 F1 后按重采样求均值即为精确复现；
  - 情感准确率逐首计算后按重采样求均值；
  - task2 的答案 BERTScore 只统计「金标 flag=1 且预测 flag=1 且金标答案非空」的条目，
    该子集随组而异，因此逐组预计算。

用法：
    python tools/bootstrap_select.py
    python tools/bootstrap_select.py --n 2000 --json reports/bootstrap_select.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ART = ROOT / "artifacts"
PRED_DIR = ROOT / "preds"

GROUPS = [
    ("零样本", "zero_shot"),
    ("LoRA A", "lora_A"),
    ("LoRA B", "lora_B"),
    ("LoRA C", "lora_C"),
]


def find_pred_file(tag: str) -> Path | None:
    """兼容两种目录布局：

    - 服务器：preds/<tag>/predictions.json
    - 本地归档：preds/<tag>_predictions.json
    """
    for cand in (PRED_DIR / tag / "predictions.json", PRED_DIR / f"{tag}_predictions.json"):
        if cand.exists():
            return cand
    return None


# ------------------------------------------------------------------ 数据准备


def load_task1_items(gold: list[dict], preds: list[dict], scorer) -> dict:
    """把 task1 摊平成「按首聚合」的逐条数组。"""
    by_idx = {p.get("idx"): p for p in preds}
    poems = []
    for g in gold:
        p = by_idx.get(g.get("idx"))
        if p is None:
            continue
        pw = p.get("ans_qa_words") or {}
        ps = p.get("ans_qa_sents") or {}
        words = [(str(pw.get(w, "")), str(ref)) for w, ref in (g.get("ans_qa_words") or {}).items()]
        sents = [(str(ps.get(s, "")), str(ref)) for s, ref in (g.get("ans_qa_sents") or {}).items()]
        gold_letter = str(g.get("choose_id", "")).upper()
        pred_letter = str(p.get("choose_id", "")).strip().upper()
        emo_ok = 1.0 if (pred_letter and pred_letter == gold_letter) else 0.0
        poems.append({
            "words": words,
            "sents": sents,
            "word_f1": scorer(words),
            "sent_f1": scorer(sents),
            "emo_ok": emo_ok,
        })
    return {"poems": poems}


def load_task2_items(gold: list[dict], preds: list[dict], scorer) -> dict:
    by_idx = {p.get("idx"): p for p in preds}
    items = []
    answer_pairs, answer_slot = [], []
    for g in gold:
        p = by_idx.get(g.get("idx"))
        if p is None:
            continue
        gflag = int(g.get("flag", 0))
        pflag = p.get("flag")
        pflag = int(pflag) if pflag in (0, 1) else -1
        ref = str(g.get("answer", ""))
        hyp = str(p.get("answer", ""))
        slot = None
        if gflag == 1 and pflag == 1 and ref:
            answer_pairs.append((hyp, ref))
            slot = len(answer_pairs) - 1
        items.append({"flag_ok": 1.0 if gflag == pflag else 0.0, "ans_slot": slot})
        answer_slot.append(slot)

    # 一次性算完所有答案的逐条 F1，再回填（避免逐条调用）
    f1s = scorer(answer_pairs)
    for it, slot in zip(items, answer_slot):
        it["ans_f1"] = f1s[slot] if slot is not None else None
    return {"items": items}


# ------------------------------------------------------------------ 单次评分


def score_task1(poems: list[dict], idxs: list[int]) -> float:
    from sacrebleu.metrics import BLEU

    bleu = BLEU(tokenize="zh", effective_order=True)
    words, w_f1, sents, s_f1, emo = [], [], [], [], []
    for i in idxs:
        po = poems[i]
        words.extend(po["words"])
        w_f1.extend(po["word_f1"])
        sents.extend(po["sents"])
        s_f1.extend(po["sent_f1"])
        emo.append(po["emo_ok"])

    def _bleu(pairs):
        if not pairs:
            return 0.0
        r = bleu.corpus_score([p for p, _ in pairs], [[r for _, r in pairs]])
        return r.score / 100.0

    word_score = (_bleu(words) + (sum(w_f1) / len(w_f1) if w_f1 else 0.0)) / 2
    sent_score = (_bleu(sents) + (sum(s_f1) / len(s_f1) if s_f1 else 0.0)) / 2
    emo_acc = (sum(emo) / len(emo)) if emo else 0.0
    return (word_score + sent_score + emo_acc) / 3


def score_task2(items: list[dict], idxs: list[int]) -> float:
    flags, ans = [], []
    for i in idxs:
        it = items[i]
        flags.append(it["flag_ok"])
        if it["ans_f1"] is not None:
            ans.append(it["ans_f1"])
    flag_acc = (sum(flags) / len(flags)) if flags else 0.0
    ans_bs = (sum(ans) / len(ans)) if ans else 0.0
    return (flag_acc + ans_bs) / 2


# ------------------------------------------------------------------ BERTScore


class BertPerItem:
    """复用一个 BERTScorer 实例，批量算逐条 F1（语料分 = 逐条 F1 的均值）。"""

    def __init__(self, device: str = "cpu"):
        import bert_score

        from score import patch_bertscore_compat

        patch_bertscore_compat()
        self._bt = bert_score
        self._scorer = bert_score.BERTScorer(lang="zh", device=device)

    def f1(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        _, _, F = self._scorer.score([p for p, _ in pairs], [r for _, r in pairs])
        return [float(x) for x in F]


# ------------------------------------------------------------------ 主流程


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="bootstrap 次数")
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    bert = BertPerItem(args.device)

    def scorer(pairs):
        return bert.f1(pairs)

    gold1 = json.loads((ART / "dev_task1.json").read_text(encoding="utf-8"))["records"]
    gold2 = json.loads((ART / "dev_task2.json").read_text(encoding="utf-8"))["dev"]

    data = {}
    for label, tag in GROUPS:
        p = find_pred_file(tag)
        if p is None:
            print(f"[跳过] {label}: 缺少预测文件（{tag}）")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        data[label] = {
            "t1": load_task1_items(gold1, d["task1"], scorer),
            "t2": load_task2_items(gold2, d["task2"], scorer),
        }
        print(f"[载入] {label}: task1 {len(data[label]['t1']['poems'])} 首 / "
              f"task2 {len(data[label]['t2']['items'])} 条")

    labels = list(data)
    n_poems = len(data[labels[0]]["t1"]["poems"])
    n_items = len(data[labels[0]]["t2"]["items"])
    print(f"bootstrap: n={args.n}, 重采样单位: {n_poems} 首诗 / {n_items} 条 task2\n")

    # ---- 自证：不重采样时，本脚本必须精确复现 src/score.py 的点估计 ----
    print("=== 自证：恒等重采样下的点估计 vs reports/metrics_*.json ===")
    ident1 = list(range(n_poems))
    ident2 = list(range(n_items))
    verify = {}
    for lb in labels:
        t1 = score_task1(data[lb]["t1"]["poems"], ident1)
        t2 = score_task2(data[lb]["t2"]["items"], ident2)
        mine = (t1 + t2) / 2
        ref = None
        tag = "zero_shot" if lb == "零样本" else lb.replace("LoRA ", "lora_")
        mp = ROOT / "reports" / f"metrics_{tag}.json"
        if mp.exists():
            ref = json.loads(mp.read_text(encoding="utf-8")).get("summary", {}).get("Score_2task")
        verify[lb] = {"mine": round(mine, 4), "score_py": ref}
        flag = "OK" if (ref is not None and abs(mine - ref) < 0.005) else ("—" if ref is None else "不一致!")
        print(f"  {lb:<10} 本脚本={mine:.4f}  score.py={ref}  {flag}")
    print()

    rng = random.Random(args.seed)
    samples = {lb: [] for lb in labels}
    for _ in range(args.n):
        idx1 = [rng.randrange(n_poems) for _ in range(n_poems)]
        idx2 = [rng.randrange(n_items) for _ in range(n_items)]
        for lb in labels:
            t1 = score_task1(data[lb]["t1"]["poems"], idx1)
            t2 = score_task2(data[lb]["t2"]["items"], idx2)
            samples[lb].append((t1 + t2) / 2)

    def ci(vals):
        s = sorted(vals)
        lo = s[int(0.025 * len(s))]
        hi = s[int(0.975 * len(s)) - 1]
        return lo, hi

    print("=== 各组 Score_2task 的 bootstrap 分布 ===")
    print(f"{'组别':<10}{'均值':>9}{'95%CI 下界':>13}{'95%CI 上界':>13}")
    summary = {}
    for lb in labels:
        v = samples[lb]
        lo, hi = ci(v)
        mean = sum(v) / len(v)
        summary[lb] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
        print(f"{lb:<10}{mean:>9.4f}{lo:>13.4f}{hi:>13.4f}")

    print("\n=== 配对差值（同一批重采样下标） ===")
    print(f"{'对比':<22}{'均值差':>10}{'95%CI 下界':>13}{'95%CI 上界':>13}{'P(左>右)':>11}")
    pairs = {}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            diffs = [x - y for x, y in zip(samples[a], samples[b])]
            lo, hi = ci(diffs)
            p_gt = sum(1 for d in diffs if d > 0) / len(diffs)
            pairs[f"{a} - {b}"] = {
                "mean_diff": round(sum(diffs) / len(diffs), 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "p_left_greater": round(p_gt, 4),
            }
            print(f"{a + ' - ' + b:<22}{sum(diffs)/len(diffs):>10.4f}{lo:>13.4f}{hi:>13.4f}{p_gt:>11.3f}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "n_bootstrap": args.n, "seed": args.seed,
            "unit": {"task1_poems": n_poems, "task2_records": n_items},
            "groups": summary, "pairwise": pairs,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n明细已写入 {out}")


if __name__ == "__main__":
    main()
