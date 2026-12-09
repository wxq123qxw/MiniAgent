"""选型：从三组 LoRA 里挑出要交付的那一组。

选型规则（2026-11-02 修订，修订理由见技术报告第七节）：

  1. 主排序键：验证集 `Score_2task`（官方口径的总分 = (Task1 + Task2) / 2）。
  2. **只有当最优组相对某组的优势在配对 bootstrap 下显著（95% CI 不跨 0）时，
     才认为最优组真的更好**；否则二者视为平局。
  3. 平局（或点估计差 < 0.01）时，取**更简单**的配置（更小 rank / 更少 epoch），
     即奥卡姆剃刀：在 31 首的小验证集上，被噪声带偏去选更重的模型没有收益。

第 2 条是本次修订的核心。原规则只看点估计，B 组比 A 组高 0.0213 就会被选中，
但配对 bootstrap 显示这一差距完全落在噪声内（CI 跨 0，P(A>B)=0.196）——
按点估计选型等于把噪声当信号。

用法：
    python tools/select_best.py                     # 用 reports/ 下的产物选型
    python tools/select_best.py --root /mnt/data/poetry-eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# 组 → (rank, epoch)，用于平局时选更简单的配置
COMPLEXITY = {"A": (16, 2), "B": (32, 3), "C": (64, 3)}
LABEL = {"A": "LoRA A（r16/2ep）", "B": "LoRA B（r32/3ep）", "C": "LoRA C（r64/3ep）"}
TIE_POINT = 0.01  # 点估计差小于这个值直接视为平局


def lookup_sig(sig: dict, best: str, other: str) -> dict | None:
    """取 (best − other) 方向的 bootstrap 结果。

    bootstrap 产物的键是「标签A - 标签B」，A/B 的顺序取决于载入顺序，
    这里双向查找并把区间符号统一到 (best − other)。
    """
    fwd = sig.get(f"LoRA {best} - LoRA {other}")
    if fwd is not None:
        return fwd
    rev = sig.get(f"LoRA {other} - LoRA {best}")
    if rev is None:
        return None
    lo, hi = rev["ci95"]
    return {"mean_diff": -rev["mean_diff"], "ci95": [-hi, -lo],
            "p_left_greater": 1.0 - rev["p_left_greater"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()

    root = Path(args.root)
    rep = root / "reports"

    rows = []
    for g in ("A", "B", "C"):
        p = rep / f"metrics_lora_{g}.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8")).get("summary", {})
        rows.append((g, s.get("Score_2task") or 0.0, s.get("Task1_score"), s.get("Task2_score")))
    if not rows:
        raise SystemExit("没有找到任何 metrics_lora_*.json")

    print("=== 各组验证集成绩 ===")
    for g, t, t1, t2 in sorted(rows, key=lambda r: -r[1]):
        print(f"  {LABEL[g]:<20} Score_2task={t:.4f}  Task1={t1}  Task2={t2}")

    # ---- 显著性证据（可选产物）----
    sig = {}
    bs_path = rep / "bootstrap_select.json"
    if bs_path.exists():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
        for key, v in bs.get("pairwise", {}).items():
            sig[key] = v
        print(f"\n=== 配对 bootstrap（n={bs.get('n_bootstrap')}，seed={bs.get('seed')}）===")
        for key, v in sig.items():
            lo, hi = v["ci95"]
            print(f"  {key:<22} 均值差={v['mean_diff']:+.4f}  95%CI[{lo:+.4f}, {hi:+.4f}]  "
                  f"P(左>右)={v['p_left_greater']:.3f}")
    else:
        print("\n（未找到 bootstrap_select.json，退化为只看点估计）")

    rows.sort(key=lambda r: -r[1])
    best = rows[0]
    tied = [best]

    for cand in rows[1:]:
        g, t = cand[0], cand[1]
        point_diff = best[1] - t
        v = lookup_sig(sig, best[0], g)
        if v is not None:
            lo, hi = v["ci95"]
            significant = lo > 0  # 95% CI 整体大于 0 → 最优组显著更好
            print(f"\n  对比 {best[0]} vs {g}: 点估计差 {point_diff:+.4f}，"
                  f"bootstrap 95%CI[{lo:+.4f}, {hi:+.4f}] → "
                  f"{'显著更优' if significant else '差异不显著（视为平局）'}")
            if not significant:
                tied.append(cand)
        elif point_diff < TIE_POINT:
            print(f"\n  对比 {best[0]} vs {g}: 点估计差 {point_diff:+.4f} < {TIE_POINT} → 视为平局")
            tied.append(cand)
        else:
            print(f"\n  对比 {best[0]} vs {g}: 点估计差 {point_diff:+.4f} ≥ {TIE_POINT} → 最优组更优")

    if len(tied) > 1:
        chosen = min(tied, key=lambda r: COMPLEXITY[r[0]])
        print(f"\n  → 候选平局组：{[r[0] for r in tied]}；按更简单配置取 {chosen[0]}"
              f"（rank {COMPLEXITY[chosen[0]][0]} / {COMPLEXITY[chosen[0]][1]} epoch）")
    else:
        chosen = best
        print(f"\n  → 无平局组，最优组 {chosen[0]} 显著最优")

    print(f"\n选定组：{chosen[0]}")
    print(chosen[0])


if __name__ == "__main__":
    main()
