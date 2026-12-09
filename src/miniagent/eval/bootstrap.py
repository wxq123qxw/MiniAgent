"""配对 bootstrap（方案 §6.4）。

用法（单行）::

    python -m miniagent.eval.bootstrap --a runs/A2_A_task1_s1 --b runs/LG2_A_task1_s1 --unit poem --n 1000 --seed 20261102 --out results/bootstrap.json

规则（写死，不允许临场改动）
--------------------------
1. **单位**：task1 = 诗（poem），task2 = 条目（item）。同一条在两个配置下**配对**。
2. **3 seed 的合成**：如果 ``--a`` / ``--b`` 给了多个 run 目录，它们被视为同一配置的
   多个随机种子；**先对每个 item 取各 seed 的均值**，再在 item 维度上做 bootstrap。
   绝**不**把 3×N 个观测当成独立样本（否则 CI 会被虚增）。
3. **重采样**与 P1 的 ``tools/bootstrap_select.py`` 同一协议：``random.Random(seed)`` +
   ``rng.randrange(n)``，两侧共用同一批重采样下标（配对）。
4. **CI**：95% 百分位法，下界 ``sorted[int(0.025*n)]``、上界 ``sorted[int(0.975*n)-1]``
   （与 P1 的取法一致）。
5. ``p_left_greater`` = 重采样差值中 > 0 的比例（P1 同名字段）。

CI 跨 0 一律解释为「未观察到显著差异」。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

from . import gold
from . import score as score_mod

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"

EXIT_LOCKED_DENIED = score_mod.EXIT_LOCKED_DENIED

#: ``--unit`` → (scores 文件里的任务键, item 字段名)
UNIT_FIELDS = {
    "poem": ("task1", "poem_item"),
    "item": ("task2", "flag_item"),
}


def _read_scores_file(run_dir: Path, results_dir: Path) -> dict[str, Any] | None:
    run_id = Path(run_dir).name
    path = Path(results_dir) / "scores" / f"{run_id}.json"
    if not path.exists():
        return None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return blob if isinstance(blob, dict) else None


def load_item_scores(
    run_dirs: Sequence[Path],
    unit: str,
    *,
    results_dir: Path | None = None,
) -> tuple[dict[int, float], list[str]]:
    """取一个（或多个）run 的逐 item 分数；多个 run = 多个 seed，先按 item 取均值。"""
    results_dir = Path(results_dir or RESULTS_DIR)
    task_key, field = UNIT_FIELDS[unit]

    per_run: list[dict[int, float]] = []
    run_ids: list[str] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        blob = _read_scores_file(run_dir, results_dir)
        if blob is None:
            # 没有现成的 item 分数就现算一次（会顺带产出 metrics_*.json）
            score_mod.score_run(run_dir, results_dir=results_dir)
            blob = _read_scores_file(run_dir, results_dir)
        if blob is None:
            raise FileNotFoundError(
                f"{run_dir} 没有可用的 item 分数（{results_dir / 'scores' / (run_dir.name + '.json')}）"
            )
        items = blob.get(task_key) or []
        if not items:
            raise ValueError(
                f"{run_dir} 的 {task_key} 没有 item 级分数"
                f"（unit={unit} 可能与该 run 的任务不匹配）"
            )
        per_run.append({int(it["idx"]): float(it[field]) for it in items})
        run_ids.append(str(blob.get("run_id") or run_dir.name))

    merged: dict[int, list[float]] = {}
    for scores in per_run:
        for idx, value in scores.items():
            merged.setdefault(idx, []).append(value)
    averaged = {idx: sum(vals) / len(vals) for idx, vals in merged.items()}
    return averaged, run_ids


def _ci(values: list[float]) -> tuple[float, float]:
    """95% 百分位 CI（与 P1 ``bootstrap_select.py`` 同一取法）。"""
    ordered = sorted(values)
    n = len(ordered)
    lo = ordered[int(0.025 * n)]
    hi = ordered[int(0.975 * n) - 1]
    return lo, hi


def paired_bootstrap(
    a: dict[int, float],
    b: dict[int, float],
    *,
    n: int = 1000,
    seed: int = 20261102,
) -> dict[str, Any]:
    """配对 bootstrap：重采样下标两侧共用，返回差值分布与 95% CI。"""
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("两侧没有共同的 item，无法配对")
    n_items = len(shared)
    a_vals = [a[i] for i in shared]
    b_vals = [b[i] for i in shared]

    rng = random.Random(seed)
    diffs: list[float] = []
    a_samples: list[float] = []
    b_samples: list[float] = []
    for _ in range(n):
        idxs = [rng.randrange(n_items) for _ in range(n_items)]
        a_mean = sum(a_vals[i] for i in idxs) / n_items
        b_mean = sum(b_vals[i] for i in idxs) / n_items
        a_samples.append(a_mean)
        b_samples.append(b_mean)
        diffs.append(a_mean - b_mean)

    lo, hi = _ci(diffs)
    a_lo, a_hi = _ci(a_samples)
    b_lo, b_hi = _ci(b_samples)
    point_a = sum(a_vals) / n_items
    point_b = sum(b_vals) / n_items

    return {
        "n_bootstrap": n,
        "seed": seed,
        "n_items": n_items,
        "point_estimate": {
            "a": round(point_a, 6),
            "b": round(point_b, 6),
            "abs_diff": round(point_a - point_b, 6),
            "rel_diff": round((point_a - point_b) / point_b, 6) if point_b else None,
        },
        "ci95": {
            "a": [round(a_lo, 6), round(a_hi, 6)],
            "b": [round(b_lo, 6), round(b_hi, 6)],
            "diff": [round(lo, 6), round(hi, 6)],
        },
        "p_left_greater": round(sum(1 for d in diffs if d > 0) / len(diffs), 6),
        "significant": bool(lo > 0 or hi < 0),
        "shared_idx": shared,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="配对 bootstrap（item 维度，3 seed 先按 item 取均值）")
    ap.add_argument("--a", nargs="+", required=True, help="A 侧 run 目录（多个 = 多个 seed）")
    ap.add_argument("--b", nargs="+", required=True, help="B 侧 run 目录（多个 = 多个 seed）")
    ap.add_argument("--unit", choices=sorted(UNIT_FIELDS), default="poem", help="重采样单位")
    ap.add_argument("--n", type=int, default=1000, help="bootstrap 次数")
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--out", default=str(RESULTS_DIR / "bootstrap.json"))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir)
    try:
        a_scores, a_ids = load_item_scores(args.a, args.unit, results_dir=results_dir)
        b_scores, b_ids = load_item_scores(args.b, args.unit, results_dir=results_dir)
    except gold.LockedAccessDenied as exc:
        print(f"[拒绝] {exc}", file=sys.stderr)
        return EXIT_LOCKED_DENIED

    result = paired_bootstrap(a_scores, b_scores, n=args.n, seed=args.seed)
    result.update(
        {
            "unit": args.unit,
            "a_runs": a_ids,
            "b_runs": b_ids,
            "seed_aggregation": "mean_over_seeds_then_bootstrap",
            "note": (
                "3 个 seed 先按 item 取均值，再只在 item 维度做配对 bootstrap；"
                "不得把 3×N 个观测当成独立样本。"
                "CI 跨 0 一律写「未观察到显著差异」。"
            ),
        }
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )

    print(f"已写入 {out_path}")
    print(
        f"  n={result['n_items']} 单位={args.unit} bootstrap={args.n} seed={args.seed}\n"
        f"  A={result['point_estimate']['a']:.4f} {result['ci95']['a']}\n"
        f"  B={result['point_estimate']['b']:.4f} {result['ci95']['b']}\n"
        f"  A-B={result['point_estimate']['abs_diff']:.4f} "
        f"CI95={result['ci95']['diff']} "
        f"p_left_greater={result['p_left_greater']} "
        f"{'显著' if result['significant'] else '未观察到显著差异'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
