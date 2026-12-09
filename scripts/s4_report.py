"""S4 统计与报告（方案 §9；口径见 `docs/预注册.md` §5–§9）。

**输入**：矩阵运行器写出的 `runs/<matrix>/manifest.json`（schema 见 `runners/run_matrix.py`）。
**输出**（全部落盘，回复里只看摘要）：

- `results/s4_comparisons.csv` / `.md`：计划比较的配对 bootstrap 结果
- `results/s4_process.csv`：各配置的成本/效率/失败分布
- `results/s4_contract.json`：MiniAgent ↔ LG2 契约门禁（逐 seed）
- `results/s4_drift.json`：每个 seed 末尾 B0 漂移对照
- `results/s4_summary.json`：以上四类的汇总与门禁判定

**三条硬口径（预注册 §6/§8/§9）**：

1. 多个 seed **先按 item 取均值**，再只在 item 维度做配对 bootstrap——不得把 3×N 当独立样本；
2. CI 跨 0 一律写「未观察到显著差异」，不得写成「无差异」；
3. 噪声底用 S4 评测集上 **B0 的 3 个 seed** 估，**不得沿用 S0 的 0.0015**。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from miniagent.eval import bootstrap as boot
from miniagent.eval import report as rep

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

#: 计划比较（预注册 §6）。task1 用 poem 维度，task2 用 item（flag）维度。
PLANNED_MAIN: tuple[tuple[str, str], ...] = (
    ("A2", "B0"),
    ("A2", "B0N"),
    ("A2", "LG2"),
    ("A3", "A2"),
)
PLANNED_SECONDARY: tuple[tuple[str, str], ...] = (
    ("B1", "B0"),
    ("B2", "B0"),
    ("B3", "B2"),
    ("A1", "B0"),
    ("LG1", "A1"),
)
#: task2 平凡基线比较：TRIV 有两个变体（全 1 / 全 0），必须**分别**报告，不能平均成一个。
PLANNED_TASK2: tuple[tuple[str, str, str], ...] = (
    ("A2", "TRIV", "all1"),
    ("A2", "TRIV", "all0"),
)


@dataclass
class Entry:
    config_id: str
    track: str
    eval_set: str
    split: str
    seed: int
    run_dir: Path
    role: str = "main"
    order_index: int = 0
    #: TRIV 的两个变体（all1 / all0）；其它配置为空串。
    variant: str = ""

    @property
    def task(self) -> str:
        return "task2" if "task2" in self.eval_set else "task1"

    @property
    def unit(self) -> str:
        return "item" if self.task == "task2" else "poem"


def load_manifest(path: Path) -> list[Entry]:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[Entry] = []
    for raw in blob.get("entries") or []:
        out.append(
            Entry(
                config_id=str(raw["config_id"]),
                track=str(raw.get("track", "A")),
                eval_set=str(raw["eval_set"]),
                split=str(raw.get("split", "all")),
                seed=int(raw["seed"]),
                run_dir=(ROOT / str(raw["run_dir"])).resolve(),
                role=str(raw.get("role", "main")),
                order_index=int(raw.get("order_index", 0)),
                variant=str(raw.get("variant", "") or ""),
            )
        )
    return out


def _pick(
    entries: Sequence[Entry],
    *,
    config_id: str,
    eval_set: str,
    split: str,
    track: str,
    role: str = "main",
    variant: str = "",
) -> list[Entry]:
    return [
        e
        for e in entries
        if e.config_id == config_id
        and e.eval_set == eval_set
        and e.split == split
        and e.track == track
        and e.role == role
        and e.variant == variant
    ]


def _process_metrics(run_dir: Path) -> dict[str, Any]:
    """从 items.jsonl 汇总成本/效率/失败分布（字段名与 run_baseline 对齐）。"""
    path = Path(run_dir) / "items.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return {}

    def mean(key: str) -> float:
        vals = [float(r.get(key, 0) or 0) for r in rows]
        return sum(vals) / len(vals)

    lat = sorted(float(r.get("latency_ms", 0) or 0) for r in rows)
    term: dict[str, int] = {}
    for r in rows:
        t = str(r.get("termination", "unknown"))
        term[t] = term.get(t, 0) + 1
    return {
        "n_items": len(rows),
        "mean_llm_calls": round(mean("llm_calls"), 4),
        "mean_tool_calls": round(mean("tool_calls"), 4),
        "mean_prompt_tokens": round(mean("prompt_tokens"), 2),
        "mean_completion_tokens": round(mean("completion_tokens"), 2),
        "mean_cached_tokens": round(mean("cached_tokens"), 2),
        "mean_cost_usd": round(mean("cost_usd"), 8),
        "latency_p50_ms": round(rep.percentile(lat, 0.50), 1),
        "latency_p95_ms": round(rep.percentile(lat, 0.95), 1),
        "degraded_rate": round(mean("degraded"), 4),
        "termination_counts": term,
    }


def compare(
    entries: Sequence[Entry],
    *,
    a_id: str,
    b_id: str,
    eval_set: str,
    split: str,
    track: str,
    results_dir: Path,
    n_boot: int,
    boot_seed: int,
    a_variant: str = "",
    b_variant: str = "",
) -> dict[str, Any] | None:
    a_runs = _pick(
        entries, config_id=a_id, eval_set=eval_set, split=split, track=track, variant=a_variant
    )
    b_runs = _pick(
        entries, config_id=b_id, eval_set=eval_set, split=split, track=track, variant=b_variant
    )
    if not a_runs or not b_runs:
        return None
    unit = a_runs[0].unit
    a_scores, a_ids = boot.load_item_scores([e.run_dir for e in a_runs], unit, results_dir=results_dir)
    b_scores, b_ids = boot.load_item_scores([e.run_dir for e in b_runs], unit, results_dir=results_dir)
    res = boot.paired_bootstrap(a_scores, b_scores, n=n_boot, seed=boot_seed)
    return {
        "comparison": f"{a_id} vs {b_id}" + (f"({b_variant})" if b_variant else ""),
        "eval_set": eval_set,
        "split": split,
        "track": track,
        "unit": unit,
        "a_runs": a_ids,
        "b_runs": b_ids,
        "n_items": res["n_items"],
        "a_mean": res["point_estimate"]["a"],
        "b_mean": res["point_estimate"]["b"],
        "abs_diff": res["point_estimate"]["abs_diff"],
        "ci95_diff": res["ci95"]["diff"],
        "significant": res["significant"],
        "verdict": (
            "观察到显著差异" if res["significant"] else "未观察到显著差异"
        ),
    }


def noise_floor(entries: Sequence[Entry], *, eval_set: str, split: str, track: str, results_dir: Path) -> dict[str, Any] | None:
    """用 B0 的多个 seed 估噪声底（预注册 §8）：逐 item 的跨 seed 极差均值 + 两次同配置配对 CI。"""
    runs = _pick(entries, config_id="B0", eval_set=eval_set, split=split, track=track)
    if len(runs) < 2:
        return None
    unit = runs[0].unit
    per_run: list[dict[int, float]] = []
    for e in runs:
        scores, _ = boot.load_item_scores([e.run_dir], unit, results_dir=results_dir)
        per_run.append(scores)
    shared = sorted(set.intersection(*[set(s) for s in per_run]))
    if not shared:
        return None
    spreads = [
        max(s[i] for s in per_run) - min(s[i] for s in per_run) for i in shared
    ]
    first, last = per_run[0], per_run[-1]
    pair = boot.paired_bootstrap(first, last, n=2000, seed=20261102)
    return {
        "eval_set": eval_set,
        "split": split,
        "track": track,
        "n_seeds": len(runs),
        "mean_item_spread": round(sum(spreads) / len(spreads), 6),
        "max_item_spread": round(max(spreads), 6),
        "first_vs_last_seed": {
            "abs_diff": pair["point_estimate"]["abs_diff"],
            "ci95_diff": pair["ci95"]["diff"],
            "significant": pair["significant"],
        },
        "note": "噪声底用 S4 评测集上 B0 的多个 seed 估；不得沿用 S0 的 0.0015。",
    }


def drift_report(entries: Sequence[Entry], *, results_dir: Path) -> list[dict[str, Any]]:
    """每个 seed 末尾的 B0（role=drift）vs 该 seed 的主 B0（role=main）。"""
    out: list[dict[str, Any]] = []
    drifts = [e for e in entries if e.role == "drift" and e.config_id == "B0"]
    for d in drifts:
        mains = [
            e
            for e in entries
            if e.config_id == "B0"
            and e.role == "main"
            and e.seed == d.seed
            and e.eval_set == d.eval_set
            and e.split == d.split
            and e.track == d.track
        ]
        if not mains:
            continue
        m = mains[0]
        a_scores, _ = boot.load_item_scores([m.run_dir], d.unit, results_dir=results_dir)
        b_scores, _ = boot.load_item_scores([d.run_dir], d.unit, results_dir=results_dir)
        res = boot.paired_bootstrap(a_scores, b_scores, n=2000, seed=20261102)
        out.append(
            {
                "seed": d.seed,
                "eval_set": d.eval_set,
                "split": d.split,
                "track": d.track,
                "main_run": m.run_dir.name,
                "drift_run": d.run_dir.name,
                "abs_diff": res["point_estimate"]["abs_diff"],
                "ci95_diff": res["ci95"]["diff"],
                "significant": res["significant"],
            }
        )
    return out


def contract_gate(entries: Sequence[Entry], *, results_dir: Path) -> list[dict[str, Any]]:
    """MiniAgent(A2) ↔ LG2 契约门禁（预注册 §7）。LG1 不适用。"""
    from lgbaseline.contract import check_from_run_dirs

    out: list[dict[str, Any]] = []
    for a in [e for e in entries if e.config_id == "A2" and e.role == "main"]:
        peers = [
            e
            for e in entries
            if e.config_id == "LG2"
            and e.role == "main"
            and e.seed == a.seed
            and e.eval_set == a.eval_set
            and e.split == a.split
            and e.track == a.track
        ]
        if not peers:
            continue
        report = check_from_run_dirs(a.run_dir, peers[0].run_dir)
        out.append(
            {
                "seed": a.seed,
                "eval_set": a.eval_set,
                "split": a.split,
                "track": a.track,
                "miniagent_run": a.run_dir.name,
                "lg2_run": peers[0].run_dir.name,
                **report.as_dict(),
            }
        )
    return out


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    """按**本表自己的键**写 CSV（不复用 report.write_csv——它会强制带上项目的固定对照列）。"""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for row in rows:
        for key in row:
            if key not in cols:
                cols.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})
    return path


def _write_md(rows: Sequence[dict[str, Any]], path: Path, title: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for row in rows:
        for key in row:
            if key not in cols:
                cols.append(key)
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S4 统计与报告")
    ap.add_argument("--manifest", required=True, help="矩阵运行器写出的 manifest.json")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--out-prefix", default=str(RESULTS_DIR / "s4"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=20261102)
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir)
    out_prefix = Path(args.out_prefix)
    entries = load_manifest(Path(args.manifest))
    if not entries:
        print("[s4_report] manifest 里没有条目", file=sys.stderr)
        return 2

    # ---- 计划比较
    comparisons: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str, str]] = set()
    planned: list[tuple[str, str, str]] = [
        (a_id, b_id, "") for a_id, b_id in (*PLANNED_MAIN, *PLANNED_SECONDARY)
    ] + list(PLANNED_TASK2)
    for a_id, b_id, b_variant in planned:
        for e in entries:
            if e.role != "main":
                continue
            key = (a_id, b_id, b_variant, e.eval_set, e.split, e.track)
            if key in seen:
                continue
            seen.add(key)
            row = compare(
                entries,
                a_id=a_id,
                b_id=b_id,
                eval_set=e.eval_set,
                split=e.split,
                track=e.track,
                results_dir=results_dir,
                n_boot=args.n_boot,
                boot_seed=args.boot_seed,
                b_variant=b_variant,
            )
            if row is not None:
                comparisons.append(row)

    # ---- 成本/效率
    process_rows: list[dict[str, Any]] = []
    for e in entries:
        if e.role != "main":
            continue
        metrics = _process_metrics(e.run_dir)
        if metrics:
            process_rows.append(
                {
                    "config_id": e.config_id,
                    "track": e.track,
                    "eval_set": e.eval_set,
                    "split": e.split,
                    "seed": e.seed,
                    **metrics,
                }
            )

    # ---- 噪声底 / 漂移 / 契约
    floors: list[dict[str, Any]] = []
    for eval_set, split in {(e.eval_set, e.split) for e in entries if e.role == "main"}:
        floor = noise_floor(entries, eval_set=eval_set, split=split, track="A", results_dir=results_dir)
        if floor is not None:
            floors.append(floor)
    drifts = drift_report(entries, results_dir=results_dir)
    contracts = contract_gate(entries, results_dir=results_dir)

    # ---- 落盘
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    if comparisons:
        cols = [
            "comparison", "eval_set", "split", "track", "unit", "n_items",
            "a_mean", "b_mean", "abs_diff", "ci95_diff", "significant", "verdict",
        ]
        rows = [{k: r.get(k) for k in cols} for r in comparisons]
        _write_csv(rows, out_prefix.with_name(out_prefix.name + "_comparisons.csv"))
        _write_md(
            rows,
            out_prefix.with_name(out_prefix.name + "_comparisons.md"),
            "S4 计划比较（配对 bootstrap；CI 跨 0 = 未观察到显著差异）",
        )
    if process_rows:
        _write_csv(process_rows, out_prefix.with_name(out_prefix.name + "_process.csv"))
    (out_prefix.with_name(out_prefix.name + "_contract.json")).write_text(
        json.dumps(contracts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_prefix.with_name(out_prefix.name + "_drift.json")).write_text(
        json.dumps(drifts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "n_entries": len(entries),
        "n_comparisons": len(comparisons),
        "n_significant": sum(1 for r in comparisons if r["significant"]),
        "contract_all_passed": all(c["passed"] for c in contracts) if contracts else None,
        "noise_floors": floors,
        "drift_max_abs_diff": max((abs(d["abs_diff"]) for d in drifts), default=None),
    }
    (out_prefix.with_name(out_prefix.name + "_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[s4_report] 比较 {len(comparisons)} 项（显著 {summary['n_significant']} 项）")
    print(f"[s4_report] 契约门禁：{summary['contract_all_passed']}")
    print(f"[s4_report] 噪声底 {len(floors)} 组；漂移最大 {summary['drift_max_abs_diff']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
