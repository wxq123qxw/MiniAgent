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
#: 消融配置 id 前缀（`ABL_*`）。消融统一与 `configs/experiment_matrix.yaml` 的
#: `ablations.base` 对照，不新增任何**计划比较**清单之外的统计口径。
ABLATION_PREFIX = "ABL_"
#: `configs/experiment_matrix.yaml` → `ablations.base` 读不到时的兜底值。
ABLATION_BASE_FALLBACK = "A2"
#: 消融 base 配置的来源文件（冻结矩阵，只读）。
MATRIX_YAML = ROOT / "configs" / "experiment_matrix.yaml"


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


#: off-manifest 补充运行目录里**必须**存在的文件（缺一即报错退出）。
EXTRA_RUN_REQUIRED_FILES: tuple[str, ...] = ("config.json", "summary.json", "items.jsonl")


def _align_split(
    split_raw: Any,
    *,
    eval_set: str,
    track: str,
    manifest_entries: Sequence[Entry],
) -> str:
    """把 extra run `config.json` 里的 split 对齐到 manifest 侧的**同一取值口径**。

    manifest 的 `split` 字段可能是 `null`（`load_manifest` 里 `str(None)` → `"None"`），
    而 run_baseline 写进 `config.json` 的是 `"all"`。两侧字符串必须一致才能配对，
    因此这里按**同一 eval_set + track 下 manifest 实际用过的 split 取值**对齐，
    不另发明规则。
    """
    raw = "None" if split_raw is None else str(split_raw)
    candidates = sorted(
        {e.split for e in manifest_entries if e.eval_set == eval_set and e.track == track}
    )
    if raw in candidates:
        return raw
    if len(candidates) == 1:
        return candidates[0]
    return raw


def load_extra_run(path: Path, *, manifest_entries: Sequence[Entry]) -> Entry:
    """从**单个 off-manifest run 目录**合成一个与 `load_manifest` 产出的 `Entry` 同构的条目。

    字段来源：`config.json`（config_id / track / eval_set / split / seeds），
    `summary.json`（自检 n_items），`items.jsonl`（必须存在）。
    缺文件 → 抛异常（调用方据此非零退出），不静默跳过。
    """
    run_dir = Path(path).resolve()
    missing = [n for n in EXTRA_RUN_REQUIRED_FILES if not (run_dir / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"extra run {run_dir} 缺少必需文件：{'、'.join(missing)}"
        )
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    n_rows = sum(
        1
        for line in (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )

    eval_set = str(cfg["eval_set"])
    track = str(cfg.get("track") or "A").strip().upper()
    seeds = cfg.get("seeds") or []
    if seeds:
        seed = int(seeds[0])
    else:
        seed = int((cfg.get("sampling") or {}).get("seed") or 0)
    split = _align_split(
        cfg.get("split", "all"),
        eval_set=eval_set,
        track=track,
        manifest_entries=manifest_entries,
    )
    entry = Entry(
        config_id=str(cfg["config_id"]),
        track=track,
        eval_set=eval_set,
        split=split,
        seed=seed,
        run_dir=run_dir,
        role="main",
        order_index=0,
        variant="",
    )
    # 口径自检：unit 由 `Entry.task`/`Entry.unit` 决定（与 manifest 侧同一实现），
    # 因此这里只需确认 config 里声明的 task 与 eval_set 推出的 task 一致。
    declared_task = str(cfg.get("task") or "")
    if declared_task and declared_task != entry.task:
        raise ValueError(
            f"extra run {run_dir} 的 task={declared_task} 与 eval_set={eval_set} 不一致"
        )
    n_items = int(summary.get("n_items") or 0)
    if n_items and n_items != n_rows:
        raise ValueError(
            f"extra run {run_dir} 的 summary.json n_items={n_items} 与 items.jsonl 行数 {n_rows} 不一致"
        )
    return entry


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


def load_ablation_base(matrix_path: Path | None = None) -> str:
    """读冻结矩阵里的消融底座配置 id（`ablations.base`）。

    矩阵文件缺失 / 解析失败时回落到 :data:`ABLATION_BASE_FALLBACK`（= ``A2``），
    保证脚本在矩阵不可用时仍能跑（只是底座不再跟随矩阵变化）。
    """
    path = Path(matrix_path or MATRIX_YAML)
    try:
        import yaml

        blob = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 —— 矩阵不可读时用兜底值，不让报告脚本直接崩掉
        return ABLATION_BASE_FALLBACK
    base = ((blob.get("ablations") or {}).get("base")) or ABLATION_BASE_FALLBACK
    return str(base)


def _ablation_pairs(entries: Sequence[Entry], base_id: str) -> list[tuple[str, str]]:
    """entries 里出现的**每一个消融配置**（`config_id` 以 ``ABL_`` 开头）与其 base 的配对。

    顺序按 entries 的出现顺序（manifest 的 order_index），保证多次重跑逐字节一致。
    base 本身不会出现在这里（base 不是消融）。
    """
    out: list[tuple[str, str]] = []
    for e in entries:
        if e.role != "main":
            continue
        if not e.config_id.startswith(ABLATION_PREFIX):
            continue
        pair = (e.config_id, base_id)
        if pair not in out:
            out.append(pair)
    return out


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


#: 计划比较里**已知无法计算**的项及其原因（预注册 §6 次比较）。这些项不是"没跑"，
#: 而是**两侧没有共同评测集**，``compare()`` 返回 None 被丢弃——必须显式披露。
UNCOMPUTABLE_KNOWN: dict[str, str] = {
    "B1 vs B0": "S4 矩阵 manifest 里 B0 只跑了 locked 与 task2_official_125（locked 白名单限制），"
    "未跑 dev/p1dev；B1 只跑 dev/p1dev → 两侧无共同 (eval_set, split)，无法配对。",
    "B2 vs B0": "同上：B0 未跑 dev/p1dev，B2 只跑 dev/p1dev → 无共同评测集。",
    "A1 vs B0": "同上：B0 未跑 dev/p1dev，A1 只跑 dev/p1dev/dev → 无共同评测集。",
}

#: off-manifest 补充运行的披露（D9）。
OFF_MANIFEST_STATEMENT = (
    "下列 B0 运行属于 **off-manifest 补充运行**：**不在冻结矩阵 v1.1**"
    "（`configs/experiment_matrix.yaml`）的计划内，**也没有进入** `runs/s4/manifest.json`，"
    "目录位于 `runs/s4_extra/`。"
    "补充的**唯一目的**是让 dev / p1dev 上的 B0 对照可算，从而解开 D1 里"
    "「B1 vs B0 / B2 vs B0 / A1 vs B0」三项原本无法计算的预注册次比较；"
    "**不新增任何计划比较，不改动任何已算出的统计量，也不改变任何主结论**。"
    "**dev / p1dev 上的结论不是主结论**——主结论只取 locked（`eval_task1_testlike:locked`）"
    "与官方 125（`task2_official_125`）上的结果。"
)

#: LG2 成本口径不可用的原因（另一 worker 正在修 ``src/lgbaseline/lg2.py``，本脚本不改该目录）。
LG2_COST_DEFECT = (
    "LG2 的 item 级 budget 记账把**角色级累计 usage**重复累加（三角累加）→ "
    "prompt/completion token 被放大；token/成本数字不可用。"
)
LG2_TOOLCALLS_MISMATCH = (
    "tool_calls 两侧口径不同：MiniAgent 只取每角色**最后一次**尝试，LG2 取 item 级累计（实测约 2.0 倍）"
    "→ tool_calls 列**不可比**。"
)


def _write_md(
    rows: Sequence[dict[str, Any]],
    path: Path,
    title: str,
    extra_sections: Sequence[str] = (),
) -> Path:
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
    for section in extra_sections:
        lines.append("")
        lines.append(section)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


#: S4 item 分与 P1 语料级聚合的口径差异（§11.6 的 P1 锚点 0.5668 / 0.6175 不可直接比）。
CALIBER_STATEMENT = (
    "**口径声明**：S4 的 item 分是**逐条（item 级）**计算的 BLEU 与 BERTScore F1 的均值组合"
    "（task1 的 `poem_item`），**不是** P1 的**语料级**聚合"
    "（`vendor/p1/src/score.py:379-381` 的 `Task1_score = (word_score + sent_score + emo_acc)/3`，"
    "其中 BLEU 走 `compute_bleu` 的 corpus_score）。"
    "因此 **S4 的数字不能与 §11.6 的 P1 锚点（0.5668 / 0.6175）直接比较**。"
)


def _fmt_scopes(scopes: Sequence[tuple[str, str]]) -> str:
    return "、".join(f"{ev}:{sp}" for ev, sp in scopes) if scopes else "（无）"


def _uncomputable_comparisons(
    entries: Sequence[Entry],
    comparisons: Sequence[dict[str, Any]],
    *,
    ablation_base: str | None = None,
) -> list[dict[str, Any]]:
    """列出**预注册了、但一条都没算出来**的次比较（`compare()` 返回 None 被静默丢弃的那些）。"""
    produced: set[str] = {str(r.get("comparison")) for r in comparisons}
    out: list[dict[str, Any]] = []
    planned: list[tuple[str, str, str]] = [
        (a_id, b_id, "") for a_id, b_id in (*PLANNED_MAIN, *PLANNED_SECONDARY)
    ] + list(PLANNED_TASK2)
    # 消融 vs base 也走同一条披露路径：base 侧缺失时**不静默丢弃**。
    base_id = ablation_base if ablation_base is not None else load_ablation_base()
    planned += [(abl_id, base_id, "") for abl_id, base_id in _ablation_pairs(entries, base_id)]
    for a_id, b_id, b_variant in planned:
        label = f"{a_id} vs {b_id}" + (f"({b_variant})" if b_variant else "")
        if label in produced:
            continue
        a_scopes = sorted(
            {
                (e.eval_set, e.split)
                for e in entries
                if e.role == "main" and e.config_id == a_id and e.variant == ""
            }
        )
        b_scopes = sorted(
            {
                (e.eval_set, e.split)
                for e in entries
                if e.role == "main" and e.config_id == b_id and e.variant == b_variant
            }
        )
        if a_id.startswith(ABLATION_PREFIX):
            reason = (
                f"消融 {a_id} 跑在 {_fmt_scopes(a_scopes)}；其 base（{b_id}）"
                f"只跑在 {_fmt_scopes(b_scopes)}；两侧无共同 (eval_set, split, track)，"
                "compare() 返回 None。"
            )
        else:
            reason = UNCOMPUTABLE_KNOWN.get(
                label,
                f"{a_id} 只跑在 {_fmt_scopes(a_scopes)}；{b_id} 只跑在 {_fmt_scopes(b_scopes)}；"
                "两侧无共同 (eval_set, split)，compare() 返回 None。",
            )
        out.append(
            {
                "comparison": label,
                "reason": reason,
                "a_scopes": [f"{ev}:{sp}" for ev, sp in a_scopes],
                "b_scopes": [f"{ev}:{sp}" for ev, sp in b_scopes],
            }
        )
    return out


def _unscored_runs(entries: Sequence[Entry], results_dir: Path) -> list[dict[str, Any]]:
    """列出**没有 scores/metrics 产物**的 run（本次未产出分数）。"""
    out: list[dict[str, Any]] = []
    for e in entries:
        if e.role != "main":
            continue
        run_id = e.run_dir.name
        has_scores = (results_dir / "scores" / f"{run_id}.json").exists()
        has_metrics = (results_dir / f"metrics_{run_id}.json").exists()
        if has_scores and has_metrics:
            continue
        if e.config_id.startswith(ABLATION_PREFIX):
            reason = (
                "本次未产出分数：消融配置虽已进入「消融 vs base」比较清单，"
                "但其 base 侧在同一 (eval_set, split, track) 上没有条目，"
                "未触发打分（run 本身已跑完并有 items.jsonl 成本指标）。"
            )
        elif e.config_id == "B1":
            reason = (
                "本次未产出分数：B1 唯一的预注册对照 `B1 vs B0` 不可计算"
                "（B0 未跑 dev/p1dev），故 B1 未进入任何可计算的比较，未触发打分。"
            )
        elif e.config_id == "TRIV":
            reason = (
                "本次未产出分数：TRIV 只在 task2_official_125 上参与预注册比较"
                "（`A2 vs TRIV(all1/all0)`），dev100 / p1dev 的 TRIV 变体无对照方，未触发打分。"
            )
        else:
            reason = "本次未产出分数：该 run 未进入任何可计算的配对比较，因此未触发打分。"
        out.append(
            {
                "config_id": e.config_id,
                "eval_set": e.eval_set,
                "split": e.split,
                "seed": e.seed,
                "variant": e.variant,
                "run_id": run_id,
                "has_scores": has_scores,
                "has_metrics": has_metrics,
                "reason": reason,
            }
        )
    return out


def _effect_vs_noise_floor(
    comparisons: Sequence[dict[str, Any]],
    floors: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """方案 §9：对**显著**比较给出「效应量 |abs_diff| vs 噪声底 mean_item_spread」的判定。"""
    by_scope = {(str(f["eval_set"]), str(f["split"])): f for f in floors}
    out: list[dict[str, Any]] = []
    for row in comparisons:
        if not row.get("significant"):
            continue
        floor = by_scope.get((str(row["eval_set"]), str(row["split"])))
        if floor is None:
            noise = None
            verdict = "无噪声底可比：该 (eval_set, split) 上没有 B0 的多 seed 记录，未作判定"
        else:
            noise = floor["mean_item_spread"]
            verdict = (
                "大于噪声底" if abs(float(row["abs_diff"])) > float(noise) else "不大于噪声底"
            )
        out.append(
            {
                "comparison": row["comparison"],
                "eval_set": row["eval_set"],
                "split": row["split"],
                "abs_diff": row["abs_diff"],
                "noise_floor_mean_item_spread": noise,
                "verdict": verdict,
            }
        )
    return out


def build_disclosures(
    *,
    entries: Sequence[Entry],
    comparisons: Sequence[dict[str, Any]],
    floors: Sequence[dict[str, Any]],
    drifts: Sequence[dict[str, Any]],
    contracts: Sequence[dict[str, Any]],
    uncomputable: Sequence[dict[str, Any]],
    unscored: Sequence[dict[str, Any]],
    effect_vs_noise: Sequence[dict[str, Any]],
    extra_entries: Sequence[Entry] = (),
) -> dict[str, Any]:
    """把 8 条独立审计要求的披露汇总成一份结构化结果（供 summary.json 与 md 小节共用）。"""
    # D5：噪声底里 max_item_spread 达到 1.0（有条目跨 seed 完全翻转）必须显式标注。
    noise_flags = [
        {
            "eval_set": f["eval_set"],
            "split": f["split"],
            "max_item_spread": f["max_item_spread"],
            "mean_item_spread": f["mean_item_spread"],
            "note": (
                f"{f['eval_set']} 的 max_item_spread = {f['max_item_spread']}"
                "（有条目跨 seed 完全翻转）→ 该评测集上的 item 级噪声底不能视为「小幅抖动」，"
                "跨 seed 结论受此限制。"
            ),
        }
        for f in floors
        if float(f.get("max_item_spread", 0)) >= 1.0
    ]

    # D6：漂移。
    drift_significant = [d for d in drifts if d.get("significant")]
    drift_max = max((abs(float(d["abs_diff"])) for d in drifts), default=None)
    drift_vs_main = [
        {
            "comparison": r["comparison"],
            "eval_set": r["eval_set"],
            "main_abs_diff": r["abs_diff"],
            "drift_max_abs_diff": drift_max,
            "drift_over_main_ratio": (
                round(drift_max / abs(float(r["abs_diff"])), 4)
                if drift_max is not None and float(r["abs_diff"])
                else None
            ),
        }
        for r in comparisons
        if r.get("significant")
    ]

    lg2_score = next((r for r in comparisons if r.get("comparison") == "A2 vs LG2"), None)
    if lg2_score is not None:
        lg2_score_txt = (
            f"{lg2_score['abs_diff']:+.4f}，CI95 [{lg2_score['ci95_diff'][0]:.4f}, "
            f"{lg2_score['ci95_diff'][1]:.4f}]"
        )
    else:
        lg2_score_txt = "本次未算出"

    # D7：LG2 成本口径不可用。
    lg2_contract_note = {
        "n_seeds": len(contracts),
        "gate_passed_all_seeds": all(bool(c.get("passed")) for c in contracts) if contracts else None,
        "calls_equal_flags": [bool(c.get("calls_equal")) for c in contracts],
        "token_ratios_unusable": [c.get("token_ratio") for c in contracts],
        "lg2_cost_numbers_usable": False,
        "lg2_token_columns_usable": False,
        "tool_calls_column_comparable": False,
        "statement": (
            "§8.2 契约门禁在 3 个 seed 上**未通过**（`passed=false`），且其 **token 判据受记账缺陷污染**"
            f"（{LG2_COST_DEFECT}）→ **该门禁对本次 LG2 运行不可裁定**。"
            f"（{LG2_TOOLCALLS_MISMATCH}）"
            "`calls_equal=false` 则是**真实差异**（逐 item 轨迹分叉，总量 537 vs 547 接近），"
            "不受记账缺陷影响。"
        ),
        "a2_vs_lg2_score_comparison_note": (
            f"`A2 vs LG2` 的**分数**比较（{lg2_score_txt}）"
            "**仅作参考，不构成拓扑受控的框架对照结论**：§8.2 的等价性前提在本次运行上未被证实。"
            "LG2 的 token / 成本数字**不可用**。"
        ),
    }

    return {
        "caliber_statement": CALIBER_STATEMENT,
        "uncomputable_comparisons": list(uncomputable),
        "unscored_runs": list(unscored),
        "effect_vs_noise_floor": list(effect_vs_noise),
        "noise_floor_flags": noise_flags,
        "drift_disclosure": {
            "n_groups": len(drifts),
            "n_significant": len(drift_significant),
            "significant_groups": drift_significant,
            "drift_max_abs_diff": drift_max,
            "drift_vs_main_effects": drift_vs_main,
            "statement": (
                f"漂移对照共 {len(drifts)} 组，其中 **{len(drift_significant)} 组显著**"
                + (
                    "（"
                    + "、".join(
                        f"seed {d['seed']} {d['eval_set']}:{d['split']} abs_diff={d['abs_diff']} "
                        f"CI95={d['ci95_diff']}"
                        for d in drift_significant
                    )
                    + "）"
                    if drift_significant
                    else ""
                )
                + (f"；最大漂移 {drift_max}" if drift_max is not None else "")
                + "（量级对比见 drift_vs_main_effects）。"
            ),
        },
        "lg2_contract_disclosure": lg2_contract_note,
        "off_manifest_extra_runs": {
            "n_extra_runs": len(extra_entries),
            "runs": [
                {
                    "run_id": e.run_dir.name,
                    "run_dir": str(e.run_dir),
                    "config_id": e.config_id,
                    "track": e.track,
                    "eval_set": e.eval_set,
                    "split": e.split,
                    "seed": e.seed,
                    "unit": e.unit,
                }
                for e in extra_entries
            ],
            "statement": OFF_MANIFEST_STATEMENT,
        },
        "p1dev_clean29_missing": {

            "missing_measure": "clean-29（剔除 idx 2、8）",
            "affected_comparisons": [
                f"{r['comparison']}@{r['eval_set']}" for r in comparisons
                if r["eval_set"] == "eval_task1_p1dev"
            ],
            "statement": (
                "**p1dev 只报了全 31 条，未给 clean-29**：方案 §3 要求任何用到 P1 few-shot 的配置"
                "在 p1dev 上同时给「全 31 条（标注 contaminated）」与「clean-29（剔除 idx 2/8）」，"
                "主结论用 clean-29。本次 S4 的 p1dev 比较（"
                + "、".join(
                    f"{r['comparison']}@{r['eval_set']}（n_items={r['n_items']}）"
                    for r in comparisons
                    if r["eval_set"] == "eval_task1_p1dev"
                )
                + "）**全部是全 31 条口径，clean-29 口径本次未产出**；"
                "故 p1dev 上的任何结论都不能作为主结论（主结论只应取 locked / task2_official_125）。"
            ),
        },
    }


def _disclosure_sections(disclosures: dict[str, Any]) -> list[str]:
    """把披露渲染成 md 的「披露与限制」小节（每个元素是一个整块文本）。"""
    blocks: list[str] = ["## 披露与限制（独立审计要求）"]

    # D1
    d1 = [
        "### D1 不可计算的预注册次比较",
        "下列**预注册**次比较本次**无法计算**（`compare()` 返回 None，被静默丢弃），"
        "在此显式列出而非静默：",
    ]
    if disclosures["uncomputable_comparisons"]:
        for u in disclosures["uncomputable_comparisons"]:
            d1.append(f"- **{u['comparison']}** — {u['reason']}")
    else:
        d1.append(
            "- **本次没有不可计算的预注册次比较**：原「B1 vs B0 / B2 vs B0 / A1 vs B0」"
            "因 B0 缺 dev/p1dev 运行而无法配对，现已由 **off-manifest 补充运行**补齐"
            "（见 D9）；`compare()` 对全部计划比较均返回了结果。"
        )
    blocks.append("\n\n".join(d1))

    # D2
    d2 = [
        "### D2 未打分的 run（无 metrics/scores 产物）",
        "下列 run 在 `results/` 里**没有分数产物**（`results/metrics_<run_id>.json` / "
        "`results/scores/<run_id>.json`）：",
    ]
    for u in disclosures["unscored_runs"]:
        d2.append(
            f"- `{u['run_id']}`（{u['config_id']} @ {u['eval_set']}:{u['split']}，"
            f"seed {u['seed']}）— {u['reason']}"
        )
    blocks.append("\n\n".join(d2))

    # D3
    blocks.append(
        "### D3 p1dev 缺 clean-29 口径\n\n" + disclosures["p1dev_clean29_missing"]["statement"]
    )

    # D4
    d4 = [
        "### D4 效应量 vs 噪声底（方案 §9）",
        "对每条**显著**比较，判定效应量 |abs_diff| 与对应 (eval_set, split) 噪声底的关系：",
    ]
    for e in disclosures["effect_vs_noise_floor"]:
        noise = e["noise_floor_mean_item_spread"]
        noise_txt = f"{noise}" if noise is not None else "（无）"
        d4.append(
            f"- **{e['comparison']}** @ {e['eval_set']}:{e['split']} — "
            f"|abs_diff|={abs(e['abs_diff']):.6f}，噪声底 mean_item_spread={noise_txt} → **{e['verdict']}**"
        )
    blocks.append("\n\n".join(d4))

    # D5
    d5 = ["### D5 噪声底标注"]
    if disclosures["noise_floor_flags"]:
        for f in disclosures["noise_floor_flags"]:
            d5.append(f"- **{f['eval_set']}** — {f['note']}")
    else:
        d5.append("- 本次无 max_item_spread ≥ 1.0 的评测集。")
    blocks.append("\n\n".join(d5))

    # D6
    d6 = ["### D6 漂移", disclosures["drift_disclosure"]["statement"]]
    for m in disclosures["drift_disclosure"]["drift_vs_main_effects"]:
        d6.append(
            f"- 最大漂移 {m['drift_max_abs_diff']} vs 主效应 {m['comparison']}"
            f"（{m['eval_set']}，abs_diff={m['main_abs_diff']}）→ 比值 {m['drift_over_main_ratio']}"
        )
    blocks.append("\n\n".join(d6))

    # D7
    blocks.append(
        "### D7 LG2 的成本口径不可用（§8.2 契约门禁不可裁定）\n\n"
        + disclosures["lg2_contract_disclosure"]["statement"]
        + "\n\n"
        + disclosures["lg2_contract_disclosure"]["a2_vs_lg2_score_comparison_note"]
        + "\n\n"
        + "- 因此 `results/s4_process.csv` 中 **LG2 行的 prompt/completion token 列不可用**、"
        "**tool_calls 列不可比**（已在该文件里逐行标注）。"
    )

    # D8
    blocks.append("### D8 口径声明\n\n" + disclosures["caliber_statement"])

    # D9：off-manifest 补充运行
    d9 = ["### D9 off-manifest 补充运行（不在冻结矩阵内）", disclosures["off_manifest_extra_runs"]["statement"]]
    if disclosures["off_manifest_extra_runs"]["runs"]:
        d9.append("")
        d9.append("本次纳入的补充运行：")
        for r in disclosures["off_manifest_extra_runs"]["runs"]:
            d9.append(
                f"- `{r['run_id']}`（{r['config_id']} @ {r['eval_set']}:{r['split']}，"
                f"seed {r['seed']}，unit={r['unit']}）— `{r['run_dir']}`"
            )
    else:
        d9.append("")
        d9.append("- 本次未使用任何 off-manifest 补充运行。")
    blocks.append("\n\n".join(d9))
    return blocks


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S4 统计与报告")
    ap.add_argument("--manifest", required=True, help="矩阵运行器写出的 manifest.json")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--out-prefix", default=str(RESULTS_DIR / "s4"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=20261102)
    ap.add_argument(
        "--extra-run",
        action="append",
        default=[],
        help=(
            "off-manifest 补充运行目录（可重复）：从该目录的 config.json / summary.json "
            "合成一个与 manifest 同构的条目并入比较；不写入 runs/<matrix>/manifest.json"
        ),
    )
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir)
    out_prefix = Path(args.out_prefix)
    entries = load_manifest(Path(args.manifest))
    if not entries:
        print("[s4_report] manifest 里没有条目", file=sys.stderr)
        return 2

    # ---- off-manifest 补充运行（不进 manifest，只并入本次报告的条目集合）
    manifest_entries = list(entries)
    extra_entries: list[Entry] = []
    base_order = max((e.order_index for e in manifest_entries), default=0) + 1
    for i, raw_path in enumerate(args.extra_run):
        try:
            e = load_extra_run(Path(raw_path), manifest_entries=manifest_entries)
        except Exception as exc:  # noqa: BLE001 —— 缺文件/口径不符一律报错退出，不静默跳过
            print(f"[s4_report] extra run 加载失败：{exc}", file=sys.stderr)
            return 3
        e.order_index = base_order + i
        extra_entries.append(e)
        entries.append(e)
    if extra_entries:
        print(f"[s4_report] 追加 off-manifest 补充运行 {len(extra_entries)} 条")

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

    # ---- 消融 vs base（新增比较；base 取自 configs/experiment_matrix.yaml 的 ablations.base）
    # a = 消融、b = base；沿用 compare() 同一套 unit / 配对 bootstrap / CI / significant 口径。
    # 放在计划比较之后 → 已有比较行的顺序与内容**逐字节不变**。
    ablation_base = load_ablation_base()
    for abl_id, base_id in _ablation_pairs(entries, ablation_base):
        abl_scopes = sorted(
            {
                (e.eval_set, e.split, e.track)
                for e in entries
                if e.role == "main" and e.config_id == abl_id
            }
        )
        for eval_set, split, track in abl_scopes:
            key = (abl_id, base_id, "", eval_set, split, track)
            if key in seen:
                continue
            seen.add(key)
            row = compare(
                entries,
                a_id=abl_id,
                b_id=base_id,
                eval_set=eval_set,
                split=split,
                track=track,
                results_dir=results_dir,
                n_boot=args.n_boot,
                boot_seed=args.boot_seed,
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
            row = {
                "config_id": e.config_id,
                "track": e.track,
                "eval_set": e.eval_set,
                "split": e.split,
                "seed": e.seed,
                **metrics,
            }
            if e.config_id == "LG2":
                # 只**新增**标注列，不改动任何已算出的统计量。
                row["cost_metrics_note"] = (
                    "token/成本不可用（LG2 记账缺陷：角色级累计 usage 被重复累加）；"
                    "tool_calls 与 MiniAgent 口径不同，不可比"
                )
            process_rows.append(row)

    # ---- 噪声底 / 漂移 / 契约
    floors: list[dict[str, Any]] = []
    for eval_set, split in {(e.eval_set, e.split) for e in entries if e.role == "main"}:
        floor = noise_floor(entries, eval_set=eval_set, split=split, track="A", results_dir=results_dir)
        if floor is not None:
            floors.append(floor)
    # 集合遍历顺序不确定 → 排序固定，保证多次重跑的 summary.json 逐字节一致。
    floors.sort(key=lambda f: (str(f["split"]), str(f["eval_set"])))
    drifts = drift_report(entries, results_dir=results_dir)
    contracts = contract_gate(entries, results_dir=results_dir)

    # ---- 披露（独立审计要求；不改动任何已算出的统计量）
    uncomputable = _uncomputable_comparisons(entries, comparisons, ablation_base=ablation_base)
    unscored = _unscored_runs(entries, results_dir)
    effect_vs_noise = _effect_vs_noise_floor(comparisons, floors)
    disclosures = build_disclosures(
        entries=entries,
        comparisons=comparisons,
        floors=floors,
        drifts=drifts,
        contracts=contracts,
        uncomputable=uncomputable,
        unscored=unscored,
        effect_vs_noise=effect_vs_noise,
        extra_entries=extra_entries,
    )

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
            extra_sections=_disclosure_sections(disclosures),
        )
    if process_rows:
        _write_csv(process_rows, out_prefix.with_name(out_prefix.name + "_process.csv"))
    # 契约 json：只**新增**披露字段，判定值（passed / calls_equal / token_ratio 等）一律保持原样。
    contract_out = [
        {
            **c,
            "disclosure": (
                "token_ratio 与 token 数受 LG2 记账缺陷污染 → 不可用；"
                "tool_calls 两侧口径不同 → 不可比；calls_equal=false 为真实差异。"
                "该门禁对本次 LG2 运行不可裁定。"
            ),
        }
        for c in contracts
    ]
    (out_prefix.with_name(out_prefix.name + "_contract.json")).write_text(
        json.dumps(contract_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
        # ---- 以下为新增披露字段（不改动上面任何已算出的统计量）
        "uncomputable_comparisons": disclosures["uncomputable_comparisons"],
        "unscored_runs": disclosures["unscored_runs"],
        "effect_vs_noise_floor": disclosures["effect_vs_noise_floor"],
        "noise_floor_flags": disclosures["noise_floor_flags"],
        "drift_disclosure": disclosures["drift_disclosure"],
        "lg2_contract_disclosure": disclosures["lg2_contract_disclosure"],
        "off_manifest_extra_runs": disclosures["off_manifest_extra_runs"],
        "p1dev_clean29_missing": disclosures["p1dev_clean29_missing"],
        "caliber_statement": disclosures["caliber_statement"],
        "disclosures": disclosures,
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
