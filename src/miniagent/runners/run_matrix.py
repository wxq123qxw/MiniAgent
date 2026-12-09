"""S4 矩阵运行器（方案 §9；口径见 `docs/预注册.md` §3/§4/§10）。

**唯一真源**是 `configs/experiment_matrix.yaml`（配置清单、seed 策略、能否碰 locked）。
本运行器只做四件事：

1. 把矩阵展开成 ``(seed, config, track, eval_set, split, variant, role)`` 的执行计划；
2. **每个 seed 内按 seed 派生的确定性随机序**跑配置（`run_agent.config_order_for_seed`）——
   前缀缓存缓解：避免「先跑 B0、后跑 A2」把 vLLM 缓存冷热当成配置差异；
3. **每个 seed 块末尾补跑一次 B0 作漂移对照**（``role="drift"``）；
4. 逐条以子进程调用既有运行器（`run_baseline` / `run_b0n` / `run_trivial` / `run_agent`），
   产出与单配置运行同构的 run 目录，并写 `runs/<matrix>/manifest.json` 供 `scripts/s4_report.py` 消费。

**locked 暴露面**：只有 `locked_policy.allowed_config_ids` 里的配置可以碰 locked 与官方 125；
越界条目会被**跳过并记进 manifest 的 `skipped`**，不会静默执行。

用法（单行）::

    python -m miniagent.runners.run_matrix --out runs/s4 --tracks A --fresh
    python -m miniagent.runners.run_matrix --out runs/s4 --dry-run          # 只打印计划
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from miniagent.runners.run_agent import CONFIG_IDS as AGENT_CONFIG_IDS
from miniagent.runners.run_agent import config_order_for_seed

ROOT = Path(__file__).resolve().parents[3]
MATRIX_PATH = ROOT / "configs" / "experiment_matrix.yaml"

#: 走 `run_baseline` 的配置（单次直答 / few-shot）。
BASELINE_CONFIGS = ("B0", "B1")
#: 走 `run_b0n` 的配置（计算量对齐）。
B0N_CONFIGS = ("B0N",)
#: 走 `run_decomp` 的配置（三段分解，无工具；B3 加确定性校验与重试）。
DECOMP_CONFIGS = ("B2", "B3")
#: 走 `run_trivial` 的配置（task2 平凡基线，两个变体各一个 run）。
TRIVIAL_CONFIGS = ("TRIV",)
TRIVIAL_VARIANTS = ("all1", "all0")


def _parse_eval_set(spec: str) -> tuple[str, str | None]:
    """``name:split`` → ``(name, split)``；没有冒号则 split=None。"""
    if ":" in spec:
        name, split = spec.split(":", 1)
        return name, split or None
    return spec, None


def _is_locked(eval_set: str, split: str | None) -> bool:
    return split == "locked" or "official" in eval_set


def load_matrix(path: Path = MATRIX_PATH) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_plan(
    matrix: dict[str, Any],
    *,
    tracks: list[str],
    only_configs: list[str] | None = None,
    b0n_n: int = 3,
    scope: str = "main",
    ablation_eval_sets: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """展开执行计划。返回 ``(entries, skipped)``。

    ``scope``：

    - ``main``（默认，**节流指令口径**）：主配置只跑 locked + 官方 125；次配置只跑 dev。
    - ``all``：按矩阵里每个配置列出的全部 eval_sets 跑（成本高，仅调试用）。

    entries 已按「seed 块 → seed 派生顺序 → 末尾漂移 B0」排好序。
    """
    defaults = matrix.get("defaults") or {}
    seeds_main = [int(s) for s in defaults.get("seeds_main") or []]
    seeds_secondary = [int(s) for s in defaults.get("seeds_secondary") or []]
    allowed = set((matrix.get("locked_policy") or {}).get("allowed_config_ids") or [])
    ablation_eval_sets = ablation_eval_sets or ["eval_task1_testlike:dev"]

    per_seed: dict[int, list[dict[str, Any]]] = {}
    skipped: list[dict[str, Any]] = []

    def _add(
        *,
        cid: str,
        track: str,
        spec: str,
        seed: int,
        framework: str,
        variant: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        eval_set, split = _parse_eval_set(spec)
        if _is_locked(eval_set, split) and cid not in allowed:
            skipped.append(
                {
                    "config_id": cid,
                    "eval_set": eval_set,
                    "split": split,
                    "track": track,
                    "reason": "不在 locked_policy.allowed_config_ids 内",
                }
            )
            return
        per_seed.setdefault(seed, []).append(
            {
                "config_id": cid,
                "track": track,
                "eval_set": eval_set,
                "split": split,
                "seed": seed,
                "variant": variant,
                "role": "main",
                "framework": framework,
                "b0n_n": b0n_n,
                **(extra or {}),
            }
        )

    for cfg in matrix.get("configs") or []:
        cid = str(cfg["id"])
        if only_configs and cid not in only_configs:
            continue
        framework = str(cfg.get("framework", "none"))
        if (
            framework in ("miniagent", "langgraph")
            and cid not in AGENT_CONFIG_IDS
            and cid not in DECOMP_CONFIGS
        ):
            skipped.append(
                {
                    "config_id": cid,
                    "reason": f"run_agent 未实现该配置（当前支持：{list(AGENT_CONFIG_IDS)}）",
                }
            )
            continue
        policy = str(cfg.get("seed_policy", "none"))
        if policy == "main":
            seeds = seeds_main
        elif policy == "secondary":
            seeds = seeds_secondary
        else:
            # seed_policy=none（如 TRIV）：用 secondary 的第一个 seed 占位
            seeds = seeds_secondary[:1]
        specs = [str(s) for s in (cfg.get("eval_sets") or [])]
        if scope == "main":
            if policy == "main":
                specs = [s for s in specs if _is_locked(*_parse_eval_set(s))]
            elif policy == "secondary":
                specs = [s for s in specs if not _is_locked(*_parse_eval_set(s))]
        for track in cfg.get("tracks") or []:
            if track not in tracks:
                continue
            for spec in specs:
                for seed in seeds:
                    variants = TRIVIAL_VARIANTS if cid in TRIVIAL_CONFIGS else ("",)
                    for variant in variants:
                        _add(
                            cid=cid,
                            track=track,
                            spec=spec,
                            seed=seed,
                            framework=str(cfg.get("framework", "none")),
                            variant=variant,
                        )

    # ---- 消融（矩阵的 ablations 段；base=A2，secondary seed，dev 集）
    abl = matrix.get("ablations") or {}
    track_only = {str(k): [str(t) for t in v] for k, v in (abl.get("track_only") or {}).items()}
    for cid in [str(x) for x in (abl.get("run") or [])]:
        if only_configs and cid not in only_configs:
            continue
        for track in tracks:
            # 先判轨限制：仅 B 轨的消融在 track A 下应记「track_only」，而不是「未实现」。
            if cid in track_only and track not in track_only[cid]:
                skipped.append(
                    {
                        "config_id": cid,
                        "track": track,
                        "reason": f"track_only 限制：只允许 {track_only[cid]}（本次只跑 {tracks}）",
                    }
                )
                continue
            if cid not in AGENT_CONFIG_IDS:
                skipped.append(
                    {
                        "config_id": cid,
                        "track": track,
                        "reason": "消融臂映射尚未接进 run_agent（ABL_* → supervisor 开关）",
                    }
                )
                continue
            for spec in ablation_eval_sets:
                for seed in seeds_secondary:
                    _add(
                        cid=cid,
                        track=track,
                        spec=spec,
                        seed=seed,
                        framework="miniagent",
                        extra={"base": str(abl.get("base", "A2"))},
                    )

    entries: list[dict[str, Any]] = []
    for seed in sorted(per_seed):
        block = per_seed[seed]
        ids = sorted({e["config_id"] for e in block})
        order = list(config_order_for_seed(seed, ids))
        rank = {cid: i for i, cid in enumerate(order)}
        block.sort(key=lambda e: (rank.get(e["config_id"], 999), e["eval_set"], e["split"] or "", e["variant"]))
        for index, e in enumerate(block):
            e["order_index"] = index
            entries.append(e)
        # ---- 末尾漂移对照：把该 seed 的主 B0 再跑一遍
        for e in list(block):
            if e["config_id"] != "B0" or e["role"] != "main":
                continue
            entries.append(
                {
                    **{k: v for k, v in e.items() if k != "order_index"},
                    "role": "drift",
                    "order_index": len(block),
                }
            )
    return entries, skipped


def _manifest_run_dir(path: Path) -> str:
    """manifest 里的 run_dir：优先写相对项目根的 POSIX 路径，落在根外则原样写绝对路径。"""
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _run_dir(out_root: Path, e: dict[str, Any]) -> Path:
    split = e["split"] or "all"
    variant = f"_{e['variant']}" if e.get("variant") else ""
    role = "_drift" if e["role"] == "drift" else ""
    return out_root / f"{e['config_id']}{variant}_{e['track']}_{e['eval_set']}_{split}_s{e['seed']}{role}"


def _command_for(e: dict[str, Any], out_dir: Path, concurrency: int) -> list[str]:
    py = sys.executable
    base = [py, "-m"]
    cid = e["config_id"]
    # TRIV 的 argparse **没有** --concurrency（平凡基线不调 LLM，没有并发闸门）；
    # 硬塞给它会让 argparse 以 exit=2 失败。故 TRIV 分支单独拼命令。
    if cid in TRIVIAL_CONFIGS:
        common = [
            "--eval-set", e["eval_set"],
            "--out", str(out_dir),
            "--track", e["track"],
        ]
        if e["split"]:
            common += ["--split", e["split"]]
        return base + ["miniagent.runners.run_trivial", "--variant", e["variant"], *common]
    common = [
        "--eval-set", e["eval_set"],
        "--out", str(out_dir),
        "--track", e["track"],
        "--concurrency", str(concurrency),
    ]
    if e["split"]:
        common += ["--split", e["split"]]
    if cid in BASELINE_CONFIGS:
        return base + ["miniagent.runners.run_baseline", "--config", cid, "--seed", str(e["seed"]), *common]
    if cid in B0N_CONFIGS:
        return base + ["miniagent.runners.run_b0n", "--n", str(e["b0n_n"]), "--seed", str(e["seed"]), *common]
    if cid in DECOMP_CONFIGS:
        return base + ["miniagent.runners.run_decomp", "--config", cid, "--seed", str(e["seed"]), *common]
    return base + ["miniagent.runners.run_agent", "--config", cid, "--seed", str(e["seed"]), *common]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S4 矩阵运行器")
    ap.add_argument("--out", required=True, help="run 根目录，例如 runs/s4")
    ap.add_argument("--tracks", default="A", help="逗号分隔，默认 A（副轨受额度限制）")
    ap.add_argument("--configs", default="", help="只跑这些配置（逗号分隔）")
    ap.add_argument("--b0n-n", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument(
        "--scope",
        choices=("main", "all"),
        default="main",
        help="main=节流口径（主配置只跑 locked+官方125，次配置只跑 dev）；all=矩阵列出的全部",
    )
    ap.add_argument(
        "--ablation-eval-sets",
        default="eval_task1_testlike:dev",
        help="消融跑的 dev 集（逗号分隔）",
    )
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    matrix = load_matrix()
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    only = [c.strip() for c in args.configs.split(",") if c.strip()] or None
    abl_sets = [s.strip() for s in args.ablation_eval_sets.split(",") if s.strip()]
    entries, skipped = build_plan(
        matrix,
        tracks=tracks,
        only_configs=only,
        b0n_n=args.b0n_n,
        scope=args.scope,
        ablation_eval_sets=abl_sets,
    )

    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root = out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "matrix_version": matrix.get("matrix_version"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tracks": tracks,
        "b0n_n": args.b0n_n,
        "entries": [],
        "skipped": skipped,
    }

    if args.dry_run:
        for e in entries:
            print(
                f"[plan] seed={e['seed']} #{e['order_index']:02d} {e['role']:<5} "
                f"{e['config_id']}{('/' + e['variant']) if e.get('variant') else ''} "
                f"{e['track']} {e['eval_set']}:{e['split'] or 'all'}"
            )
        print(f"[plan] 共 {len(entries)} 条，跳过 {len(skipped)} 条")
        return 0

    failures: list[str] = []

    def _write_manifest() -> None:
        """每条都落盘——**包括跳过的已完成条目**。

        踩坑：最初只在「真正执行」的条目之后写 manifest，续跑时已完成的条目
        `continue` 掉不写，导致最后一次 resume 之后 manifest 只剩 30/47 条，
        s4_report 因此只给 28 个 run 打了分（多种子比较被截成单 seed）。
        """
        (out_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    for index, e in enumerate(entries, start=1):
        out_dir = _run_dir(out_root, e)
        # 整轮已完成则跳过（单次命令最长 1 小时，矩阵需要分段续跑）
        if (
            args.resume
            and (out_dir / "summary.json").exists()
            and (out_dir / "items.jsonl").exists()
        ):
            print(f"[matrix] {index}/{len(entries)} 跳过已完成 {out_dir.name}", flush=True)
            manifest["entries"].append(
                {
                    **{k: v for k, v in e.items() if k != "b0n_n"},
                    "run_dir": _manifest_run_dir(out_dir),
                    "exit_code": 0,
                    "wall_seconds": 0.0,
                    "cached": True,
                }
            )
            _write_manifest()
            continue
        cmd = _command_for(e, out_dir, args.concurrency)
        if args.fresh:
            cmd.append("--fresh")
        if args.resume:
            cmd.append("--resume")
        print(f"[matrix] {index}/{len(entries)} {e['role']} {e['config_id']} → {out_dir.name}", flush=True)
        started = time.monotonic()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=_env())
        ok = proc.returncode == 0
        if not ok:
            failures.append(f"{out_dir.name} exit={proc.returncode}")
        manifest["entries"].append(
            {
                **{k: v for k, v in e.items() if k != "b0n_n"},
                "run_dir": _manifest_run_dir(out_dir),
                "exit_code": proc.returncode,
                "wall_seconds": round(time.monotonic() - started, 2),
            }
        )
        _write_manifest()
    _write_manifest()

    print(f"[matrix] 完成 {len(entries)} 条，失败 {len(failures)} 条")
    for f in failures:
        print("  ! " + f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
