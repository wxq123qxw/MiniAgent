"""S5 Trace 面板的**只读**数据访问层。

硬约束（根会话指令）：
- 只读：`runs/`、`results/`、`artifacts/eval/` 一律不写、不改、不删（本模块只做 `open(..., "r")`）；
- 不重跑任何推理；不依赖 GPU / 外网；
- **不读金标**：本模块完全不碰 `artifacts/eval/`，避免绕过 locked 守卫与访问日志；
- 不 import `miniagent` / `lgbaseline`，因此面板与评测运行时完全解耦（也不会触发任何副作用）。

数据现实（S4 落盘格式，见 docs/门禁记录.md §S4）：
- 每个 run 目录有 `config.json` / `summary.json` / `items.jsonl` / `predictions.json`
  / `records/<idx>.json` / `items/<idx>.json`；
- **S4 的 47 个 run 全部没有 `spans.jsonl`**（`run_agent.py` 用 `NullTraceWriter`），
  因此磁盘上没有角色级 / 单次调用级的时间戳与 token 明细；
- `runs/s5_demo/` 下有 1 个带真实 span 的 run（阶段 4 接线后产出），span 通道已在真实 run 上验证；
- item 级分数在 `results/metrics_<run_id>.json` 的 `task1.items` / `task2.items`。
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any

__all__ = ["DataStore", "PanelDataError", "default_root"]

_SEED_RE = re.compile(r"_s(\d+)$")
_CONTENT_REF_RE = re.compile(r"^content/[0-9a-f]{40}\.txt$")


def _sanitize_item_score(item: dict[str, Any]) -> dict[str, Any]:
    """把 item 分里的 `*_problems` 换成计数（审计 P2-1）。

    P1 打分器的 `l1a_problems` / `l1b_problems` 会带出 locked 条目的题干词/句
    （「缺少词条: {w}」/「缺少句条: {s}」）。面板只保留 `*_problems_count`，
    文本一律不外泄；其余字段原样保留。
    """
    out: dict[str, Any] = {}
    for key, value in item.items():
        if key.endswith("_problems"):
            if isinstance(value, (list, tuple)):
                out[f"{key}_count"] = len(value)
            elif value is None:
                out[f"{key}_count"] = 0
            else:
                out[f"{key}_count"] = 1
        else:
            out[key] = value
    return out


class PanelDataError(Exception):
    """数据层错误；由 API 层映射成 404 / 400。"""


def default_root() -> Path:
    """面板数据根目录：环境变量 `P2_PANEL_ROOT` 优先，否则取仓库根（web/backend/x.py → parents[2]）。"""
    env = os.environ.get("P2_PANEL_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


class _JsonCache:
    """按 (mtime_ns, size) 失效的 JSON 缓存：只读，且不会把过期数据当成新数据。"""

    def __init__(self) -> None:
        self._store: dict[str, tuple[int, int, Any]] = {}

    def get(self, path: Path) -> Any:
        st = path.stat()
        key = str(path)
        hit = self._store.get(key)
        if hit is not None and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            return hit[2]
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        self._store[key] = (st.st_mtime_ns, st.st_size, data)
        return data

    def get_optional(self, path: Path) -> Any | None:
        return self.get(path) if path.is_file() else None


class DataStore:
    """只读数据访问。`root` 之外的一切路径都拒绝。"""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else default_root()
        self.runs_dir = self.root / "runs"
        self.results_dir = self.root / "results"
        self._cache = _JsonCache()

    # ------------------------------------------------------------------ 路径安全
    def _inside_root(self, path: Path) -> Path:
        resolved = path.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise PanelDataError(f"路径越界（只允许 {self.root} 之内）：{path}")
        return resolved

    # ------------------------------------------------------------------ run 发现
    def _run_dirs(self) -> list[tuple[str, Path]]:
        """返回 [(group, run_dir)]；group ∈ {s4, s4_extra, s4a, s4b, s5_demo, legacy}。

        同名 run 的去重：不同 group 复用同一个 `run_id` 时（例如 `runs/s5_demo/` 的 demo run
        与 `runs/s4a/` 的消融 run 同名），面板的接口一律以 `run_id` 为键，
        出现两份会让 `/api/runs/{run_id}/...` 指向不明。此处**优先保留带 `spans.jsonl` 的那份**
        （真实 trace 信息更全），否则保留先扫到的那份。
        """
        grouped = ("s4", "s4_extra", "s4a", "s4b", "s5_demo")
        candidates: dict[str, list[tuple[str, Path]]] = {}

        def _collect(group: str, base: Path, skip: tuple[str, ...] = ()) -> None:
            if not base.is_dir():
                return
            for d in sorted(base.iterdir()):
                if (
                    d.is_dir()
                    and d.name not in skip
                    and (d / "summary.json").is_file()
                ):
                    candidates.setdefault(d.name, []).append((group, d))

        for group in grouped:
            _collect(group, self.runs_dir / group)
        _collect("legacy", self.runs_dir, skip=grouped)

        out: list[tuple[str, Path]] = []
        for cands in candidates.values():
            out.append(
                next((c for c in cands if (c[1] / "spans.jsonl").is_file()), cands[0])
            )
        out.sort(key=lambda gd: (grouped.index(gd[0]) if gd[0] in grouped else len(grouped), gd[1].name))
        return out

    def run_dir(self, run_id: str) -> Path:
        """按 run_id 取目录；只接受**已发现**的 run_id（防路径穿越）。"""
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise PanelDataError(f"非法 run_id：{run_id!r}")
        for _group, d in self._run_dirs():
            if d.name == run_id:
                return d
        raise PanelDataError(f"未找到 run：{run_id}")

    def manifest(self) -> dict[str, Any]:
        try:
            data = self._cache.get_optional(self.runs_dir / "s4" / "manifest.json")
        except Exception:  # noqa: BLE001 —— manifest 损坏不影响 run 列表本身
            return {"entries": []}
        return data if isinstance(data, dict) else {"entries": []}

    def _manifest_by_run(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for entry in self.manifest().get("entries", []) or []:
            run_dir = entry.get("run_dir")
            if isinstance(run_dir, str):
                out[Path(run_dir).name] = entry
        return out

    # ------------------------------------------------------------------ metrics / results
    def metrics(self, run_id: str) -> dict[str, Any] | None:
        path = self.results_dir / f"metrics_{run_id}.json"
        if not path.is_file():
            return None
        try:
            data = self._cache.get(path)
        except Exception as exc:  # noqa: BLE001 —— 损坏的打分产物给出可读错误
            raise PanelDataError(f"metrics 损坏：{path.name}（{type(exc).__name__}: {exc}）") from exc
        return data if isinstance(data, dict) else None

    def s4_summary(self) -> dict[str, Any]:
        try:
            data = self._cache.get_optional(self.results_dir / "s4_summary.json")
        except Exception:  # noqa: BLE001
            return {}
        return data if isinstance(data, dict) else {}

    def comparisons(self) -> list[dict[str, Any]]:
        path = self.results_dir / "s4_comparisons.csv"
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]

    def process_rows(self) -> list[dict[str, Any]]:
        path = self.results_dir / "s4_process.csv"
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]

    # ------------------------------------------------------------------ run 级信息
    def run_info(self, run_id: str) -> dict[str, Any]:
        group = ""
        d: Path | None = None
        for g, cand in self._run_dirs():
            if cand.name == run_id:
                group, d = g, cand
                break
        if d is None:
            raise PanelDataError(f"未找到 run：{run_id}")
        return self._build_run(group, d, self._manifest_by_run().get(run_id))

    def runs(self) -> list[dict[str, Any]]:
        manifest_by_run = self._manifest_by_run()
        return [self._build_run(g, d, manifest_by_run.get(d.name)) for g, d in self._run_dirs()]

    def _build_run(self, group: str, d: Path, entry: dict[str, Any] | None) -> dict[str, Any]:
        """容错包装（审计 P2-6）：单个 run 的 summary/config/metrics 损坏不能让 `/api/runs` 整表 500。

        损坏的 run 仍然出现在列表里，带 `corrupted=true` 与 `error`（前端可显示），
        但 `token_usable=false` —— 不把读不出来的数字当可用。
        """
        try:
            info = self._build_run_strict(group, d, entry)
        except Exception as exc:  # noqa: BLE001 —— 只读面板：宁可标损坏，也不整表失败
            info = {
                "run_id": d.name,
                "group": group,
                "config_id": (entry or {}).get("config_id") or "?",
                "variant": (entry or {}).get("variant") or "",
                "framework": (entry or {}).get("framework") or "unknown",
                "backend": "unknown",
                "track": (entry or {}).get("track") or "",
                "task": "",
                "eval_set": (entry or {}).get("eval_set") or "",
                "split": (entry or {}).get("split") or "",
                "seed": (entry or {}).get("seed"),
                "n_items": None,
                "n_failed_items": None,
                "wall_seconds": None,
                "llm_calls_total": None,
                "llm_calls_mean": None,
                "tool_calls_total": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "cached_tokens": None,
                "cost_usd": None,
                "latency_ms_p50": None,
                "latency_ms_p95": None,
                "retries_total": None,
                "truncated_calls": None,
                "parse_ok_rate": None,
                "termination_counts": {},
                "degraded_items": None,
                "compliance": None,
                "config_sha256": None,
                "score": None,
                "item_metrics": None,
                "has_metrics": False,
                "has_spans": (d / "spans.jsonl").is_file(),
                "manifest": entry,
                "token_usable": False,
                "is_lg2": False,
                "is_langgraph": False,
                "latency_recorded": False,
                "corrupted": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
        info.setdefault("corrupted", False)
        info.setdefault("error", None)
        return info

    def _build_run_strict(self, group: str, d: Path, entry: dict[str, Any] | None) -> dict[str, Any]:
        summary = self._cache.get(d / "summary.json")
        config = self._cache.get_optional(d / "config.json") or {}
        metrics = self.metrics(d.name)
        config_id = summary.get("config_id") or config.get("config_id") or (entry or {}).get("config_id") or "?"
        framework = (
            config.get("framework")
            or summary.get("framework")
            or (entry or {}).get("framework")
            or "unknown"
        )
        seed = None
        seeds = config.get("seeds")
        if isinstance(seeds, list) and seeds:
            seed = seeds[0]
        elif entry and entry.get("seed") is not None:
            seed = entry.get("seed")
        else:
            m = _SEED_RE.search(d.name)
            if m:
                seed = int(m.group(1))
        score = None
        item_metrics = None
        if metrics:
            ms = metrics.get("summary") or {}
            score = ms.get("Task1_score", ms.get("Task2_score"))
            for key in ("task1", "task2"):
                if isinstance(metrics.get(key), dict):
                    item_metrics = metrics[key].get("item_metrics")
                    break
        is_lg2 = config_id == "LG2"
        is_langgraph = framework == "langgraph"
        return {
            "run_id": d.name,
            "group": group,
            "config_id": config_id,
            "variant": summary.get("variant") or config.get("variant") or (entry or {}).get("variant") or "",
            "framework": framework,
            "backend": summary.get("backend") or config.get("backend") or framework,
            "track": summary.get("track") or config.get("track") or (entry or {}).get("track") or "",
            "task": summary.get("task") or config.get("task") or "",
            "eval_set": summary.get("eval_set") or config.get("eval_set") or "",
            "split": summary.get("split") or config.get("split") or "",
            "seed": seed,
            "n_items": summary.get("n_items"),
            "n_failed_items": summary.get("n_failed_items"),
            "wall_seconds": summary.get("wall_seconds"),
            "llm_calls_total": summary.get("llm_calls_total"),
            "llm_calls_mean": summary.get("llm_calls_mean"),
            "tool_calls_total": summary.get("tool_calls_total"),
            "prompt_tokens": summary.get("prompt_tokens"),
            "completion_tokens": summary.get("completion_tokens"),
            "cached_tokens": summary.get("cached_tokens"),
            "cost_usd": summary.get("cost_usd"),
            "latency_ms_p50": summary.get("latency_ms_p50"),
            "latency_ms_p95": summary.get("latency_ms_p95"),
            "retries_total": summary.get("retries_total"),
            "truncated_calls": summary.get("truncated_calls"),
            "parse_ok_rate": summary.get("parse_ok_rate"),
            "termination_counts": summary.get("termination_counts") or {},
            "degraded_items": summary.get("degraded_items"),
            "compliance": summary.get("compliance"),
            "config_sha256": summary.get("config_sha256") or config.get("config_sha256"),
            "score": score,
            "item_metrics": item_metrics,
            "has_metrics": metrics is not None,
            "has_spans": (d / "spans.jsonl").is_file(),
            "manifest": entry,
            # ---- 如实标注的口径标记（UI 必须显示）----
            "token_usable": not is_lg2,
            "is_lg2": is_lg2,
            "is_langgraph": is_langgraph,
            "latency_recorded": bool(summary.get("latency_ms_p50")),
        }

    def run_detail(self, run_id: str) -> dict[str, Any]:
        d = self.run_dir(run_id)
        info = self.run_info(run_id)
        try:
            summary = self._cache.get(d / "summary.json")
            config = self._cache.get_optional(d / "config.json") or {}
            metrics = self.metrics(run_id) or {}
        except Exception as exc:  # noqa: BLE001 —— 损坏的 run 给出可读错误，而不是裸 500
            raise PanelDataError(f"run {run_id} 数据损坏：{type(exc).__name__}: {exc}") from exc
        corpus: dict[str, Any] = {}
        for key in ("task1", "task2"):
            block = metrics.get(key)
            if isinstance(block, dict):
                corpus = {
                    k: v
                    for k, v in block.items()
                    # 审计 P2-1：`*_problems` 可能带出 locked 题干词/句，语料级也一律不外泄
                    if k not in ("items", "detail", "signatures") and not k.endswith("_problems")
                }
                break
        return {
            "run": info,
            "summary": summary,
            "config": config,
            "metrics_summary": metrics.get("summary") or {},
            "corpus": corpus,
            "excluded_idx": metrics.get("excluded_idx") or [],
            "bert_fingerprint": metrics.get("bert_fingerprint"),
        }

    # ------------------------------------------------------------------ item 级
    def items(self, run_id: str) -> list[dict[str, Any]]:
        """读 `items.jsonl`（容忍末行截断）。"""
        d = self.run_dir(run_id)
        path = d / "items.jsonl"
        rows: list[dict[str, Any]] = []
        if not path.is_file():
            return rows
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # 容忍末行截断（方案 §7.10）
        rows.sort(key=lambda r: (r.get("idx") is None, r.get("idx")))
        return rows

    def item_scores(self, run_id: str) -> dict[int, dict[str, Any]]:
        """从 `results/metrics_<run_id>.json` 取 item 级分数（没有就打分产物 → 空）。

        审计 P2-1：P1 打分器的 `l1a_problems` / `l1b_problems` 会带出 locked 条目的
        **题干词/句**（形如「缺少词条: {w}」/「缺少句条: {s}」）。面板只保留计数
        （`l1a_problems_count` / `l1b_problems_count`），文本一律不外泄。
        """
        metrics = self.metrics(run_id)
        if not metrics:
            return {}
        out: dict[int, dict[str, Any]] = {}
        for key in ("task1", "task2"):
            block = metrics.get(key)
            if isinstance(block, dict) and isinstance(block.get("items"), list):
                for it in block["items"]:
                    if isinstance(it, dict) and isinstance(it.get("idx"), int):
                        out[it["idx"]] = _sanitize_item_score(it)
        return out

    def record(self, run_id: str, idx: int) -> dict[str, Any] | None:
        """`records/<idx>.json`：模型**预测**记录（不是金标）。"""
        d = self.run_dir(run_id)
        path = self._inside_root(d / "records" / f"{int(idx)}.json")
        try:
            data = self._cache.get_optional(path)
        except Exception as exc:  # noqa: BLE001
            raise PanelDataError(f"record 损坏：{path.name}（{type(exc).__name__}: {exc}）") from exc
        return data if isinstance(data, dict) else None

    # ------------------------------------------------------------------ span / content
    def spans(self, run_id: str) -> tuple[list[dict[str, Any]], int]:
        """读 `spans.jsonl`；返回 (spans, 跳过的非法行数)。S4 的 run 没有这个文件。"""
        d = self.run_dir(run_id)
        path = d / "spans.jsonl"
        spans: list[dict[str, Any]] = []
        skipped = 0
        if not path.is_file():
            return spans, skipped
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    spans.append(json.loads(line))
                except json.JSONDecodeError:
                    skipped += 1
        return spans, skipped

    def content(self, run_id: str, ref: str) -> str:
        """content sidecar 全文；`ref` 必须是 `content/<sha1>.txt`。"""
        if not _CONTENT_REF_RE.match(ref or ""):
            raise PanelDataError(f"非法 content 引用：{ref!r}")
        d = self.run_dir(run_id)
        path = self._inside_root(d / ref)
        if not path.is_file():
            raise PanelDataError(f"content 不存在：{ref}")
        return path.read_text(encoding="utf-8")
