"""回放与 cassette（方案 §7.10）。

- `read_spans()`：读 `spans.jsonl`，**容忍末行截断**（跳过非法行并记数）。
- `build_tree()`：从扁平 span 列表重建执行树（按 `parent_span_id`）。
- `replay()`：给定 run 目录，返回 `{spans, tree, summary, n_skipped_lines}`。
- `prompt_of()` / `output_of()`：按 `span_id` 从 content sidecar 还原全文。
- `Cassette`：`MINIAGENT_REPLAY=1` 时按「请求哈希 → 响应」离线重放，
  让单测与调试**不需要 GPU / API**。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CASSETTE_ENV = "MINIAGENT_REPLAY"


def read_spans(path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], int]:
    """读 spans.jsonl；返回 (spans, 被跳过的非法行数)。"""
    p = Path(path)
    if not p.exists():
        return [], 0
    spans: list[dict[str, Any]] = []
    skipped = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            spans.append(json.loads(line))
        except json.JSONDecodeError:
            skipped += 1  # 末行截断或写入中断
    return spans, skipped


def build_tree(spans: list[dict[str, Any]]) -> dict[str, Any]:
    """把扁平 span 列表重建成嵌套树。孤儿 span 挂到 `__orphans__`。"""
    nodes: dict[str, dict[str, Any]] = {}
    for s in spans:
        nodes[s["span_id"]] = {**s, "children": []}
    roots: list[dict[str, Any]] = []
    orphans: list[dict[str, Any]] = []
    for s in spans:
        node = nodes[s["span_id"]]
        parent = s.get("parent_span_id")
        if parent and parent in nodes:
            nodes[parent]["children"].append(node)
        elif parent:
            orphans.append(node)
        else:
            roots.append(node)

    def _sort(n: dict[str, Any]) -> None:
        n["children"].sort(key=lambda c: c.get("started_at") or 0.0)
        for c in n["children"]:
            _sort(c)

    for r in roots:
        _sort(r)
    return {"roots": roots, "orphans": orphans}


def replay(run_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """重建一次 run 的执行树。"""
    d = Path(run_dir)
    spans, skipped = read_spans(d / "spans.jsonl")
    summary_path = d / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    tree = build_tree(spans)
    return {
        "run_dir": str(d),
        "n_spans": len(spans),
        "n_skipped_lines": skipped,
        "spans": spans,
        "tree": tree,
        "summary": summary,
    }


def _content(run_dir: str | os.PathLike[str], span: dict[str, Any], key: str) -> str:
    ref = span.get(key)
    if not ref:
        return ""
    path = Path(run_dir) / ref
    return path.read_text(encoding="utf-8") if path.exists() else ""


def prompt_of(run_dir: str | os.PathLike[str], span: dict[str, Any]) -> str:
    """从 content sidecar 还原某个 span 的完整输入（prompt）。"""
    return _content(run_dir, span, "input_ref")


def output_of(run_dir: str | os.PathLike[str], span: dict[str, Any]) -> str:
    """从 content sidecar 还原某个 span 的完整输出。"""
    return _content(run_dir, span, "output_ref")


def find_span(spans: list[dict[str, Any]], span_id: str) -> dict[str, Any] | None:
    for s in spans:
        if s.get("span_id") == span_id:
            return s
    return None


# ------------------------------------------------------------------ cassette
def request_hash(payload: dict[str, Any]) -> str:
    """请求指纹：规范化 JSON 的 sha256（键序无关）。"""
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass
class Cassette:
    """离线重放：请求指纹 → 响应。

    - 录制模式（默认）：`record()` 追加到 `cassette.jsonl`。
    - 回放模式（`MINIAGENT_REPLAY=1`）：`lookup()` 命中则直接返回，否则抛错
      （**不**静默去调真实后端，否则「离线重放」会偷偷变成真实调用）。
    """

    path: Path
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Cassette":
        p = Path(path)
        entries: dict[str, dict[str, Any]] = {}
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                entries[row["hash"]] = row
        return cls(path=p, entries=entries)

    @property
    def replay_mode(self) -> bool:
        return os.environ.get(CASSETTE_ENV, "").strip() not in ("", "0", "false", "False")

    def lookup(self, payload: dict[str, Any]) -> dict[str, Any]:
        h = request_hash(payload)
        if h not in self.entries:
            raise KeyError(
                f"cassette 未命中（hash={h[:16]}…）。回放模式下不允许真实调用，"
                "请先在录制模式下跑一次，或检查请求是否与录制时一致。"
            )
        return self.entries[h]["response"]

    def record(self, payload: dict[str, Any], response: dict[str, Any]) -> str:
        h = request_hash(payload)
        if h in self.entries:
            return h
        self.entries[h] = {"hash": h, "request": payload, "response": response}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(
                json.dumps(
                    {"hash": h, "request": payload, "response": response}, ensure_ascii=False
                )
                + "\n"
            )
        return h
