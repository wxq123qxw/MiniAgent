"""评测集读取（runners 侧）。

**必须经 `miniagent.eval.gold` 的 accessor 读取**（审计 P1-2）：直接 `json.loads`
评测集文件会绕过 locked 守卫与 `gold_access.log` 审计轨迹。本模块因此只做两件事：
把评测集名解析成路径，然后转调 gold 的 accessor。

**只暴露 agent 可见字段**：金标（`ans_qa_words` / `ans_qa_sents` / `choose_id` /
`flag` / `answer` / `gold_emotion`）一律不返回，runner 因此不可能把金标拼进 prompt。

文件格式由方案 §5 固定：
    {"eval_set": str, "task": "task1"|"task2", "version": str, "seed": int,
     "splits": {"dev": [idx...], "locked": [idx...]} | {"all": [idx...]},
     "records": [ {...}, ... ]}
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from miniagent.eval import gold

TASK1_VISIBLE = ("idx", "title", "author", "content", "qa_words", "qa_sents", "choose")
TASK2_VISIBLE = ("idx", "que")
GOLD_KEYS = (
    "ans_qa_words",
    "ans_qa_sents",
    "choose_id",
    "flag",
    "answer",
    "gold_emotion",
    "align_confidence",
)


def eval_dir(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[3]  # src/miniagent/runners/x.py → 项目根
    return root / "artifacts" / "eval"


def eval_path(name: str, project_root: Path | None = None) -> Path:
    """把评测集名解析成路径；接受 `eval_task1_testlike` 或 `eval_task1_testlike.json`。"""
    fname = name if name.endswith(".json") else f"{name}.json"
    return eval_dir(project_root) / fname


def load_eval_set(
    name: str,
    *,
    split: str | None = None,
    project_root: Path | None = None,
    actor: str = "miniagent.runners",
) -> dict[str, Any]:
    """经 gold accessor 读取评测集。

    - 会往 `artifacts/eval/gold_access.log` 追加一条读取记录；
    - 受 locked 守卫约束：请求 `locked` / `all` / 未知 split 的受保护集合时，
      必须提供 `FROZEN_CONFIGS.json` 白名单，否则抛 `LockedAccessDenied`；
    - 返回的 blob 已按 split 物化（带 `materialized_split` 标记）。
    """
    path = eval_path(name, project_root)
    if not path.exists():
        raise FileNotFoundError(
            f"评测集不存在：{path}\n"
            "请先运行：python -m miniagent.eval.build_eval_sets --out artifacts/eval --seed 20261101"
        )
    return gold.load_eval_set(path, actor=actor, split=split)


def agent_items(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """把（已按 split 物化的）评测集记录转成 agent 可见字段，按 idx 升序。"""
    task = raw["task"]
    visible = TASK1_VISIBLE if task == "task1" else TASK2_VISIBLE
    out: list[dict[str, Any]] = []
    for rec in sorted(raw.get("records") or [], key=lambda r: r.get("idx", 0)):
        item = {k: rec.get(k) for k in visible}
        leaked = [k for k in GOLD_KEYS if k in item]
        if leaked:  # 防御：visible 元组里不该出现金标键
            raise AssertionError(f"内部错误：agent 可见字段包含金标 {leaked}")
        out.append(item)
    return out


def split_sizes(raw: dict[str, Any]) -> dict[str, int]:
    return {k: len(v) for k, v in (raw.get("splits") or {}).items()}
