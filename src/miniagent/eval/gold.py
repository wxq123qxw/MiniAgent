"""金标的**唯一**读取入口（方案 §5.5 / §7.1 / §20.5）。

规则
----
1. 本项目里**只有**本模块可以读金标：
   - ``vendor/p1/artifacts/task2_labels.json``（125 条人工 flag 标注）
   - ``vendor/p1/artifacts/task2_answer_refs.json``（答案参考答案代理）
   - ``artifacts/eval/*.json`` 里评测集的 ``ans_qa_words`` / ``ans_qa_sents`` /
     ``choose_id`` / ``flag`` / ``answer`` 等金标字段
   ``miniagent.{llm,tools,memory,graph,agents}`` **不得** import ``miniagent.eval``
   （由 ``tests/unit/test_gold_guard.py`` 的 import-graph 规则强制）。
2. 每次读取都往 ``artifacts/eval/gold_access.log`` 追加一行 JSON（谁、何时、读了什么）。
3. **locked 守卫**：读取 ``eval_task1_testlike:locked`` 或 ``task2_official_125``
   需要该 run 的 ``config_sha256`` 出现在 ``artifacts/eval/FROZEN_CONFIGS.json`` 的
   ``allowed[]`` 里。**默认拒绝**（含白名单文件缺失的情况），无论允许还是拒绝都往
   ``artifacts/eval/locked_access.log`` 追加一行 §20.5 格式的记录；拒绝时抛
   :class:`LockedAccessDenied`，由 CLI 转成**非零退出码**（禁止吞掉失败）。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VENDOR_P1_ROOT = PROJECT_ROOT / "vendor" / "p1"

EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"
GOLD_ACCESS_LOG = EVAL_DIR / "gold_access.log"
LOCKED_ACCESS_LOG = EVAL_DIR / "locked_access.log"
FROZEN_CONFIGS = EVAL_DIR / "FROZEN_CONFIGS.json"

VENDOR_TASK2_LABELS = VENDOR_P1_ROOT / "artifacts" / "task2_labels.json"
VENDOR_TASK2_ANSWER_REFS = VENDOR_P1_ROOT / "artifacts" / "task2_answer_refs.json"

#: 属于官方 125 条口径的评测集名（整个文件都是 locked）。
OFFICIAL_125 = "task2_official_125"
#: test-like 评测集名；其中 ``locked`` 分片是 locked。
TESTLIKE = "eval_task1_testlike"

#: §20.5：所有哈希用 64 位小写十六进制校验。
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

#: §20.5：「缺 ``preregistration_ref`` 则白名单无效」。置 False 可放宽（仅供
#: 白名单尚未定稿的过渡期），默认 True。
REQUIRE_PREREGISTRATION_REF = True

#: 允许用环境变量改写白名单路径（仅供测试注入临时白名单）。
FROZEN_CONFIGS_ENV = "P2_FROZEN_CONFIGS"


class LockedAccessDenied(RuntimeError):
    """读取 locked 评测集但该 run 不在冻结白名单里。"""


# ------------------------------------------------------------------ 日志


def utc_now() -> str:
    """UTC ISO8601（秒级，``Z`` 结尾），与 §20.5 的示例格式一致。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_jsonl(path: Path, obj: dict[str, Any]) -> Path:
    """往 JSONL 日志追加一行（UTF-8，不 BOM）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=False) + "\n")
    return path


def frozen_configs_path() -> Path:
    """白名单文件路径（默认 ``artifacts/eval/FROZEN_CONFIGS.json``）。"""
    env = os.environ.get(FROZEN_CONFIGS_ENV, "").strip()
    if env:
        return Path(env)
    return FROZEN_CONFIGS


# ------------------------------------------------------------------ 守卫


@dataclass
class AccessGuard:
    """一次金标读取的「访问者身份 + 目标集合」。

    ``config_sha256`` 是 run 解析后的配置哈希；只有它出现在白名单的 ``allowed[]``
    里，locked 读取才会被放行。
    """

    actor: str = "miniagent.eval"
    eval_set: str | None = None
    split: str | None = None
    config_sha256: str | None = None
    config_id: str | None = None
    track: str | None = None
    framework: str | None = None
    run_id: str | None = None
    allowlist_path: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def allowlist(self) -> Path:
        return Path(self.allowlist_path) if self.allowlist_path else frozen_configs_path()


def is_locked_source(eval_set: str | None, split: str | None) -> bool:
    """该来源是否属于 locked。

    - ``task2_official_125``：整个文件都是官方 125 条口径，**任何** split 都算 locked。
    - ``eval_task1_testlike``：只有 ``dev`` 分片不锁；``locked`` / 未知 / ``all``
      一律按「默认拒绝」处理（``all`` 会包含 locked 记录，不能放行）。
    """
    if not eval_set:
        return False
    if eval_set == OFFICIAL_125:
        return True
    if eval_set == TESTLIKE:
        return split != "dev"
    return False


def _load_allowlist(path: Path) -> tuple[dict[str, Any] | None, str]:
    """读白名单；返回 ``(内容, 失败原因)``。"""
    path = Path(path)
    if not path.exists():
        return None, "allowlist_missing"
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"allowlist_unreadable: {exc}"
    if not isinstance(blob, dict):
        return None, "allowlist_malformed"
    allowed = blob.get("allowed")
    if not isinstance(allowed, list) or not allowed:
        return None, "allowlist_empty"
    if REQUIRE_PREREGISTRATION_REF:
        ref = blob.get("preregistration_ref")
        if not isinstance(ref, str) or not SHA256_RE.match(ref):
            return None, "allowlist_missing_preregistration_ref"
    return blob, ""


def allowed_config_sha256s(blob: dict[str, Any]) -> set[str]:
    """白名单里所有**格式合法**的 ``config_sha256``。"""
    out: set[str] = set()
    for entry in blob.get("allowed") or []:
        if not isinstance(entry, dict):
            continue
        sha = entry.get("config_sha256")
        if isinstance(sha, str) and SHA256_RE.match(sha):
            out.add(sha)
    return out


def check_locked_access(
    guard: AccessGuard | None,
    *,
    eval_set: str | None = None,
    split: str | None = None,
    n_records: int = 0,
) -> dict[str, Any]:
    """locked 读取的放行判定；不通过则抛 :class:`LockedAccessDenied`。

    无论允许还是拒绝，都会往 ``artifacts/eval/locked_access.log`` 追加一行
    §20.5 格式的记录。
    """
    eval_set = eval_set if eval_set is not None else (guard.eval_set if guard else None)
    split = split if split is not None else (guard.split if guard else None)
    actor = guard.actor if guard else "miniagent.eval"
    allowlist = guard.allowlist() if guard else frozen_configs_path()

    blob, reason = _load_allowlist(allowlist)
    config_sha = guard.config_sha256 if guard else None
    allow = False
    if blob is not None:
        if not isinstance(config_sha, str) or not SHA256_RE.match(config_sha):
            reason = reason or "config_sha256_missing_or_malformed"
        elif config_sha in allowed_config_sha256s(blob):
            allow = True
            reason = ""
        else:
            reason = reason or "config_sha256_not_in_allowlist"

    decision = {
        "ts": utc_now(),
        "event": "locked_access",
        "actor": actor,
        "eval_set": eval_set,
        "split": split,
        "config_id": (guard.config_id if guard else None),
        "track": (guard.track if guard else None),
        "framework": (guard.framework if guard else None),
        "config_sha256": config_sha,
        "allowlist_file": _relative(allowlist),
        "decision": "allow" if allow else "deny",
        "run_id": (guard.run_id if guard else None),
        "n_records": n_records,
    }
    if not allow:
        decision["reason"] = reason or "denied_by_default"
    append_jsonl(LOCKED_ACCESS_LOG, decision)

    if not allow:
        raise LockedAccessDenied(
            f"拒绝读取 locked 评测集 {eval_set}:{split}——"
            f"{decision['reason']}；"
            f"请把该 run 的 config_sha256 登记进 {_relative(allowlist)} 的 allowed[]。"
        )
    return decision


def _relative(path: Path) -> str:
    """把绝对路径压成相对项目根的 posix 路径。

    项目之外的路径**不写绝对路径**（方案 §11.2：日志不写绝对路径中的用户名），
    只保留文件名。
    """
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return f"external:{path.name}"


# ------------------------------------------------------------------ 读取


def _log_gold_access(
    *,
    actor: str,
    source: Path,
    kind: str,
    eval_set: str | None,
    split: str | None,
    n_records: int,
    guard: AccessGuard | None,
) -> None:
    append_jsonl(
        GOLD_ACCESS_LOG,
        {
            "ts": utc_now(),
            "event": "gold_access",
            "actor": actor,
            "source": _relative(source),
            "kind": kind,
            "eval_set": eval_set,
            "split": split,
            "n_records": n_records,
            "run_id": (guard.run_id if guard else None),
            "config_id": (guard.config_id if guard else None),
        },
    )


def load_json_gold(
    path: Path,
    *,
    kind: str,
    actor: str = "miniagent.eval",
    guard: AccessGuard | None = None,
    source_eval_set: str | None = None,
    split: str | None = None,
) -> Any:
    """读一个金标 JSON 文件，并按规则记日志 + 过 locked 守卫。

    ``source_eval_set`` 用于「文件本身没写 ``eval_set`` 字段」的情况（例如
    ``task2_labels.json`` 实际就是官方 125 条口径）。
    """
    path = Path(path)
    blob = json.loads(path.read_text(encoding="utf-8"))

    eval_set = source_eval_set
    if eval_set is None and isinstance(blob, dict):
        eval_set = blob.get("eval_set")
    if eval_set is None:
        eval_set = path.stem

    effective_split = split if split is not None else (guard.split if guard else None)
    n_records = _count_records(blob)

    if is_locked_source(eval_set, effective_split):
        check_locked_access(
            guard, eval_set=eval_set, split=effective_split, n_records=n_records
        )

    _log_gold_access(
        actor=actor,
        source=path,
        kind=kind,
        eval_set=eval_set,
        split=effective_split,
        n_records=n_records,
        guard=guard,
    )
    return blob


def _count_records(blob: Any) -> int:
    if isinstance(blob, list):
        return len(blob)
    if isinstance(blob, dict):
        for key in ("records", "dev", "all"):
            value = blob.get(key)
            if isinstance(value, list):
                return len(value)
        if isinstance(blob.get("refs"), dict):
            return len(blob["refs"])
    return 0


def load_task2_labels(
    *,
    actor: str = "miniagent.eval",
    guard: AccessGuard | None = None,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """官方 125 条人工 flag 标注（``task2_labels.json`` 的 ``records``）。

    返回的记录**不含** ``answer`` 字段——答案相似度必须走
    ``task2_answer_refs.json`` 代理，否则 P1 的
    ``n_ref_from_annotation_proxy`` 口径会被改掉。
    """
    path = Path(path or VENDOR_TASK2_LABELS)
    blob = load_json_gold(
        path,
        kind="task2_labels",
        actor=actor,
        guard=guard,
        source_eval_set=OFFICIAL_125,
    )
    records = blob.get("records") if isinstance(blob, dict) else blob
    return list(records or [])


def load_task2_answer_refs(
    *,
    actor: str = "miniagent.eval",
    guard: AccessGuard | None = None,
    path: Path | None = None,
) -> dict[str, str]:
    """官方 125 条的答案**代理**参考（``task2_answer_refs.json`` 的 ``refs``）。"""
    path = Path(path or VENDOR_TASK2_ANSWER_REFS)
    blob = load_json_gold(
        path,
        kind="task2_answer_refs",
        actor=actor,
        guard=guard,
        source_eval_set=OFFICIAL_125,
    )
    refs = blob.get("refs") if isinstance(blob, dict) else blob
    return {str(k): str(v) for k, v in (refs or {}).items()}


def load_eval_set(
    path: Path,
    *,
    actor: str = "miniagent.eval",
    guard: AccessGuard | None = None,
    split: str | None = None,
) -> dict[str, Any]:
    """读一个评测集 JSON（``artifacts/eval/*.json``）。

    **只物化请求的 split**（审计 P1-1）：受保护集合（``eval_task1_testlike``）的
    ``locked`` 记录不得随 ``dev`` 一起返回给调用方——否则「读 dev」会把 104 条 locked
    金标一并带出来，locked 守卫就形同虚设。返回的 blob 会带 ``materialized_split``
    标记，调用方不应再自行按 split 过滤。
    """
    blob = load_json_gold(
        Path(path),
        kind="eval_set",
        actor=actor,
        guard=guard,
        split=split,
    )
    if not isinstance(blob, dict):
        return {"records": blob}

    splits = blob.get("splits") or {}
    if split is not None and split in splits:
        wanted = splits[split]
        records = list(blob.get("records") or [])
        wanted_set = set(wanted)
        eval_set_name = blob.get("eval_set")
        # 位置语义兜底**只对非受保护集合生效**（审计 P3）：受保护集合一旦触发兜底，
        # 会把 locked 记录连同金标一起返回，守卫就失效了。受保护集合一律严格按 idx 过滤，
        # 若过滤后数量与 split 声明不符，由 coverage 暴露而不是静默放行。
        protected = eval_set_name in (TESTLIKE, OFFICIAL_125)
        if (
            not protected
            and len(wanted) == len(records)
            and wanted_set != {r.get("idx") for r in records}
        ):
            filtered = records
        else:
            filtered = [r for r in records if r.get("idx") in wanted_set]
        out = dict(blob)
        out["records"] = filtered
        out["materialized_split"] = split
        return out
    return blob


def load_eval_set_meta(
    path: Path,
    *,
    actor: str = "miniagent.eval",
) -> dict[str, Any]:
    """读一个评测集 JSON 的**只读元信息**（**不返回任何记录 / 金标**）。

    返回值只含四个维度：

    - ``eval_set``：评测集名（与文件里的 ``eval_set`` 字段一致；缺字段时回落到文件名）；
    - ``task``：``task1`` / ``task2``；
    - ``version`` / ``seed``：评测集版本与生成 seed；
    - ``splits``：**各分片的条数**（``{"dev": 45, "locked": 104}``），**不是 idx 列表**。

    **为什么不过 locked 守卫**：本 accessor **不返回任何记录**，因此它不构成
    「读到金标」这一事实——守卫要防的是 locked 记录（含答案 / flag / choose_id）
    被物化出来给人看。这里只暴露集合的名字、任务、版本与**条数**，
    拿不到任何一条记录的内容，也无从据此反推任何一条答案。守卫仍然**照常生效**
    于真正的记录读取路径（:func:`load_eval_set` / :func:`load_eval_records` /
    :func:`load_task2_labels` 等），本函数只是让运行器能在读记录**之前**拿到
    ``task`` / ``eval_set`` 名，好把 ``config_sha256`` 算出来交给守卫判定。

    审计：照常往 ``artifacts/eval/gold_access.log`` 追加一行，``kind="eval_set_meta"``、
    ``n_records=0``（确实没有物化任何记录）。
    """
    path = Path(path)
    blob = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(blob, dict):
        blob = {}

    eval_set = blob.get("eval_set")
    if not isinstance(eval_set, str) or not eval_set:
        eval_set = path.stem

    raw_splits = blob.get("splits")
    splits: dict[str, int] = {}
    if isinstance(raw_splits, dict):
        for name, value in raw_splits.items():
            splits[str(name)] = len(value) if isinstance(value, list) else 0

    meta = {
        "eval_set": str(eval_set),
        "task": str(blob.get("task") or ""),
        "version": str(blob.get("version") or ""),
        "seed": blob.get("seed"),
        "splits": splits,
    }
    _log_gold_access(
        actor=actor,
        source=path,
        kind="eval_set_meta",
        eval_set=meta["eval_set"],
        split=None,
        n_records=0,
        guard=None,
    )
    return meta


def load_eval_records(
    path: Path,
    *,
    actor: str = "miniagent.eval",
    guard: AccessGuard | None = None,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """读评测集并按 ``splits`` 过滤出该 split 的记录。

    记录数组的键兼容三种写法：``records``（P2 评测集）、``dev``（P1 的
    ``dev_task2.json``）、``all``。

    **索引空间兼容**：``splits[split]`` 正常情况下是记录 ``idx`` 的子集；但也存在
    「split 写的是位置 0..N-1、记录 idx 沿用原始数据 idx」的情况（例如从 P1 的
    dev-31 平移过来的 ``eval_task1_p1dev.json``，两者只有 29/31 相交）。当 split
    声明的数量等于记录总数、却与 idx 集合不相等时，判定为「位置语义」，此时按
    位置解释并**保留全部记录**——否则会静默丢掉记录，把 coverage 报低。
    真正被丢掉的数量会由 P1 的 ``coverage`` 块（``n_predictions`` /
    ``n_gold_records`` / ``n_matched_records``）暴露出来。
    """
    blob = load_eval_set(path, actor=actor, guard=guard, split=split)
    records = list(blob.get("records") or blob.get("dev") or blob.get("all") or [])
    if not split:
        return records
    splits = blob.get("splits") or {}
    wanted = splits.get(split)
    if not isinstance(wanted, list):
        return records
    wanted_set = set(wanted)
    if len(wanted) == len(records) and wanted_set != {r.get("idx") for r in records}:
        return records
    return [r for r in records if r.get("idx") in wanted_set]


def load_task2_official_records(
    *,
    actor: str = "miniagent.eval",
    guard: AccessGuard | None = None,
) -> list[dict[str, Any]]:
    """官方 125 条的金标记录（flag + uncertain + 答案代理）。

    记录形状与 P1 的 ``score_task2`` 期望一致：``idx / que / flag / uncertain``，
    **没有** ``answer``（答案代理单独传给 P1 的 ``answer_refs``）。
    """
    labels = load_task2_labels(actor=actor, guard=guard)
    refs = load_task2_answer_refs(actor=actor, guard=guard)
    records: list[dict[str, Any]] = []
    for rec in labels:
        idx = rec.get("idx")
        records.append(
            {
                "idx": idx,
                "que": rec.get("que", ""),
                "flag": int(rec.get("flag", 0)),
                "uncertain": bool(rec.get("uncertain", False)),
                "reason": rec.get("reason", ""),
                "answer_ref": refs.get(str(idx), ""),
            }
        )
    return records
