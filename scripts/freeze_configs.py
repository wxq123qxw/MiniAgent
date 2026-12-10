#!/usr/bin/env python
"""生成 ``artifacts/eval/FROZEN_CONFIGS.json``（方案 §20.5 的冻结白名单）。

用法（**单行命令**）::

    python scripts/freeze_configs.py            # 生成白名单
    python scripts/freeze_configs.py --check    # 只校验（不写盘），不一致则非零退出

**它做什么**
1. 用 ``miniagent.runners.run_matrix.build_plan`` 展开 S4 计划（口径等价于
   ``--tracks A --scope main --b0n-n 6``）——**计划是唯一真源**，脚本不另写一套
   配置清单。
2. 只保留 **(eval_set, split) 受保护** 且 ``config_id ∈ {A2, A3, B0, B0N, LG2, TRIV}``
   的条目（含 ``role="drift"`` 的 B0 条目：它与主 B0 条目是同一份配置，sha 相同）。
   **其它任何配置都不得进白名单**（方案 §9.1：LG1 / B1 / B2 / B3 / A1 / 全部消融只跑 dev）。
   计划里一旦出现**白名单外**的 locked 条目，脚本**报错退出**（非零退出码）。
3. 每条的 ``config_sha256`` **复用运行器的构造函数**（``run_agent.agent_resolved_config`` /
   ``run_baseline.baseline_resolved_config`` / ``run_b0n.b0n_resolved_config`` /
   ``run_trivial.trivial_resolved_config``）算出来——**禁止**在脚本里另写一套入参拼装逻辑，
   否则白名单与实跑哈希对不上，locked 守卫会误拒合法 run。

**两个 schema 陷阱与本脚本的口径**（``artifacts/eval/FROZEN_CONFIGS.schema.json``）

- ``system_prompt_sha256``：schema 要求**单个 sha256 字符串**，而 resolved 载荷里是
  ``{role: sha}`` 字典。本脚本的降维口径（**唯一、可复现**）：
  ``sha256(canonical_json({role: sha, ...}))``，即把整个字典规范化后再取一次 sha256。
- ``toolset_sha256`` / ``tools_sha256_by_role``：无工具的基线（B0 / B0N / TRIV）在
  resolved 载荷里是 ``None`` / ``{}``，而 schema 要求 sha256 字符串。
  本脚本的口径：``tools_sha256_by_role`` 用 ``{}``（确实没有角色级 tools 数组）；
  ``toolset_sha256`` 用**「空工具集」的固定 sha** ``EMPTY_TOOLSET_SHA256``
  （= ``sha256(canonical_json({}))``，即「没有工具集配置」这一事实的固定指纹，
  **不是**随机值或占位串）。

**不读金标**：本脚本只经 ``miniagent.eval.gold.load_eval_set_meta`` 读评测集的**元信息**
（``eval_set`` / ``task`` / ``version`` / ``seed`` / 各分片条数）——**不物化任何记录**，
更不接触金标字段。``preregistration_ref`` 与 ``locked_set_sha256`` 取的是**文件内容的
sha256**（与 ``gold`` 侧的白名单校验口径一致）。

**不读任何凭证**：只读 ``configs/`` / ``artifacts/eval/`` / ``docs/`` 下的只读资产。

**追加模式 ``--append-b-locked``（副轨 B locked 补跑）**

用户于 2026-12-10 授权「副轨 B 也要补跑 locked」。本模式**只生成与校验白名单**，
**绝不执行任何 locked / ``task2_official_125`` 的 run，也不读任何 locked 记录内容**
（仍然只经 ``load_eval_set_meta`` 读评测集元信息）。

它追加 12 条条目：``config_id ∈ {A2, LG2, B0, B0N}`` × ``seed ∈ {20261101, 20261102, 20261103}``，
``track="B"`` / ``eval_set="eval_task1_testlike"`` / ``split="locked"`` / ``role="main"``
（``B0N`` 的 ``b0n_n=6``）。

**为什么用 seed 作「运行身份」**：副轨 B（DeepSeek）**不向 API 传 seed**
（``sampling.seed=None``），但 seed 仍然进 ``config_sha256`` 的哈希载荷
（``seeds=[seed]``）。因此 3 次重复必须取**不同的 seed 值**，否则 12 个 run 的
``config_sha256`` 会完全相同，按 sha 去重后只剩 4 条，白名单就再也区分不出「哪一次重复」。
统计口径不变：先对每个 item 取 3 次均值，再**只在 item 维度** bootstrap。

**合并口径**：原有 23 条 A 轨条目**一个字节都不改**（逐字段原样保留），12 条 B 轨条目
**追加**在其后；按 ``config_sha256`` 去重。``config_sha256`` 仍然**只经
``resolved_for_entry(entry, meta)`` 算出**（复用各 runner 的构造函数），不另写入参拼装。
顶层 ``preregistration_ref`` / ``locked_set_sha256`` 仍是有效 sha256（文件内容哈希）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from miniagent.eval import gold  # noqa: E402
from miniagent.runners._evalset import load_eval_set_meta  # noqa: E402
from miniagent.runners.resolved_config import canonical_json, sha256_text  # noqa: E402
from miniagent.runners.run_agent import (  # noqa: E402
    agent_long_term,
    agent_resolved_config,
    build_backend,
    build_registry,
    load_contract,
)
from miniagent.runners.run_b0n import b0n_resolved_config  # noqa: E402
from miniagent.runners.run_baseline import (  # noqa: E402
    baseline_resolved_config,
    sampling_for_track,
)
from miniagent.runners.run_matrix import build_plan, load_matrix  # noqa: E402
from miniagent.runners.run_trivial import trivial_resolved_config  # noqa: E402

#: 本脚本版本（写进白名单，便于追溯口径版本）。
SCRIPT_VERSION = "1.1.0"

EVAL_DIR = ROOT / "artifacts" / "eval"
SCHEMA_PATH = EVAL_DIR / "FROZEN_CONFIGS.schema.json"
OUT_PATH = EVAL_DIR / "FROZEN_CONFIGS.json"
LOCK_PATH = ROOT / "configs" / "harness_contract.lock.json"
PREREG_PATH = ROOT / "docs" / "预注册.md"
LOCKED_SHA_PATH = EVAL_DIR / "LOCKED.sha256"

#: **允许进白名单**的配置 id（方案 §9.1 的 ``locked_policy.allowed_config_ids``）。
#: LG1 / B1 / B2 / B3 / A1 / 全部消融臂**不得**出现在这里。
ALLOWED_CONFIG_IDS: tuple[str, ...] = ("A2", "A3", "B0", "B0N", "LG2", "TRIV")

#: 走 ``run_agent`` 的配置（A2 / A3 / LG2）。
AGENT_CONFIG_IDS: tuple[str, ...] = ("A2", "A3", "LG2")

#: 计划参数（口径等价于 ``run_matrix --tracks A --scope main --b0n-n 6``）。
TRACKS: tuple[str, ...] = ("A",)
SCOPE = "main"
B0N_N = 6

#: 「空工具集」的固定 sha（无工具基线的 ``toolset_sha256`` 口径，见模块文档）。
EMPTY_TOOLSET_SHA256 = sha256_text(canonical_json({}))

# ------------------------------------------------------------------ 副轨 B locked 补跑
#: 副轨 B 补跑 locked 的配置（用户 2026-12-10 授权）；**不包含** task2_official_125。
B_TRACK_CONFIGS: tuple[str, ...] = ("A2", "LG2", "B0", "B0N")

#: 各配置的 framework（与 ``configs/experiment_matrix.yaml`` 一致）。
B_TRACK_FRAMEWORKS: dict[str, str] = {
    "A2": "miniagent",
    "LG2": "langgraph",
    "B0": "none",
    "B0N": "none",
}

#: 3 次重复的**运行身份**（B 轨不向 API 传 seed，所以必须用不同 seed 区分 run）。
B_TRACK_SEEDS: tuple[int, ...] = (20261101, 20261102, 20261103)

#: 副轨补跑的评测集与切分（**只有** task1 testlike locked，不碰官方 125）。
B_TRACK_EVAL_SET = "eval_task1_testlike"
B_TRACK_SPLIT = "locked"

#: 条目内说明字段（schema 的 ``allowed[]`` 项是 ``additionalProperties: true``，可放）。
B_TRACK_AMENDMENT_NOTE = (
    "用户 2026-12-10 授权的副轨 B locked 补跑（仅白名单登记；本脚本不执行任何 run）。"
    "3 次重复用 seed 作运行身份：B 轨（DeepSeek）不向 API 传 seed（sampling.seed=None），"
    "若 3 次重复共用同一 seed，12 个 run 的 config_sha256 会完全相同、白名单去重后只剩 4 条；"
    "统计口径不变——先对每个 item 取 3 次均值，再只在 item 维度 bootstrap。"
    "副轨闭源（DeepSeek），不作为竞赛提交；不得触碰 task2_official_125。"
)


# ------------------------------------------------------------------ 基础工具
def sha256_file(path: Path) -> str:
    """文件**内容**的 sha256（与 ``scripts/freeze_contract.py`` 的 ``sha256_file`` 同口径）。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now() -> str:
    from miniagent.eval.gold import utc_now as _utc_now

    return _utc_now()


def canonical_json_str(obj: Any) -> str:
    """规范化 JSON 字符串（``sort_keys`` + 紧凑分隔符 + 不转义中文）。"""
    return canonical_json(obj)


# ------------------------------------------------------------------ 计划
def protected(eval_set: str, split: str | None) -> bool:
    """该 (eval_set, split) 是否**受保护**（locked 口径，与 gold 守卫一致）。"""
    return gold.is_locked_source(eval_set, split)


def build_entries() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """展开计划 → ``(条目, 跳过项)``（与 ``run_matrix`` 同一份逻辑）。"""
    matrix = load_matrix()
    return build_plan(matrix, tracks=list(TRACKS), b0n_n=B0N_N, scope=SCOPE)


def check_no_foreign_locked(entries: Sequence[dict[str, Any]]) -> None:
    """计划里出现**白名单外**的 locked 条目 → 报错退出（方案 §9.1）。"""
    offenders = [
        e
        for e in entries
        if protected(str(e["eval_set"]), e.get("split"))
        and str(e["config_id"]) not in ALLOWED_CONFIG_IDS
    ]
    if offenders:
        lines = [
            f"  - {e['config_id']} {e['eval_set']}:{e.get('split')} role={e.get('role')}"
            for e in offenders
        ]
        raise SystemExit(
            "[freeze_configs] 计划里出现白名单外的 locked 条目（必须报错退出）：\n"
            + "\n".join(lines)
        )


# ------------------------------------------------------------------ 哈希
def resolved_for_entry(entry: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """按条目算出 resolved config（**复用运行器的构造函数**）。"""
    cid = str(entry["config_id"])
    track = str(entry["track"])
    task = str(meta["task"])
    eval_set = str(meta["eval_set"])
    split = entry.get("split")
    seed = int(entry["seed"])

    if cid in AGENT_CONFIG_IDS:
        contract = load_contract()
        registry = build_registry(task, track)
        long_term = agent_long_term(cid)
        backend = build_backend(
            config_id=cid,
            framework=str(entry["framework"]),
            task=task,
            track=track,
            registry=registry,
            contract=contract,
            long_term=long_term,
        )
        return agent_resolved_config(
            config_id=cid,
            framework=str(entry["framework"]),
            track=track,
            task=task,
            eval_set=eval_set,
            split=split,
            seed=seed,
            contract=contract,
            registry=registry,
            backend=backend,
            long_term=long_term,
        )
    if cid == "B0":
        return baseline_resolved_config(
            config_id="B0",
            track=track,
            task=task,
            eval_set=eval_set,
            split=split,
            seed=seed,
            sampling=sampling_for_track(track, seed),
            repair="p1",
        )
    if cid == "B0N":
        return b0n_resolved_config(
            track=track,
            task=task,
            eval_set=eval_set,
            split=split,
            seed=seed,
            n=int(entry.get("b0n_n") or B0N_N),
            sampling=sampling_for_track(track, seed),
        )
    if cid == "TRIV":
        return trivial_resolved_config(
            track=track,
            task=task,
            eval_set=eval_set,
            split=split,
            variant=str(entry.get("variant") or "all1"),
        )
    raise SystemExit(f"[freeze_configs] 未知配置 {cid!r}")


def system_prompt_sha256_field(resolved: dict[str, Any]) -> str:
    """降维口径：``sha256(canonical_json({role: sha, ...}))``（见模块文档）。"""
    return sha256_text(canonical_json(resolved.get("system_prompt_sha256") or {}))


def toolset_sha256_field(resolved: dict[str, Any]) -> str:
    """无工具基线用「空工具集」的固定 sha（见模块文档）。"""
    value = resolved.get("toolset_sha256")
    if isinstance(value, str) and value:
        return value
    return EMPTY_TOOLSET_SHA256


def tools_sha256_by_role_field(resolved: dict[str, Any]) -> dict[str, str]:
    """角色级 tools 指纹（无工具基线 = ``{}``）。"""
    return dict(resolved.get("tools_sha256_by_role") or {})


def collect_allowed(frozen_at: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """算白名单条目（按 ``config_sha256`` 去重；同一份配置的角色来源记在 ``plan_roles``）。"""
    entries, _skipped = build_entries()
    check_no_foreign_locked(entries)

    harness_contract_sha256 = sha256_file(LOCK_PATH)
    locked_set_content = LOCKED_SHA_PATH.read_text(encoding="utf-8").strip()
    allowed: dict[str, dict[str, Any]] = {}
    for entry in entries:
        eval_set = str(entry["eval_set"])
        split = entry.get("split")
        if not protected(eval_set, split):
            continue
        cid = str(entry["config_id"])
        if cid not in ALLOWED_CONFIG_IDS:
            continue
        meta = load_eval_set_meta(eval_set)
        resolved = resolved_for_entry(entry, meta)
        sha = str(resolved["config_sha256"])
        role = str(entry.get("role") or "main")
        if sha in allowed:
            roles = allowed[sha].setdefault("plan_roles", [])
            if role not in roles:
                roles.append(role)
            continue
        allowed[sha] = {
            "config_id": cid,
            "track": str(entry["track"]),
            "framework": str(resolved["framework"]),
            "task": str(resolved["task"]),
            "eval_set": str(resolved["eval_set"]),
            "split": str(resolved["split"]),
            "config_sha256": sha,
            "harness_contract_sha256": harness_contract_sha256,
            "toolset_sha256": toolset_sha256_field(resolved),
            "tools_sha256_by_role": tools_sha256_by_role_field(resolved),
            "system_prompt_sha256": system_prompt_sha256_field(resolved),
            "seeds": [int(s) for s in (resolved.get("seeds") or [])],
            "frozen_at": frozen_at,
            "plan_roles": [role],
            # 顶层 ``locked_set_sha256`` = LOCKED.sha256 **文件内容**的 sha256（按任务口径）；
            # 这里额外登记该文件**里面**记的 locked 集合指纹本身（两者不是同一个值）。
            "locked_set_fingerprint": locked_set_content,
            "preregistered_comparison": _comparison_for(cid),
            "compliance": _compliance_for(resolved),
        }
    items = sorted(allowed.values(), key=lambda a: (a["config_id"], a["eval_set"], a["split"], a["config_sha256"]))
    dist: dict[str, int] = {}
    for item in items:
        dist[item["config_id"]] = dist.get(item["config_id"], 0) + 1
    return items, dist


def _comparison_for(config_id: str) -> str:
    return {
        "A2": "主配置：MiniAgent Supervisor 多智能体（方案 §6.4 的 A2 vs B0 / B0N / LG2）",
        "A3": "记忆臂：A2 + 经验规则表（方案 §6.4 的 A2 vs A3）",
        "B0": "单次直答基线（与 A2 / A2 主比较）",
        "B0N": "计算量对齐对照（与 A2 主比较）",
        "LG2": "LangGraph 拓扑受控对照（与 A2 主比较）",
        "TRIV": "task2 平凡基线（与 A2 的 task2 成绩对照）",
    }.get(config_id, "")


def _compliance_for(resolved: dict[str, Any]) -> dict[str, Any]:
    return {
        "track": str(resolved["track"]),
        "framework": str(resolved["framework"]),
        "no_retrieval": True,
        "no_vector_db": True,
    }


# ------------------------------------------------------------------ 副轨 B locked 补跑
def build_b_track_entries() -> list[dict[str, Any]]:
    """副轨 B locked 补跑的 **12 条**执行条目（形状与 ``build_plan`` 的条目一致）。

    **只登记配置身份**——本函数不接触任何 locked 记录，也不执行 run。
    """
    entries: list[dict[str, Any]] = []
    for cid in B_TRACK_CONFIGS:
        for seed in B_TRACK_SEEDS:
            entries.append(
                {
                    "config_id": cid,
                    "track": "B",
                    "eval_set": B_TRACK_EVAL_SET,
                    "split": B_TRACK_SPLIT,
                    "seed": int(seed),
                    "variant": "",
                    "role": "main",
                    "framework": B_TRACK_FRAMEWORKS[cid],
                    "b0n_n": B0N_N,
                }
            )
    return entries


def collect_b_track_items(frozen_at: str) -> list[dict[str, Any]]:
    """算副轨 B 的 12 条白名单条目（``config_sha256`` **只经** ``resolved_for_entry``）。"""
    harness_contract_sha256 = sha256_file(LOCK_PATH)
    locked_set_content = LOCKED_SHA_PATH.read_text(encoding="utf-8").strip()
    meta: dict[str, Any] | None = None
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in build_b_track_entries():
        if meta is None:
            # 只读评测集**元信息**（不物化记录、不碰金标）。
            meta = load_eval_set_meta(B_TRACK_EVAL_SET)
        resolved = resolved_for_entry(entry, meta)
        sha = str(resolved["config_sha256"])
        if sha in seen:
            continue
        seen.add(sha)
        cid = str(entry["config_id"])
        items.append(
            {
                "config_id": cid,
                "track": str(resolved["track"]),
                "framework": str(resolved["framework"]),
                "task": str(resolved["task"]),
                "eval_set": str(resolved["eval_set"]),
                "split": str(resolved["split"]),
                "config_sha256": sha,
                "harness_contract_sha256": harness_contract_sha256,
                "toolset_sha256": toolset_sha256_field(resolved),
                "tools_sha256_by_role": tools_sha256_by_role_field(resolved),
                "system_prompt_sha256": system_prompt_sha256_field(resolved),
                "seeds": [int(s) for s in (resolved.get("seeds") or [])],
                "frozen_at": frozen_at,
                "plan_roles": [str(entry.get("role") or "main")],
                "locked_set_fingerprint": locked_set_content,
                "preregistered_comparison": _b_comparison_for(cid),
                "compliance": _b_compliance_for(resolved),
                "amendment_note": B_TRACK_AMENDMENT_NOTE,
            }
        )
    return items


def _b_comparison_for(config_id: str) -> str:
    return {
        "A2": "副轨 B 复现主比较（track B）：A2 vs B0 / B0N / LG2",
        "LG2": "副轨 B 复现拓扑受控对照（track B）：A2 vs LG2",
        "B0": "副轨 B 复现单次直答基线（track B）：A2 vs B0",
        "B0N": "副轨 B 复现计算量对齐对照（track B）：A2 vs B0N",
    }.get(config_id, "")


def _b_compliance_for(resolved: dict[str, Any]) -> dict[str, Any]:
    compliance = _compliance_for(resolved)
    compliance.update(
        {
            "closed_source": True,
            "not_for_competition": True,
            "note": "副轨闭源（DeepSeek），不作为竞赛提交",
        }
    )
    return compliance


# ------------------------------------------------------------------ 白名单文件
def build_document(items: list[dict[str, Any]], frozen_at: str) -> dict[str, Any]:
    return {
        "frozen_configs_version": "1.0",
        "created_at": frozen_at,
        "hash_algorithm": "sha256",
        "canonical_json": "json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':'))",
        "config_hash_definition": (
            "config_sha256 = sha256(canonical_json(resolved_run_config))，"
            "resolved_run_config 的键集恰好是 "
            "config_id/track/framework/task/eval_set/split/seeds/toolset_sha256/"
            "tools_sha256_by_role/system_prompt_sha256/sampling/max_llm_calls/tool_choice/extra "
            "（14 个键，顺序无关；运行规模 n_items/limit 不进哈希）。"
            "schema 降维口径：system_prompt_sha256 = sha256(canonical_json({role: sha, ...}))；"
            "无工具基线的 toolset_sha256 = sha256(canonical_json({}))（空工具集固定指纹）。"
        ),
        "preregistration_ref": sha256_file(PREREG_PATH),
        "locked_set_sha256": sha256_file(LOCKED_SHA_PATH),
        "allowed": items,
    }


def validate_document(doc: dict[str, Any]) -> list[str]:
    """用 ``jsonschema`` 校验（venv 里没有则退化为最小手写校验）。"""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    try:
        import jsonschema
    except ImportError:
        return _minimal_validate(doc, schema)
    validator = jsonschema.Draft202012Validator(schema)
    problems = [
        f"{'/'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
        for err in validator.iter_errors(doc)
    ]
    return problems


def _minimal_validate(doc: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """没有 ``jsonschema`` 时的最小校验（只覆盖本 schema 的 required + pattern）。"""
    import re

    problems: list[str] = []
    for key in schema.get("required", []):
        if key not in doc:
            problems.append(f"缺少顶层字段 {key}")
    if doc.get("hash_algorithm") != "sha256":
        problems.append("hash_algorithm 必须是 sha256")
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    for key in ("preregistration_ref", "locked_set_sha256"):
        if key in doc and not sha_re.match(str(doc[key])):
            problems.append(f"{key} 不是 64 位小写十六进制")
    item_required = schema["properties"]["allowed"]["items"]["required"]
    for index, item in enumerate(doc.get("allowed") or []):
        for key in item_required:
            if key not in item:
                problems.append(f"allowed[{index}] 缺少字段 {key}")
        if not sha_re.match(str(item.get("config_sha256") or "")):
            problems.append(f"allowed[{index}].config_sha256 格式非法")
    return problems


def write_document(doc: dict[str, Any]) -> None:
    OUT_PATH.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _read_existing() -> dict[str, Any] | None:
    """读现有白名单（不存在则返回 ``None``）。"""
    if not OUT_PATH.exists():
        return None
    return json.loads(OUT_PATH.read_text(encoding="utf-8"))


def merge_items(*groups: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 ``config_sha256`` 去重合并多组条目（**先出现的优先**，顺序保持）。"""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for group in groups:
        for item in group:
            sha = str(item["config_sha256"])
            if sha in seen:
                continue
            seen.add(sha)
            merged.append(item)
    return merged


def _diff_fields(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """两个条目里**取值不同**的键（并集口径，缺键也算不同）。"""
    return [key for key in sorted(set(old) | set(new)) if old.get(key) != new.get(key)]


def run_check(require_b: bool = False) -> int:
    """只校验：现有白名单与**当前**重算结果一致（且过 schema）。

    ``require_b=True`` 时额外要求副轨 B 的 12 条补充条目**全部在册**。
    """
    existing = _read_existing()
    if existing is None:
        print(f"[freeze_configs] 缺少白名单：{OUT_PATH.relative_to(ROOT)}")
        return 1
    problems = validate_document(existing)
    if problems:
        print("[freeze_configs] 现有白名单不合法：")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    frozen_at = str(existing.get("created_at") or utc_now())
    a_items, dist = collect_allowed(frozen_at)
    b_items = collect_b_track_items(frozen_at)
    expected = build_document(merge_items(a_items, b_items), frozen_at)

    mismatches: list[str] = []
    for key in ("preregistration_ref", "locked_set_sha256", "hash_algorithm"):
        if existing.get(key) != expected.get(key):
            mismatches.append(f"{key}: 现有 {existing.get(key)} ≠ 重算 {expected.get(key)}")
    existing_by_sha = {a["config_sha256"]: a for a in existing.get("allowed") or []}
    a_by_sha = {a["config_sha256"]: a for a in a_items}
    b_by_sha = {b["config_sha256"]: b for b in b_items}
    for sha, item in a_by_sha.items():
        old = existing_by_sha.get(sha)
        if old is None:
            mismatches.append(f"缺少条目 {sha}（{item['config_id']} {item['eval_set']}:{item['split']}）")
            continue
        for key in _diff_fields(old, item):
            mismatches.append(f"{sha[:12]}… {key}: 现有 {old.get(key)} ≠ 重算 {item.get(key)}")
    for sha, old in existing_by_sha.items():
        if sha in a_by_sha:
            continue
        if sha in b_by_sha:
            for key in _diff_fields(old, b_by_sha[sha]):
                mismatches.append(
                    f"{sha[:12]}… {key}: 现有 {old.get(key)} ≠ 重算 {b_by_sha[sha].get(key)}"
                )
            continue
        mismatches.append(f"多余条目 {sha}（不在当前计划里）")
    if require_b:
        for sha, item in b_by_sha.items():
            if sha not in existing_by_sha:
                mismatches.append(
                    f"缺少副轨 B 条目 {sha[:12]}…（{item['config_id']} seeds={item['seeds']}）"
                )

    if mismatches:
        print("[freeze_configs] 校验失败：")
        for problem in mismatches:
            print(f"  - {problem}")
        return 1
    all_dist: dict[str, int] = dict(dist)
    for item in b_items:
        all_dist[item["config_id"]] = all_dist.get(item["config_id"], 0) + 1
    print(
        f"[freeze_configs] 校验通过：现有 {len(existing_by_sha)} 条白名单"
        f"（在册 A 轨 {len(a_items)} 条 / 副轨 B {len(b_items)} 条），"
        f"config_id 分布 {all_dist}。"
    )
    return 0


def run_append_b_locked(check: bool = False) -> int:
    """``--append-b-locked``：把副轨 B locked 补跑的 12 条条目**追加**进白名单。

    **只生成 / 校验白名单**，绝不执行任何 locked / ``task2_official_125`` 的 run，
    也不读任何 locked 记录内容。原有 A 轨条目**逐字段原样保留**。
    """
    existing = _read_existing()
    if existing is None:
        print(
            "[freeze_configs] 缺少既有白名单：请先运行 "
            "python scripts/freeze_configs.py 生成 A 轨白名单，再追加副轨 B 条目。"
        )
        return 1
    problems = validate_document(existing)
    if problems:
        print("[freeze_configs] 现有白名单不合法：")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    frozen_at = str(existing.get("created_at") or utc_now())
    a_items, _dist = collect_allowed(frozen_at)
    b_items = collect_b_track_items(frozen_at)

    # fail-closed：现有 A 轨条目必须与重算一致（否则说明配置已漂移，不得静默追加）。
    existing_by_sha = {a["config_sha256"]: a for a in existing.get("allowed") or []}
    blockers: list[str] = []
    for key in ("preregistration_ref", "locked_set_sha256"):
        want = sha256_file(PREREG_PATH) if key == "preregistration_ref" else sha256_file(LOCKED_SHA_PATH)
        if existing.get(key) != want:
            blockers.append(f"{key}: 现有 {existing.get(key)} ≠ 当前文件 {want}")
    for item in a_items:
        sha = item["config_sha256"]
        old = existing_by_sha.get(sha)
        if old is None:
            blockers.append(f"现有白名单缺少 A 轨条目 {sha[:12]}…（{item['config_id']}）")
            continue
        for key in _diff_fields(old, item):
            blockers.append(
                f"{sha[:12]}… {key}: 现有 {old.get(key)} ≠ 重算 {item.get(key)}"
            )
    if blockers:
        print("[freeze_configs] 现有白名单与重算不一致（已中止，未写盘）：")
        for problem in blockers:
            print(f"  - {problem}")
        return 1

    if check:
        return run_check(require_b=True)

    merged = merge_items(existing.get("allowed") or [], b_items)
    doc = build_document(merged, frozen_at)
    problems = validate_document(doc)
    if problems:
        print("[freeze_configs] 追加后的白名单不合法（已中止，未写盘）：")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    write_document(doc)
    print(f"[freeze_configs] 已写 {OUT_PATH.relative_to(ROOT)}（script v{SCRIPT_VERSION}）")
    print(
        f"[freeze_configs] 白名单条目数：{len(merged)}"
        f"（A 轨 {len(a_items)} 条 + 追加副轨 B {len(b_items)} 条）"
    )
    print("[freeze_configs] 追加的副轨 B 条目：")
    for item in b_items:
        print(
            f"  - {item['config_id']:<4} track={item['track']} "
            f"{item['eval_set']}:{item['split']:<7} seed={item['seeds']} "
            f"sha={item['config_sha256'][:16]}…"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 / 校验 FROZEN_CONFIGS.json 冻结白名单")
    parser.add_argument("--check", action="store_true", help="只校验，不写盘")
    parser.add_argument(
        "--append-b-locked",
        action="store_true",
        help="追加副轨 B locked 补跑的 12 条白名单条目（只生成/校验，绝不跑 run）",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.append_b_locked:
        return run_append_b_locked(check=args.check)

    existing = _read_existing()
    frozen_at = str(existing.get("created_at")) if existing else utc_now()
    a_items, dist = collect_allowed(frozen_at)
    b_items = collect_b_track_items(frozen_at)
    # 默认模式（重建 A 轨白名单）若现有文件已含副轨 B 补充条目，则**原样保留**它们
    # （否则一次普通重建就会把授权过的补充条目抹掉）。
    b_shas = {b["config_sha256"] for b in b_items}
    keep_b = bool(existing) and any(
        a["config_sha256"] in b_shas for a in existing.get("allowed") or []
    )
    items = merge_items(a_items, b_items if keep_b else [])
    doc = build_document(items, frozen_at)
    problems = validate_document(doc)
    if problems:
        print("[freeze_configs] 生成的白名单不合法：")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    if args.check:
        return run_check()

    write_document(doc)
    print(f"[freeze_configs] 已写 {OUT_PATH.relative_to(ROOT)}（script v{SCRIPT_VERSION}）")
    print(f"[freeze_configs] 白名单条目数：{len(items)}")
    print(f"[freeze_configs] config_id 分布：{dist}")
    for item in items:
        print(
            f"  - {item['config_id']:<4} {item['eval_set']}:{item['split']:<7}"
            f" seeds={item['seeds']} roles={item['plan_roles']} sha={item['config_sha256'][:16]}…"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
