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
SCRIPT_VERSION = "1.0.0"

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


def run_check() -> int:
    """只校验：现有白名单与**当前**重算结果一致（且过 schema）。"""
    if not OUT_PATH.exists():
        print(f"[freeze_configs] 缺少白名单：{OUT_PATH.relative_to(ROOT)}")
        return 1
    existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    problems = validate_document(existing)
    if problems:
        print("[freeze_configs] 现有白名单不合法：")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    frozen_at = str(existing.get("created_at") or utc_now())
    items, dist = collect_allowed(frozen_at)
    expected = build_document(items, frozen_at)

    mismatches: list[str] = []
    for key in ("preregistration_ref", "locked_set_sha256", "hash_algorithm"):
        if existing.get(key) != expected.get(key):
            mismatches.append(f"{key}: 现有 {existing.get(key)} ≠ 重算 {expected.get(key)}")
    existing_by_sha = {a["config_sha256"]: a for a in existing.get("allowed") or []}
    expected_by_sha = {a["config_sha256"]: a for a in items}
    for sha, item in expected_by_sha.items():
        old = existing_by_sha.get(sha)
        if old is None:
            mismatches.append(f"缺少条目 {sha}（{item['config_id']} {item['eval_set']}:{item['split']}）")
            continue
        for key in (
            "config_id",
            "track",
            "framework",
            "task",
            "eval_set",
            "split",
            "harness_contract_sha256",
            "toolset_sha256",
            "tools_sha256_by_role",
            "system_prompt_sha256",
            "seeds",
        ):
            if old.get(key) != item.get(key):
                mismatches.append(f"{sha[:12]}… {key}: 现有 {old.get(key)} ≠ 重算 {item.get(key)}")
    for sha in existing_by_sha:
        if sha not in expected_by_sha:
            mismatches.append(f"多余条目 {sha}（不在当前计划里）")

    if mismatches:
        print("[freeze_configs] 校验失败：")
        for problem in mismatches:
            print(f"  - {problem}")
        return 1
    print(
        f"[freeze_configs] 校验通过：{len(items)} 条白名单，"
        f"config_id 分布 {dist}。"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 / 校验 FROZEN_CONFIGS.json 冻结白名单")
    parser.add_argument("--check", action="store_true", help="只校验，不写盘")
    args = parser.parse_args(list(argv) if argv is not None else None)

    frozen_at = utc_now()
    items, dist = collect_allowed(frozen_at)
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
