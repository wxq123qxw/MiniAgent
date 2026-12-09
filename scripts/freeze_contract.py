#!/usr/bin/env python
"""harness 契约冻结脚本（S4 前置）：把 ``configs/harness_contract.json`` 里的
``<sha256:...>`` 占位符换成**实际算出来的哈希**，并生成一份锁文件。

用法（**单行命令**）::

    python scripts/freeze_contract.py            # 写回 contract + 生成 lock
    python scripts/freeze_contract.py --check    # 只校验，不一致则非零退出

**口径（重要，写在这里以免冻结后口径漂移）**

1. ``system_prompt_sha256`` = **实际发给模型的那条 system 消息的字节**。
   system 消息由 ``miniagent.memory.context.ContextManager._system_text`` 产出：
   ``system = 角色 prompt 正文``（``configs/prompts/{role}.md`` 的全文，
   与 ``miniagent.agents.roles.load_role_prompt`` 同源），**当且仅当**
   ``long_term`` 非空时再确定性拼接 ``"\\n\\n" + long_term``。
   **默认配置下 ``long_term=None``**（见 ``Supervisor(long_term=None)`` 与
   ``LG2Config.long_term=None``），因此实际字节 == prompt 文件全文的 UTF-8 字节。
   只登记**真正调 LLM** 的四个角色（planner / verifier 是确定性代码，不发请求）。
2. ``tools_sha256_by_role`` = **实际发给该角色的那份 tools 数组**的规范化 JSON
   的 sha256：``ToolRegistry.openai_specs(role=...)``（权限过滤后），
   规范化 = ``json.dumps(..., ensure_ascii=False, sort_keys=True,
   separators=(",", ":"))`` 再 UTF-8 编码（与契约里的 ``canonical_json`` 字段一致）。
   脚本会额外断言：``AgentLoop._tool_specs`` 的 ``allowed_tools`` 二次过滤是
   **恒等**的（否则「实际发出的数组」与 ``openai_specs`` 不同，会直接报错）。
   四个 toolset 全覆盖：``task1_trackA`` / ``task2_trackA`` / ``task1_trackB`` /
   ``task2_trackB``。
   **LG1 的不对称**：``langchain`` 侧的 LG1 由 LangChain 从 tool 对象**派生**
   模型侧 tools 数组（``convert_to_openai_tool``），与 MiniAgent 的
   ``llm_schema`` 原样数组**不逐字节相同**，因此 LG1 的 tools 指纹与本表不同
   （见 ``src/lgbaseline/lg1.py`` 的 ``derived_tools_fingerprint``）。
   **本表只登记 MiniAgent 口径**（LG2 用的就是同一份数组，所以两套框架可比）。
3. ``toolset_sha256`` = toolset 配置文件**规范化 JSON** 的 sha256（只标识配置版本）。

**确定性**：同一输入两次运行，产物**逐字节相同**。为此 lock 里的
``generated_at`` 取「输入资产的最大 mtime（UTC）」而不是墙钟时间；
需要真实墙钟时间用 ``--generated-at`` 显式指定。

**不读任何凭证**：本脚本只读 ``configs/`` 下的只读资产与 ``src/`` 里的代码，
不访问环境变量里的任何密钥，也不访问网络。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from miniagent.agents.roles import load_role_prompt, role_tools  # noqa: E402
from miniagent.tools.builtin import register_builtin_tools  # noqa: E402
from miniagent.tools.registry import ToolRegistry  # noqa: E402

#: 本脚本版本（写进 lock 文件）。
SCRIPT_VERSION = "1.0.0"

CONFIGS = ROOT / "configs"
CONTRACT_PATH = CONFIGS / "harness_contract.json"
LOCK_PATH = CONFIGS / "harness_contract.lock.json"
PROMPTS_DIR = CONFIGS / "prompts"
TOOLSETS_DIR = CONFIGS / "toolsets"
SCHEMAS_DIR = CONFIGS / "schemas"

#: **真正调 LLM** 的角色（planner / verifier / assembler 是确定性代码，不发请求）。
#: ``solver_all`` 是 A1（单 Agent ReAct，一次解决三问）用的整条记录角色，2026-12-09 加入。
LLM_ROLES: tuple[str, ...] = (
    "solver_words",
    "solver_sents",
    "solver_emotion",
    "solver_task2",
    "solver_all",
)

#: 四个 toolset（任务 × 轨）。
TOOLSET_IDS: tuple[str, ...] = (
    "task1_trackA",
    "task2_trackA",
    "task1_trackB",
    "task2_trackB",
)


# ------------------------------------------------------------------ 基础工具


def canonical_bytes(obj: Any) -> bytes:
    """契约里 ``canonical_json`` 字段描述的规范化字节。"""
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_hex(path.read_bytes())


# ------------------------------------------------------------------ system prompt


def system_message_bytes(role: str, *, long_term: str | None = None) -> bytes:
    """**实际发给模型**的那条 system 消息的字节。

    口径见模块文档：``configs/prompts/{role}.md`` 全文（``load_role_prompt``
    同源），``long_term`` 非空时再确定性拼接 ``"\\n\\n" + long_term``。
    默认配置 ``long_term=None`` → 就是 prompt 文件全文的 UTF-8 字节。
    """
    text = load_role_prompt(role, prompts_dir=PROMPTS_DIR)
    if long_term:
        text = text + "\n\n" + long_term
    return text.encode("utf-8")


# ------------------------------------------------------------------ tools


def toolset_task(toolset_id: str) -> str:
    """toolset 配置文件里声明的 task（``task1`` / ``task2``）。"""
    data = json.loads(
        (TOOLSETS_DIR / f"{toolset_id}.json").read_text(encoding="utf-8")
    )
    return str(data.get("task") or "task1")


def llm_roles_of(toolset_id: str) -> list[str]:
    """该 toolset 里**真正调 LLM** 的角色（``roles.*.llm_role == true``）。"""
    data = json.loads(
        (TOOLSETS_DIR / f"{toolset_id}.json").read_text(encoding="utf-8")
    )
    roles = data.get("roles") or {}
    out = [
        name
        for name, entry in roles.items()
        if isinstance(entry, Mapping) and entry.get("llm_role")
    ]
    return [r for r in LLM_ROLES if r in out] or [
        r for r in LLM_ROLES if r in roles
    ]


def actual_tools(toolset_id: str, role: str) -> list[dict[str, Any]]:
    """**实际发给该角色**的 tools 数组（``AgentLoop._tool_specs`` 同口径）。"""
    registry = ToolRegistry(toolset_path=TOOLSETS_DIR / f"{toolset_id}.json")
    register_builtin_tools(registry, task=toolset_task(toolset_id))
    specs = list(registry.openai_specs(role=role))
    # AgentLoop._tool_specs 的二次过滤（按 role.allowed_tools）——必须是恒等的，
    # 否则「实际发出的数组」与 openai_specs 不同（契约登记的就不是实际那份）。
    allowed = set(role_tools(toolset_id, role))
    filtered = [
        spec
        for spec in specs
        if str((spec.get("function") or {}).get("name")) in allowed
    ]
    if filtered != specs:
        raise SystemExit(
            f"[freeze_contract] {toolset_id}/{role}: allowed_tools 过滤改变了 tools 数组，"
            "契约口径与实际发出的不一致——请先对齐 role_tools 与 openai_specs。"
        )
    return specs


# ------------------------------------------------------------------ 计算


def compute_system_prompts() -> dict[str, str]:
    return {
        role: sha256_hex(system_message_bytes(role)) for role in LLM_ROLES
    }


def compute_tools() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for toolset_id in TOOLSET_IDS:
        per_role: dict[str, str] = {}
        for role in llm_roles_of(toolset_id):
            per_role[role] = sha256_hex(canonical_bytes(actual_tools(toolset_id, role)))
        out[toolset_id] = per_role
    return out


def compute_toolsets() -> dict[str, str]:
    return {
        toolset_id: sha256_hex(
            canonical_bytes(
                json.loads(
                    (TOOLSETS_DIR / f"{toolset_id}.json").read_text(encoding="utf-8")
                )
            )
        )
        for toolset_id in TOOLSET_IDS
    }


def input_files() -> list[Path]:
    """参与哈希的输入资产（用于 lock 里的 inputs 清单与确定性时间戳）。"""
    files = [PROMPTS_DIR / f"{role}.md" for role in LLM_ROLES]
    files += [TOOLSETS_DIR / f"{toolset_id}.json" for toolset_id in TOOLSET_IDS]
    files += sorted(SCHEMAS_DIR.glob("*.json"))
    return files


def deterministic_timestamp(files: Sequence[Path]) -> str:
    """输入资产的最大 mtime（UTC，ISO-8601）——保证两次运行产物逐字节相同。"""
    newest = max(path.stat().st_mtime for path in files)
    return (
        datetime.fromtimestamp(newest, tz=timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


# ------------------------------------------------------------------ 回写


def _block_span(text: str, key: str) -> tuple[int, int]:
    """定位顶层键 ``key`` 的对象字面量区间（含 ``"key": {`` 与收尾的 ``}``）。"""
    start = text.index(f'"{key}":')
    open_brace = text.index("{", start)
    depth = 0
    index = open_brace
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return start, index + 1
        index += 1
    raise SystemExit(f"[freeze_contract] 找不到 {key} 块的结尾")


def _render_flat_block(key: str, mapping: Mapping[str, str]) -> str:
    """渲染一个「顶层键 → {字符串: 字符串}」的块（**不写前导缩进**——调用方文本里已有）。

    形如::

        "system_prompt_sha256": {
          "solver_words": "…",
          "solver_sents": "…"
        }
    """
    entries = ",\n".join(f'    "{name}": "{value}"' for name, value in mapping.items())
    return f'"{key}": {{\n{entries}\n  }}'


def _render_nested_block(
    key: str, mapping: Mapping[str, Mapping[str, str]]
) -> str:
    """渲染一个「顶层键 → {外层: {内层: 字符串}}」的块（同 :func:`_render_flat_block` 的缩进约定）。"""
    outer_blocks: list[str] = []
    for outer, inner in mapping.items():
        inner_text = ",\n".join(f'      "{name}": "{value}"' for name, value in inner.items())
        outer_blocks.append(f'    "{outer}": {{\n{inner_text}\n    }}')
    return f'"{key}": {{\n' + ",\n".join(outer_blocks) + "\n  }"


def rewrite_contract(
    text: str,
    *,
    system_prompts: Mapping[str, str],
    tools: Mapping[str, Mapping[str, str]],
    toolsets: Mapping[str, str],
) -> str:
    """把三块占位符换掉；**其余字段与键序原样保留**。"""
    # ---- system_prompt_sha256（扁平：角色 → 哈希）
    start, end = _block_span(text, "system_prompt_sha256")
    old = json.loads(text[start + len('"system_prompt_sha256":') : end])
    # 保留原键序；**追加**新出现的 LLM 角色（否则新增角色永远进不了契约，
    # `--check` 会一直报「期望有、实际没有」）。
    merged = {name: system_prompts[name] for name in old}
    for name, value in system_prompts.items():
        if name not in merged:
            merged[name] = value
    new_block = _render_flat_block("system_prompt_sha256", merged)
    text = text[:start] + new_block + text[end:]

    # ---- tools_sha256_by_role（两层：toolset → 角色 → 哈希）
    start, end = _block_span(text, "tools_sha256_by_role")
    old = json.loads(text[start + len('"tools_sha256_by_role":') : end])
    merged = {}
    for toolset_id in old:
        inner = {role: tools[toolset_id][role] for role in old.get(toolset_id, {})}
        for role, value in tools.get(toolset_id, {}).items():
            if role not in inner:
                inner[role] = value
        merged[toolset_id] = inner
    new_block = _render_nested_block("tools_sha256_by_role", merged)
    text = text[:start] + new_block + text[end:]

    # ---- toolset_sha256（扁平：toolset → 哈希）
    start, end = _block_span(text, "toolset_sha256")
    old = json.loads(text[start + len('"toolset_sha256":') : end])
    merged = {name: toolsets[name] for name in old}
    new_block = _render_flat_block("toolset_sha256", merged)
    return text[:start] + new_block + text[end:]


# ------------------------------------------------------------------ lock


def build_lock(
    *,
    contract_bytes: bytes,
    system_prompts: Mapping[str, str],
    tools: Mapping[str, Mapping[str, str]],
    toolsets: Mapping[str, str],
    generated_at: str,
    generated_at_source: str,
) -> dict[str, Any]:
    files = input_files()
    return {
        "lock_version": "1.0",
        "script": "scripts/freeze_contract.py",
        "script_version": SCRIPT_VERSION,
        "generated_at": generated_at,
        "generated_at_source": generated_at_source,
        "hash_algorithm": "sha256",
        "canonical_json": {
            "sort_keys": True,
            "ensure_ascii": False,
            "separators": [",", ":"],
        },
        "contract_path": "configs/harness_contract.json",
        "contract_sha256": sha256_hex(contract_bytes),
        "system_prompt_sha256": dict(system_prompts),
        "tools_sha256_by_role": {
            toolset_id: dict(per_role) for toolset_id, per_role in tools.items()
        },
        "toolset_sha256": dict(toolsets),
        "inputs": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
            for path in files
        },
        "notes": [
            "system_prompt_sha256 = 实际发给模型的 system 消息字节（默认 long_term=None，即 configs/prompts/{role}.md 全文的 UTF-8 字节）。",
            "tools_sha256_by_role = 实际发给该角色的 tools 数组（ToolRegistry.openai_specs(role=...)）的规范化 JSON 的 sha256；只登记 MiniAgent 口径，LG1 因 LangChain 派生工具数组而不对称（见 lgbaseline/lg1.py::derived_tools_fingerprint）。",
            "generated_at 取输入资产最大 mtime（UTC）以保证同一输入两次运行产物逐字节相同；用 --generated-at 可显式指定。",
        ],
    }


# ------------------------------------------------------------------ 主流程


def _load_contract() -> tuple[str, dict[str, Any]]:
    text = CONTRACT_PATH.read_text(encoding="utf-8")
    return text, json.loads(text)


def run_check() -> int:
    """只校验：当前 contract 与重新计算的结果是否一致。"""
    text, contract = _load_contract()
    system_prompts = compute_system_prompts()
    tools = compute_tools()
    toolsets = compute_toolsets()

    problems: list[str] = []
    for role, expected in system_prompts.items():
        got = str((contract.get("system_prompt_sha256") or {}).get(role) or "")
        if got != expected:
            problems.append(f"system_prompt_sha256[{role}]: 期望 {expected}，实际 {got}")
    contract_tools = contract.get("tools_sha256_by_role") or {}
    for toolset_id, per_role in tools.items():
        for role, expected in per_role.items():
            got = str((contract_tools.get(toolset_id) or {}).get(role) or "")
            if got != expected:
                problems.append(
                    f"tools_sha256_by_role[{toolset_id}][{role}]: 期望 {expected}，实际 {got}"
                )
    contract_toolsets = contract.get("toolset_sha256") or {}
    for toolset_id, expected in toolsets.items():
        got = str(contract_toolsets.get(toolset_id) or "")
        if got != expected:
            problems.append(f"toolset_sha256[{toolset_id}]: 期望 {expected}，实际 {got}")

    # lock 文件（若存在）必须与当前 contract 一致。
    if LOCK_PATH.exists():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        got = str(lock.get("contract_sha256") or "")
        expected = sha256_hex(text.encode("utf-8"))
        if got != expected:
            problems.append(f"lock.contract_sha256: 期望 {expected}，实际 {got}")
    else:
        problems.append(f"缺少锁文件：{LOCK_PATH.relative_to(ROOT)}")

    if problems:
        print("[freeze_contract] 校验失败：")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("[freeze_contract] 校验通过：contract 与重算结果一致。")
    return 0


def run_write(generated_at: str | None) -> int:
    text, _contract = _load_contract()
    system_prompts = compute_system_prompts()
    tools = compute_tools()
    toolsets = compute_toolsets()

    new_text = rewrite_contract(
        text,
        system_prompts=system_prompts,
        tools=tools,
        toolsets=toolsets,
    )
    if not new_text.endswith("\n"):
        new_text += "\n"
    # 写盘前先确认还是合法 JSON（回写只允许改这三块的值）。
    json.loads(new_text)
    CONTRACT_PATH.write_text(new_text, encoding="utf-8")

    files = input_files()
    if generated_at is None:
        stamp = deterministic_timestamp(files)
        source = "inputs_max_mtime"
    else:
        stamp = generated_at
        source = "explicit"
    lock = build_lock(
        contract_bytes=new_text.encode("utf-8"),
        system_prompts=system_prompts,
        tools=tools,
        toolsets=toolsets,
        generated_at=stamp,
        generated_at_source=source,
    )
    LOCK_PATH.write_text(
        json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[freeze_contract] 已写回 {CONTRACT_PATH.relative_to(ROOT)}")
    print(f"[freeze_contract] 已生成 {LOCK_PATH.relative_to(ROOT)}")
    for role, digest in system_prompts.items():
        print(f"  system_prompt_sha256[{role}] = {digest}")
    for toolset_id, per_role in tools.items():
        for role, digest in per_role.items():
            print(f"  tools_sha256_by_role[{toolset_id}][{role}] = {digest}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="冻结 harness 契约里的哈希占位符")
    parser.add_argument(
        "--check",
        action="store_true",
        help="只校验当前 contract 与重算结果是否一致（不一致则非零退出）",
    )
    parser.add_argument(
        "--generated-at",
        default=None,
        help="写进 lock 的生成时间（ISO-8601）；缺省取输入资产最大 mtime（可复现）",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.check:
        return run_check()
    return run_write(args.generated_at)


if __name__ == "__main__":
    raise SystemExit(main())
