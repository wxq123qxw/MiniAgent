"""角色与任务规格（方案 §7.6 / §7.8）。

**本模块不写任何 prompt 正文。**
角色 prompt 属于 S2 交付物（方案 §7.8「角色 prompt（新增，非官方 prompt）」），
S1 阶段找不到 prompt 文件时抛**明确的** :class:`FileNotFoundError`，
而不是塞一段占位文本污染 system prompt 字节 —— system prompt 的逐字节对齐
是 §8.4「两套框架公平对照」的前提（harness 契约的 ``system_prompt_sha256``）。

本模块只做两件事：

1. 定义 :class:`RoleSpec`（角色规格）与 :class:`TaskSpec`（一次运行的输入）；
2. 从 ``configs/toolsets/*.json`` 读出「角色 → 可见工具」的映射
   （方案 §7.5：该文件是角色→工具的**唯一真源**）。

依赖方向：本模块只依赖标准库与 :mod:`miniagent.types` 之外的东西，
不 import 任何 ``miniagent.*`` 运行时模块，避免与其它分片形成环。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_CONFIGS_DIR",
    "TOOLSETS_DIRNAME",
    "PROMPTS_DIRNAME",
    "DEFAULT_MAX_LLM_CALLS",
    "DEFAULT_MAX_VALIDATOR_RETRIES",
    "RoleSpec",
    "TaskSpec",
    "load_toolset",
    "role_tools",
    "load_role_prompt",
    "load_role_spec",
]

#: 项目根目录（``src/miniagent/agents/roles.py`` → 上溯三级）。
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIGS_DIR = PROJECT_ROOT / "configs"
TOOLSETS_DIRNAME = "toolsets"
PROMPTS_DIRNAME = "prompts"

#: 方案 §8.3 harness 契约里的默认 LLM 调用上限（task1=12 / task2=8）。
DEFAULT_MAX_LLM_CALLS: dict[str, int] = {"task1": 12, "task2": 8}

#: 方案 §8.3 harness 契约里的 ``max_validator_retries``。
DEFAULT_MAX_VALIDATOR_RETRIES = 2


# ------------------------------------------------------------------ 规格数据结构
@dataclass(frozen=True)
class RoleSpec:
    """一个角色的规格。

    Attributes:
        name: 角色名，与 ``configs/toolsets/*.json`` 里 ``roles`` 的键一致
            （``solver_words`` / ``solver_sents`` / ``solver_emotion`` / ``solver_task2``）。
        system_prompt: system 消息正文，**逐字节**参与 §8.4 的对齐断言。
        toolset_id: 工具集 ID，对应 ``configs/toolsets/{toolset_id}.json``。
        allowed_tools: 该角色可见的工具名，来自 toolset 文件的 ``roles.<name>.tools``；
            空元组表示「不额外过滤，由注册表按权限决定」。
        max_llm_calls: 该角色的 LLM 调用上限（「最大步数」= LLM 调用次数，§8.4）。
        max_validator_retries: 纯文本 JSON 兜底路径的最大校验重试次数。
    """

    name: str
    system_prompt: str
    toolset_id: str
    allowed_tools: tuple[str, ...] = ()
    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS["task1"]
    max_validator_retries: int = DEFAULT_MAX_VALIDATOR_RETRIES


@dataclass(frozen=True)
class TaskSpec:
    """一次角色运行的输入（对应评测集的一条 item，或某个 item 的一个片段）。

    Attributes:
        task_id: 运行内唯一的任务标识（写进 trace / items.jsonl）。
        task_kind: ``"task1"`` 或 ``"task2"``，决定用哪套段内校验规则。
        item: 原始题目 dict（键与评测集一致，例如 ``idx`` / ``qa_words`` / ``qa_sents``）。
        instruction: 追加给模型的任务说明（拼在 user 消息里）。
        extra: 其它角色自定义载荷。
    """

    task_id: str
    task_kind: str = "task1"
    item: dict[str, Any] = field(default_factory=dict)
    instruction: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def item_idx(self) -> int | None:
        """题目 idx（没有或不是整数则为 None）。"""
        idx = self.item.get("idx")
        if isinstance(idx, bool):
            return None
        if isinstance(idx, int):
            return idx
        if isinstance(idx, str) and idx.lstrip("-").isdigit():
            return int(idx)
        return None

    def render(self) -> str:
        """默认上下文构建器用的 user 消息正文（确定性序列化，便于逐字节比对）。"""
        payload = {
            "task_id": self.task_id,
            "task": self.task_kind,
            "instruction": self.instruction,
            "item": self.item,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


# ------------------------------------------------------------------ 配置加载
def load_toolset(toolset_id: str, *, configs_dir: Path | None = None) -> dict[str, Any]:
    """读取 ``configs/toolsets/{toolset_id}.json``。"""
    base = Path(configs_dir) if configs_dir is not None else DEFAULT_CONFIGS_DIR
    path = base / TOOLSETS_DIRNAME / f"{toolset_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"找不到工具集配置：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def role_tools(
    toolset_id: str, role_name: str, *, configs_dir: Path | None = None
) -> tuple[str, ...]:
    """角色 → 可见工具名。

    数据来源是 toolset 文件（方案 §7.5 的唯一真源），不是代码里的硬编码表。
    """
    data = load_toolset(toolset_id, configs_dir=configs_dir)
    roles = data.get("roles") or {}
    if role_name not in roles:
        raise KeyError(
            f"工具集 {toolset_id!r} 里没有角色 {role_name!r}；可用角色：{sorted(roles)}"
        )
    tools = roles[role_name].get("tools") or []
    return tuple(str(t) for t in tools)


def load_role_prompt(role_name: str, *, prompts_dir: Path | None = None) -> str:
    """读取 ``configs/prompts/{role_name}.md``。

    S2 之前该目录不存在，调用方会拿到明确的 FileNotFoundError（而不是默认 prompt）。
    """
    base = (
        Path(prompts_dir)
        if prompts_dir is not None
        else DEFAULT_CONFIGS_DIR / PROMPTS_DIRNAME
    )
    path = base / f"{role_name}.md"
    if not path.exists():
        raise FileNotFoundError(
            f"缺少角色 {role_name!r} 的 system prompt 文件：{path}。"
            "角色 prompt 属于 S2 交付物（方案 §7.8）；S1 阶段请显式传 "
            "system_prompt=...，或用占位串做单测——不要在这里塞默认 prompt，"
            "那会破坏 §8.4 的 system prompt 逐字节对齐。"
        )
    return path.read_text(encoding="utf-8")


def load_role_spec(
    role_name: str,
    *,
    toolset_id: str,
    system_prompt: str | None = None,
    task_kind: str = "task1",
    prompts_dir: Path | None = None,
    configs_dir: Path | None = None,
    max_llm_calls: int | None = None,
    max_validator_retries: int = DEFAULT_MAX_VALIDATOR_RETRIES,
) -> RoleSpec:
    """角色规格工厂。

    - 工具映射来自 ``configs/toolsets/{toolset_id}.json``（唯一真源）；
    - prompt 来自 ``configs/prompts/{role_name}.md``（S2 提供），
      显式传 ``system_prompt=`` 则跳过该文件（单测与基线对照用）；
    - ``max_llm_calls`` 缺省取 harness 契约里的 task1=12 / task2=8。
    """
    tools = role_tools(toolset_id, role_name, configs_dir=configs_dir)
    prompt = (
        system_prompt
        if system_prompt is not None
        else load_role_prompt(role_name, prompts_dir=prompts_dir)
    )
    limit = (
        max_llm_calls
        if max_llm_calls is not None
        else DEFAULT_MAX_LLM_CALLS.get(task_kind, DEFAULT_MAX_LLM_CALLS["task1"])
    )
    return RoleSpec(
        name=role_name,
        system_prompt=prompt,
        toolset_id=toolset_id,
        allowed_tools=tools,
        max_llm_calls=limit,
        max_validator_retries=max_validator_retries,
    )
