"""S4 **Agent 运行器**：把 MiniAgent / LG1 / LG2 跑到评测集上，产出与基线运行器同构的产物。

产物（与 :mod:`miniagent.runners.run_baseline` 同构，评测器依赖）：
    runs/<id>/config.json  predictions.json  items.jsonl  summary.json  records/  items/

**三种后端（同一份 ToolRegistry / 同一份 prompt / 同一套预算与采样）**

- ``framework=miniagent``（A2 / A3）→ :class:`miniagent.agents.supervisor.Supervisor`
  （A3 = A2 + 经验规则表整段注入 system）；MiniAgent 侧走 :class:`miniagent.llm.client.LLMClient`。
- ``framework=langgraph`` 且配置为 LG1 → :func:`lgbaseline.lg1.run_lg1`
  （LangChain ``create_agent``）；配置为 LG2 → :class:`lgbaseline.lg2.LG2Runner`
  （LangGraph 自建同拓扑图）。LangGraph 侧走 ``langchain_openai.ChatOpenAI``。

**LG1 的口径说明（重要）**：:func:`lgbaseline.lg1.run_lg1` 是**按角色**跑的（它要一个
角色 prompt + 一份角色工具集），而 ``configs/prompts/`` 里也只有四个 solver 角色
prompt、没有「一次答三问」的 A1 prompt。因此本运行器对 LG1 采用「逐 solver 角色跑
``run_lg1`` + 按段归属合并」的接法（段归属与 Supervisor 的 assembler 同口径），
角色级调用上限按「契约总上限 / 角色数」切分，保证 **item 级总调用数**与 MiniAgent
同口径。**这与矩阵里「LG1 = 同 A1 的单 agent」不是一回事**（A1 需要一份覆盖三问的
prompt + 全工具集，本次未实现）——报告里必须如实标注这一偏差。

**配置清单的唯一真源**是 ``configs/experiment_matrix.yaml``：``framework`` 字段由它给出
（本模块不硬编码 framework），CLI 的 ``--config`` 取值也按它的 ``configs[].id`` 校验。

**前缀缓存缓解（协议层，方案 §9 / S4 门禁）**：S4 不采用「重启服务关前缀缓存」，改为
(a) 每个 seed 内按 seed 派生的**确定性随机序**跑配置——见 :func:`config_order_for_seed`；
(b) 每个 seed 块末尾**补跑一次 B0** 作漂移对照——见 :func:`drift_control_order`。
矩阵级调度由根会话在 S4 写；本模块只提供这两个**纯函数**。

**金标隔离**：本模块**不**直接读评测集文件，只经 :mod:`miniagent.runners._evalset`
的既有入口取「agent 可见字段」。

**凭证**：只来自环境变量（``P2_VLLM_BASE_URL`` / ``P2_VLLM_MODEL`` / ``DEEPSEEK_API_KEY`` 等），
代码与产物里都不出现凭证或片段。

**trace（真实 TraceWriter）**：本运行器会把**真实** :class:`miniagent.trace.TraceWriter`
接到运行链路上，于是每个 run 目录里多出两个**纯附加**产物：

- ``spans.jsonl``：span 树（OTel GenAI 命名，见 :mod:`miniagent.trace`）；
- ``content/``：prompt / response 全文的 sidecar（``content/<sha1>.txt``，落盘前脱敏）。

**开关**：环境变量 ``MINIAGENT_TRACE=0`` 关闭（默认开启）。关闭时**行为与开启前完全一致**：
不产生 ``spans.jsonl``、不产生 ``content/`` 目录、其余产物逐字节不变。

**item 级根 span**：每条 item 一个 ``invoke_workflow item-{idx}`` 根 span，
它下面挂 Supervisor 的 ``invoke_workflow {node}`` → ``invoke_agent {role}`` →
``chat {model}`` / ``execute_tool {tool}``，因此面板能按 item 重建「item → 角色 → 调用」树。

**llm span 去重（踩坑记录）**：`AgentLoop` 与 `LLMClient` **各自都有一份**
「``chat {model}``」span 的代码路径。本运行器**只让 AgentLoop 那条落盘**——
:class:`miniagent.llm.client.LLMClient` 拿的是 ``NullTraceWriter``（见 :meth:`MiniAgentBackend._client`）。
若把真实 writer 传给客户端，一次 LLM 调用会出现两条 llm span（重复计数、树变脏）。
prompt / response 的 sidecar 也由 AgentLoop 那条 span 负责写（``input_ref`` / ``output_ref``）。
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from miniagent.agents.roles import TaskSpec, load_role_prompt, load_role_spec
from miniagent.agents.supervisor import Supervisor, _instruction, section_item
from miniagent.llm.client import LLMClient, backend_from_tracks
from miniagent.runners._evalset import (
    agent_items,
    load_eval_set,
    load_eval_set_meta,
    make_guard,
    split_sizes,
)
from miniagent.runners.ablations import (
    ABLATION_BASE,
    EXTRA_ABLATION_IDS,
    FLASH_MODEL,
    THINKING_EFFORT_HIGH,
    TRACK_ONLY_OVERRIDES,
    ablation_llm_overrides,
    ablation_overrides,
    ablation_role_models,
    ablation_sampling_overrides,
    ablation_toolset_id,
    ablation_topology_overrides,
    is_extra_ablation,
)
from miniagent.runners.resolved_config import (
    build_resolved_config,
    canonical_json,
    sha256_text,
)
from miniagent.tools.builtin import register_builtin_tools
from miniagent.tools.registry import ToolRegistry
from miniagent.trace import NullTraceWriter, TraceWriter

__all__ = [
    "CONFIG_IDS",
    "CLI_CONFIG_IDS",
    "EXTRA_ABLATION_IDS",
    "DRIFT_CONTROL_CONFIG",
    "ItemOutcome",
    "ablation_llm_overrides",
    "ablation_overrides",
    "ablation_sampling_overrides",
    "ablation_topology_overrides",
    "config_order_for_seed",
    "drift_control_order",
    "load_matrix",
    "matrix_framework",
    "run_experiment",
    "toolset_id_for",
    "toolset_path_for",
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
MATRIX_PATH = CONFIGS_DIR / "experiment_matrix.yaml"
CONTRACT_PATH = CONFIGS_DIR / "harness_contract.json"
RULES_PATH = CONFIGS_DIR / "experience_rules.json"

#: 本运行器实现的配置。B0N / TRIV / B2 / B3 由各自的运行器负责。
#: ``A1`` = 单 Agent ReAct（整条记录一次提交，角色 ``solver_all``）；
#: ``ABL_*`` = 以 A2 为 base 的消融臂，映射到 ``Supervisor`` 的开关：
#: ``ABL_NO_VERIFIER`` → ``enable_verifier=False``；``ABL_NO_RETRY`` → ``max_section_retries=0``；
#: ``ABL_TOOL_CHOICE_AUTO_FINAL`` → ``force_convergence=False``；``ABL_MAX_CALLS_6`` → 预算 ``max_llm_calls=6``。
#: ``ABL_THINKING_HIGH`` / ``ABL_FLASH`` = **副轨 B 专属**（``configs/experiment_matrix.yaml``
#: 的 ``ablations.track_only`` 声明只跑 B 轨）：改的是 **LLM 调用层**（thinking 级别 / 模型名），
#: **拓扑仍是 A2**（verifier / 重试 / 强制收敛 / 预算全部照旧）。
CONFIG_IDS: tuple[str, ...] = (
    "A2",
    "A3",
    "LG1",
    "LG2",
    "A1",
    "ABL_NO_VERIFIER",
    "ABL_NO_RETRY",
    "ABL_TOOL_CHOICE_AUTO_FINAL",
    "ABL_MAX_CALLS_6",
    "ABL_THINKING_HIGH",
    "ABL_FLASH",
)

#: 副轨 B 专属消融臂（``configs/experiment_matrix.yaml`` 的 ``ablations.track_only``）。
ABLATION_THINKING_HIGH = "ABL_THINKING_HIGH"
ABLATION_FLASH = "ABL_FLASH"

#: **本模块新增登记**的消融臂（``miniagent.runners.ablations.EXTRA_ABLATION_IDS``）。
#:
#: 它们以 A2 为 base、只改某一层参数/开关；``configs/experiment_matrix.yaml`` 冻结在
#: ``ablations.not_run`` 段（``configs/`` 不在本次改动范围内），因此在运行器里
#: **显式登记**：CLI 接受、framework/track 跟随 base（A2 → miniagent / A,B）。
EXTRA_ABLATION_IDS = EXTRA_ABLATION_IDS

#: CLI ``--config`` 的全部可选值 = 矩阵登记的配置 + 本模块新增登记的消融臂。
CLI_CONFIG_IDS: tuple[str, ...] = tuple(CONFIG_IDS) + tuple(EXTRA_ABLATION_IDS)

#: 每个 seed 块末尾补跑的漂移对照配置（协议层前缀缓存缓解的 (b) 项）。
DRIFT_CONTROL_CONFIG = "B0"

#: **合规标注**（写进 ``summary.json`` 的 ``compliance`` 字段）。
#:
#: 阶段 3b 的几个 flagged 臂必须在产物里自曝「不作为竞赛提交」/「违反禁止 RAG」。
COMPLIANCE_NOTES: dict[str, str] = {
    "ABL_RETRIEVAL_ON": (
        "副轨 flagged 消融：**违反官方禁止 RAG（查询时语料检索），不作为竞赛提交**；"
        "且语料只含诗题/作者/正文，不含任何金标。"
    ),
    "ABL_EXPERIENCE_MEMORY": (
        "副轨 flagged 消融：**接入向量记忆（主轨禁止向量库），不作为竞赛提交**；"
        "向量为 hashing 近似，**非语义向量**。"
    ),
    "ABL_LEXICON_LOOKUP": (
        "副轨 flagged 消融：接入通用公开词表，**不作为竞赛提交**；"
        "词表不含训练集/评测集派生内容，不含情感标签池。"
    ),
    "ABL_ALLUSION_HINTS_TOOL": (
        "副轨 flagged 消融：典故提示改由静态触发词表查询（**只给类别、不给释义**），"
        "属边界情形，**不作为竞赛提交**。"
    ),
    "ABL_STRICT_TOOLS": (
        "副轨消融：tools 数组改用 strict schema 形态（DeepSeek beta base_url）；"
        "副轨闭源模型，**不作为竞赛提交**。"
    ),
    "ABL_LLM_ROUTER": (
        "副轨消融：规划/路由角色改用 LLM（deepseek-flash）；副轨闭源模型，**不作为竞赛提交**。"
    ),
    "ABL_LLM_VERIFIER": (
        "副轨消融：校验角色追加 LLM 自检（deepseek-flash）；副轨闭源模型，**不作为竞赛提交**。"
    ),
}

#: 漂移对照在矩阵里必须存在（否则「末尾补跑 B0」无从谈起）。
_MATRIX_REQUIRED_IDS = (DRIFT_CONTROL_CONFIG,)

#: trace 开关的环境变量名；``MINIAGENT_TRACE=0`` 关闭（默认开启）。
TRACE_ENV = "MINIAGENT_TRACE"

#: 视为「关闭」的取值（大小写不敏感）。
_TRACE_OFF = ("0", "false", "no", "off")


def trace_enabled() -> bool:
    """本 run 是否落 trace（默认开启；``MINIAGENT_TRACE=0`` 关闭）。

    关闭时**完全**退回改动前的行为：不建 ``spans.jsonl``、不建 ``content/`` 目录，
    其余产物逐字节不变。
    """
    raw = os.environ.get(TRACE_ENV, "")
    return str(raw).strip().lower() not in _TRACE_OFF


# ------------------------------------------------------------------ 配置清单（唯一真源）
def load_matrix(path: Path | str | None = None) -> dict[str, Any]:
    """读 ``configs/experiment_matrix.yaml``（配置清单的唯一真源）。"""
    import yaml  # 局部 import：只有本模块真正读矩阵时才需要 YAML 解析器

    target = Path(path) if path is not None else MATRIX_PATH
    blob = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(blob, dict) or not isinstance(blob.get("configs"), list):
        raise ValueError(f"实验矩阵格式不对（缺少 configs 列表）：{target}")
    return blob


def _matrix_configs(matrix: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in matrix.get("configs") or []:
        if isinstance(entry, dict) and entry.get("id"):
            out[str(entry["id"])] = entry
    return out


def matrix_framework(config_id: str, *, matrix: dict[str, Any] | None = None) -> str:
    """返回该配置在实验矩阵里声明的 ``framework``（``miniagent`` / ``langgraph`` / ``none``）。

    **不在本模块硬编码** framework：矩阵是唯一真源，矩阵改了就跟着改。
    """
    blob = matrix if matrix is not None else load_matrix()
    configs = _matrix_configs(blob)
    if config_id not in configs:
        # 消融臂在矩阵的 ablations 段（base=A2），framework 跟随 base。
        abl = blob.get("ablations") or {}
        run_ids = {str(x) for x in (abl.get("run") or [])}
        if config_id in run_ids or is_extra_ablation(config_id):
            base = str(abl.get("base", ABLATION_BASE))
            return str((configs.get(base) or {}).get("framework") or "miniagent")
        raise KeyError(
            f"实验矩阵里没有配置 {config_id!r}；可用：{sorted(configs)}（消融：{sorted(run_ids)}）"
        )
    framework = str((configs[config_id] or {}).get("framework") or "none")
    return framework


def matrix_tracks(config_id: str, *, matrix: dict[str, Any] | None = None) -> list[str]:
    """该配置允许的轨（``A`` / ``B``）。"""
    blob = matrix if matrix is not None else load_matrix()
    configs = _matrix_configs(blob)
    if config_id not in configs:
        # 消融臂：优先用矩阵的 track_only，否则跟随 base 的 tracks。
        abl = blob.get("ablations") or {}
        run_ids = {str(x) for x in (abl.get("run") or [])}
        if config_id in run_ids or is_extra_ablation(config_id):
            # 阶段 3b 的臂：``ablations.TRACK_ONLY_OVERRIDES`` 优先（矩阵冻结在
            # ``not_run`` 段，改不了；只能由本模块登记「只在副轨 B 跑」）。
            override = TRACK_ONLY_OVERRIDES.get(config_id)
            if override:
                return list(override)
            track_only = {
                str(k): [str(t) for t in v] for k, v in (abl.get("track_only") or {}).items()
            }
            if config_id in track_only:
                return list(track_only[config_id])
            base = str(abl.get("base", ABLATION_BASE))
            return [str(x) for x in ((configs.get(base) or {}).get("tracks") or [])]
        raise KeyError(f"实验矩阵里没有配置 {config_id!r}")
    return [str(x) for x in ((configs[config_id] or {}).get("tracks") or [])]


# ------------------------------------------------------------------ 前缀缓存缓解（纯函数）
def config_order_for_seed(seed: int, configs: Sequence[str]) -> list[str]:
    """某个 seed 内跑配置的**确定性随机序**（协议层前缀缓存缓解的 (a) 项）。

    为什么要有这个顺序：如果永远按「先 B0 后 A2」这种固定顺序跑，vLLM 的前缀缓存
    会让**后跑的配置**天然吃到更热的缓存，缓存冷热就被误当成配置差异。改成
    「由 seed 派生的确定性随机序」后，同一 seed 的顺序永远可复现，不同 seed 的
    顺序不同 → 缓存冷热在 seed 之间被摊平。

    口径：

    - **确定性**：同一个 ``seed`` + 同一个 ``configs`` 永远得到同一个顺序；
    - **与输入顺序无关**：先按 ``sha256(seed|config)`` 排序，因此调用方传入的
      顺序不影响结果；
    - **不同 seed 顺序不同**：排序键含 seed。

    Args:
        seed: 运行的 seed（矩阵的主 seed：20261101 / 20261102 / 20261103）。
        configs: 本 seed 要跑的配置 id 列表。

    Returns:
        排好序的配置 id 列表（长度与 ``configs`` 相同，元素集合相同）。
    """
    unique = sorted({str(c) for c in configs})
    return sorted(unique, key=lambda cfg: sha256_text(f"{int(seed)}|{cfg}"))


def drift_control_order(seed: int, configs: Sequence[str]) -> list[str]:
    """某个 seed 块的**完整**执行顺序：随机序 + 末尾补跑一次 B0 作漂移对照。

    这是协议层前缀缓存缓解的 (a) + (b) 两项：同一 seed 块内配置顺序由 seed 派生，
    且块末尾固定再跑一次 B0——若 B0 在块首/块中的成绩与块尾这次差得远，说明这段
    时间窗里服务端状态（缓存热度、负载）发生了漂移，而不是配置本身有差异。

    Args:
        seed: seed。
        configs: 本 seed 块要跑的配置 id 列表。

    Returns:
        顺序列表；**B0 会出现两次**（一次在随机序里，一次在块尾作漂移对照），
        前提是 ``B0`` 属于 ``configs``。若 ``B0`` 不在 ``configs`` 里，则不追加
        （没有漂移对照就没有追加）。
    """
    order = config_order_for_seed(seed, configs)
    if DRIFT_CONTROL_CONFIG in order:
        order = order + [DRIFT_CONTROL_CONFIG]
    return order


# ------------------------------------------------------------------ 契约 / 工具 / prompt
def load_contract(path: Path | str | None = None) -> dict[str, Any]:
    """读 ``configs/harness_contract.json``（采样 / 预算 / tool_choice 的唯一真源）。"""
    target = Path(path) if path is not None else CONTRACT_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def contract_track_key(track: str) -> str:
    """CLI 轨（``A`` / ``B``）→ 契约里的轨键（``trackA`` / ``trackB``）。"""
    key = str(track).strip().upper()
    if key in ("A", "TRACKA"):
        return "trackA"
    if key in ("B", "TRACKB"):
        return "trackB"
    raise ValueError(f"未知 track={track!r}（只支持 A / B）")


def build_sampling(track: str, seed: int | None, contract: dict[str, Any]) -> dict[str, Any]:
    """按 harness 契约生成本 run 的采样配置（三套框架共用这一份）。"""
    sampling = ((contract.get("sampling") or {}).get(contract_track_key(track))) or {}
    return {
        "temperature": float(sampling.get("temperature", 0.2)),
        "max_tokens": int(sampling.get("max_tokens", 512)),
        "seed": seed if contract_track_key(track) == "trackA" else None,
        "thinking": str(sampling.get("thinking", "n/a")),
    }


def toolset_id_for(task: str, track: str, config_id: str = "") -> str:
    """该配置用的 toolset id。

    默认是 ``{task}_track{track}``；阶段 3b 的几个臂有**专属** toolset
    （``configs/toolsets/task1_trackB_abl_*.json``）——新增工具只对对应臂可见，
    既有的 toolset 文件**一个字节都不能改**（改了已跑的 18 个 B 轨 run 的
    ``config_sha256`` 就不可复现了）。
    """
    override = ablation_toolset_id(config_id)
    if override:
        return str(override)
    return f"{task}_track{str(track).strip().upper()}"


def toolset_path_for(task: str, track: str, config_id: str = "") -> Path:
    """该配置的 toolset 配置文件路径。"""
    return CONFIGS_DIR / "toolsets" / f"{toolset_id_for(task, track, config_id)}.json"


def build_registry(task: str, track: str, config_id: str = "") -> ToolRegistry:
    """造本 run 的**唯一**工具注册表（三套框架共用同一份）。"""
    toolset = toolset_path_for(task, track, config_id)
    if not toolset.exists():
        raise FileNotFoundError(f"找不到工具集配置：{toolset}")
    registry = ToolRegistry(toolset_path=toolset)
    register_builtin_tools(registry, task=task)
    return registry


def rules_long_term() -> str:
    """把 ``configs/experience_rules.json`` 渲染成注入 system 的规则块（确定性）。

    规则表是**流程/格式**规则，不含诗歌内容知识（该文件自带 content_constraint）。
    A3 = A2 + 这段整段注入；A2 不注入。
    """
    if not RULES_PATH.exists():
        return ""
    blob = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    lines: list[str] = []
    for rule in blob.get("rules") or []:
        if not isinstance(rule, dict):
            continue
        rid = str(rule.get("id") or "").strip()
        statement = str(rule.get("statement") or "").strip()
        if not statement:
            continue
        lines.append(f"[{rid}] {statement}" if rid else statement)
    return "\n".join(lines)


def prompt_hash_by_role(roles: Sequence[str], *, long_term: str = "") -> dict[str, str]:
    """各角色的**最终 system 消息**哈希（契约 ``system_prompt_sha256`` 的口径）。

    最终 system = ``configs/prompts/<role>.md`` 正文（+ A3 的规则块整段）。
    """
    out: dict[str, str] = {}
    for role in roles:
        text = load_role_prompt(role)
        if long_term:
            text = text + "\n\n" + long_term
        out[role] = sha256_text(text)
    return out


def agent_long_term(config_id: str) -> str:
    """该配置注入 system 的经验规则块（A3 才有；其余为空）。

    **唯一真源**：运行器与 ``scripts/freeze_configs.py`` 都调它，
    否则 A3 的 ``system_prompt_sha256`` 会因口径漂移而与白名单不符。
    """
    return rules_long_term() if config_id == "A3" else ""


def agent_resolved_config(
    *,
    config_id: str,
    framework: str,
    track: str,
    task: str,
    eval_set: str,
    split: str | None,
    seed: int | None,
    contract: dict[str, Any],
    registry: ToolRegistry,
    backend: Any,
    long_term: str | None = None,
) -> dict[str, Any]:
    """构造 A2/A3/LG1/LG2 这条运行路径的 resolved config（**哈希口径的唯一实现**）。

    运行器与 ``scripts/freeze_configs.py`` 共用本函数：白名单里的
    ``config_sha256`` 必须与运行器实跑算出来的**逐字节一致**，否则
    locked 守卫会因为「哈希不在白名单」而拒绝合法 run。
    """
    long_term = agent_long_term(config_id) if long_term is None else long_term
    sampling = build_sampling(track, seed, contract)
    # 消融臂的**采样口径**差异（``ABL_TEMP_0`` / ``ABL_SEED_FIXED_OFF``）——
    # 必须同时改「实际发给模型的参数」与「哈希载荷里的 sampling」，否则两边口径不一致。
    sampling.update(ablation_sampling_overrides(config_id))
    tool_choice = contract.get("tool_choice") or {}
    tool_choice_default = str(tool_choice.get("default", "auto"))
    topology = ablation_topology_overrides(config_id)
    if topology.get("tool_choice_default"):
        tool_choice_default = str(topology["tool_choice_default"])
    max_llm_calls = int((contract.get("max_llm_calls") or {}).get(task, 12))
    if is_extra_ablation(config_id) and topology.get("max_llm_calls"):
        # **新臂**：哈希载荷里的 ``max_llm_calls`` 与实际预算一致（既有臂保持原样，
        # 它们的 ``config_sha256`` 已经冻结，改了会与白名单失配）。
        max_llm_calls = int(topology["max_llm_calls"])
    extra: dict[str, Any] = {
        "runner": "run_agent",
        "toolset_id": backend.toolset_id,
        "long_term_rules": bool(long_term),
        "prefix_cache_protocol": "seed_derived_order+drift_control",
    }
    # 消融臂的 LLM 层差异记进 ``extra``（**只对新臂加这一键**：
    # 既有配置的 ``extra`` 必须逐键不变，否则 config_sha256 会漂移）。
    ablation = ablation_llm_overrides(config_id)
    if is_extra_ablation(config_id):
        # 新登记的臂：记**全部**差异（LLM 层 + 采样层 + 拓扑层），便于复现。
        ablation = ablation_overrides(config_id)
    if ablation:
        extra["ablation"] = dict(ablation)
    return build_resolved_config(
        config_id=config_id,
        track=str(track).upper(),
        framework=framework,
        task=task,
        eval_set=str(eval_set),
        split=split or "all",
        seeds=[int(seed)] if seed is not None else [],
        sampling=sampling,
        toolset_sha256=toolset_hash(toolset_path_for(task, track, config_id)),
        tools_sha256_by_role=tools_hash_by_role(
            registry,
            backend.roles,
            strict=bool(topology.get("strict_tools", False)),
        ),
        system_prompt_sha256=prompt_hash_by_role(backend.roles, long_term=long_term),
        max_llm_calls=max_llm_calls,
        tool_choice={
            "default": tool_choice_default,
            "final_step": tool_choice.get("final_step"),
        },
        extra=extra,
    )


def tools_hash_by_role(
    registry: ToolRegistry, roles: Sequence[str], *, strict: bool = False
) -> dict[str, str]:
    """各角色**实际发给模型**的 tools 数组哈希（契约 ``tools_sha256_by_role`` 的口径）。

    ``strict=True``（消融 ``ABL_STRICT_TOOLS``）时取 **strict 形态**的那份数组——
    该臂实际发给模型的就是它，哈希必须与实际一致。
    """
    out: dict[str, str] = {}
    for role in roles:
        specs = registry.openai_specs(role=role, strict=strict)
        out[role] = sha256_text(canonical_json(specs))
    return out


def toolset_hash(toolset_path: Path) -> str:
    """工具集配置文件的规范化 JSON 哈希（契约 ``toolset_sha256`` 的口径）。"""
    blob = json.loads(Path(toolset_path).read_text(encoding="utf-8"))
    return sha256_text(canonical_json(blob))


# ------------------------------------------------------------------ 单 item 结果
@dataclass
class ItemOutcome:
    """一条 item 的运行结果：答案记录 + 与基线对齐的过程指标。"""

    idx: int
    record: dict[str, Any]
    termination: str = "ok"
    llm_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    retries: int = 0
    truncated_calls: int = 0
    parse_ok: bool = False
    finish_reason: str = ""
    degraded: bool = False
    failures: list[dict[str, Any]] = field(default_factory=list)

    def meta(self) -> dict[str, Any]:
        """基线同构的 item 级记录（**字段名固定**，S4 打分器依赖它们）。"""
        return {
            "idx": self.idx,
            "termination": self.termination,
            "llm_calls": int(self.llm_calls),
            "tool_calls": int(self.tool_calls),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "cached_tokens": int(self.cached_tokens),
            "cost_usd": round(float(self.cost_usd), 8),
            "latency_ms": int(self.latency_ms),
            "retries": int(self.retries),
            "truncated_calls": int(self.truncated_calls),
            "parse_ok": bool(self.parse_ok),
            "finish_reason": self.finish_reason,
            "degraded": bool(self.degraded),
            "failures": list(self.failures),
        }


def normalize_record(task: str, idx: int, raw: dict[str, Any]) -> dict[str, Any]:
    """把后端记录整成基线同构的答案记录（task1 / task2 各一套键）。"""
    raw = raw if isinstance(raw, dict) else {}
    if task == "task2":
        flag = raw.get("flag")
        return {
            "idx": idx,
            "flag": int(flag) if isinstance(flag, int) and not isinstance(flag, bool) else None,
            "answer": str(raw.get("answer") or ""),
        }
    words = raw.get("ans_qa_words")
    sents = raw.get("ans_qa_sents")
    choose = str(raw.get("choose_id") or "")
    return {
        "idx": idx,
        "ans_qa_words": {str(k): str(v) for k, v in words.items()} if isinstance(words, dict) else {},
        "ans_qa_sents": {str(k): str(v) for k, v in sents.items()} if isinstance(sents, dict) else {},
        "choose_id": choose if choose.strip().upper() in ("A", "B", "C", "D") else "",
    }


# ------------------------------------------------------------------ 后端
class _CountingLLM:
    """包一层 LLM 客户端，按 item 累计调用次数 / token / 延迟 / 重试 / 截断。

    MiniAgent 侧的 item 级指标从这里取（Supervisor 只回预算快照，回不到绝对值）。
    """

    def __init__(
        self,
        inner: Any,
        *,
        temperature: float | None = None,
        seed: int | None = None,
        thinking: bool = False,
        reasoning_effort: str = THINKING_EFFORT_HIGH,
    ) -> None:
        self.inner = inner
        self._temperature = temperature
        self._seed = seed
        self._thinking = bool(thinking)
        self._reasoning_effort = str(reasoning_effort or THINKING_EFFORT_HIGH)
        self.reset()

    def reset(self) -> None:
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.cost_usd = 0.0
        self.latency_ms = 0
        self.retries = 0
        self.truncated_calls = 0
        self.finish_reason = ""

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        # AgentLoop 不传 temperature/seed → 按 harness 契约补齐（否则请求体与
        # 契约的 sampling 口径不一致，两套框架就不在同一采样条件下）。
        if self._temperature is not None and kwargs.get("temperature") is None:
            kwargs["temperature"] = self._temperature
        if self._seed is not None and kwargs.get("seed") is None:
            kwargs["seed"] = self._seed
        # thinking 消融臂（``ABL_THINKING_HIGH``）：在 **LLM 调用层** 打开 thinking。
        # 后端 ``supports_thinking=False``（主轨 A）时客户端自己会忽略这两个参数，
        # 因此这一步**不会**影响主轨。
        if self._thinking and not kwargs.get("thinking"):
            kwargs["thinking"] = True
            if not kwargs.get("reasoning_effort"):
                kwargs["reasoning_effort"] = self._reasoning_effort
        response = await self.inner.complete(messages, **kwargs)
        usage = getattr(response, "usage", None)
        self.llm_calls += 1
        if usage is not None:
            self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            self.cached_tokens += int(getattr(usage, "cached_tokens", 0) or 0)
            self.cost_usd += float(getattr(usage, "cost_usd", 0.0) or 0.0)
        self.latency_ms += int(getattr(response, "latency_ms", 0) or 0)
        self.retries += int(getattr(response, "retries", 0) or 0)
        reason = str(getattr(response, "finish_reason", "") or "")
        if reason:
            self.finish_reason = reason
        if reason == "length":
            self.truncated_calls += 1
        return response


def _client_budget() -> Any:
    """客户端级预算：**不降级**（避免跨 item 累计触发 max_tokens 收紧）。

    真正的 item 级预算由 AgentLoop / BudgetGuard 按 harness 契约执行；客户端这一层
    只做连接与记账，因此上限放到实际不可能触发的量级。
    """
    from miniagent.types import Budget

    return Budget(
        max_llm_calls=10**9,
        max_tool_calls=10**9,
        max_prompt_tokens=10**12,
        max_cost_usd=1e9,
        max_wall_seconds=10**9,
    )


class MiniAgentBackend:
    """``framework=miniagent`` 后端：Supervisor 多智能体编排（A2 / A3）。"""

    name = "miniagent"

    @property
    def roles(self) -> tuple[str, ...]:
        return self._roles

    @property
    def toolset_id(self) -> str:
        return self._toolset_id

    @property
    def llm_model(self) -> str:
        """本 run **实际发给后端**的模型名（``ABL_FLASH`` 会换成 ``deepseek-flash``）。"""
        return self._model_name or backend_from_tracks(self._track).model

    def __init__(
        self,
        *,
        task: str,
        track: str,
        registry: ToolRegistry,
        contract: dict[str, Any],
        llm: Any | None = None,
        model: Any | None = None,
        long_term: str = "",
        config_id: str = "A2",
        trace: Any | None = None,
    ) -> None:
        self._config_id = str(config_id)
        self._task = task
        self._track = track
        self._registry = registry
        self._contract = contract
        self._long_term = long_term
        #: 本 run 的 trace 写入器（真实 TraceWriter 或 NullTraceWriter）。
        #: ``MINIAGENT_TRACE=0`` 时是后者：不产生任何 span / content 文件。
        self._trace = trace if trace is not None else NullTraceWriter("null")
        self._toolset_id = toolset_id_for(task, track, config_id)
        if self._config_id == "A1":
            if task != "task1":
                raise ValueError("A1（单 Agent 一次解决三问）只适用于 task1")
            self._roles: tuple[str, ...] = ("solver_all",)
        else:
            self._roles = ("solver_task2",) if task == "task2" else (
                "solver_words",
                "solver_sents",
                "solver_emotion",
            )
        self._role_specs = {
            role: load_role_spec(role, toolset_id=self._toolset_id, task_kind=task)
            for role in self._roles
        }
        limits = (contract.get("max_llm_calls") or {})
        budget = (contract.get("budget") or {})
        self._max_llm_calls = int(limits.get(task, 12))
        self._budget_kwargs = {
            "max_llm_calls": self._max_llm_calls,
            "max_tool_calls": int(budget.get("max_tool_calls", 24)),
            "max_prompt_tokens": int(budget.get("max_prompt_tokens", 200_000)),
            "max_cost_usd": float(budget.get("max_cost_usd", 1.0)),
            "max_wall_seconds": int(budget.get("max_wall_seconds", 300)),
        }
        # ---- 消融臂 → Supervisor / AgentLoop / ContextManager 开关
        # （真源：``miniagent.runners.ablations.TOPOLOGY_OVERRIDES``；既有臂的取值
        #   与改动前逐字一致）。
        topology = ablation_topology_overrides(self._config_id)
        self._enable_verifier = bool(topology.get("enable_verifier", True))
        self._max_section_retries = int(topology.get("max_section_retries", 2))
        self._force_convergence = bool(topology.get("force_convergence", True))
        self._feed_tool_errors = bool(topology.get("feed_tool_errors", True))
        self._enable_context_compression = bool(
            topology.get("enable_context_compression", True)
        )
        self._enable_notes = bool(topology.get("enable_notes", True))
        self._require_tool_call = bool(topology.get("require_tool_call", False))
        # ---- 阶段 3b：strict tools / LLM 路由 / LLM 校验 ----
        #: 消融 ``ABL_STRICT_TOOLS``：tools 数组改用 strict 形态（走 beta base_url）。
        self._strict_tools = bool(topology.get("strict_tools", False))
        #: 消融 ``ABL_LLM_ROUTER`` / ``ABL_LLM_VERIFIER``：规划/校验角色改用 LLM。
        self._use_llm_router = bool(topology.get("use_llm_router", False))
        self._use_llm_verifier = bool(topology.get("use_llm_verifier", False))
        self._role_models = ablation_role_models(config_id)
        if topology.get("max_llm_calls"):
            self._max_llm_calls = int(topology["max_llm_calls"])
            self._budget_kwargs["max_llm_calls"] = self._max_llm_calls
        # ---- 副轨 B 专属消融臂 → LLM 调用层（拓扑不变，仍是 A2）
        overrides = ablation_llm_overrides(self._config_id)
        self._thinking = bool(overrides.get("thinking"))
        self._reasoning_effort = str(overrides.get("reasoning_effort") or THINKING_EFFORT_HIGH)
        self._model_name = str(overrides["model"]) if overrides.get("model") else None
        self._sampling = build_sampling(track, None, contract)
        # 采样口径差异（``ABL_TEMP_0`` / ``ABL_SEED_FIXED_OFF``）。
        self._sampling.update(ablation_sampling_overrides(self._config_id))
        #: ``ABL_SEED_FIXED_OFF``：不向模型传 seed（主轨 A 默认传 per-run seed）。
        self._pass_seed = self._config_id != "ABL_SEED_FIXED_OFF"
        self._inner_llm = llm
        self._model = model

    def _client(self, seed: int | None, concurrency: int) -> Any:
        if self._inner_llm is not None:
            return self._inner_llm
        # ``ABL_FLASH``：换模型（``deepseek-flash``）；其余配置沿用该轨的默认模型。
        backend = backend_from_tracks(self._track, model=self._model_name)
        backend.concurrency = int(concurrency)
        # 副轨（DeepSeek）按契约不传 seed（API 无该参数）；
        # ``ABL_SEED_FIXED_OFF`` 在主轨上也不传。
        effective_seed = self._effective_seed(seed)
        # **不给客户端传 trace**（llm span 去重）：``LLMClient`` 里也有一份
        # 「``chat {model}``」span 的代码路径，真实 writer 只交给 AgentLoop，
        # 因此一次 LLM 调用只落**一条** llm span。
        return LLMClient(backend, budget=_client_budget(), seed=effective_seed)

    def _effective_seed(self, seed: int | None) -> int | None:
        """本次调用**实际传给模型**的 seed（主轨 A 才传；``ABL_SEED_FIXED_OFF`` 不传）。"""
        if not self._pass_seed:
            return None
        return seed if contract_track_key(self._track) == "trackA" else None

    def _role_llm(self, role: str, concurrency: int) -> Any:
        """某个**角色**专用的 LLM 客户端（消融 ``ABL_LLM_ROUTER`` / ``ABL_LLM_VERIFIER``）。

        角色 → 模型的映射见 :data:`miniagent.runners.ablations.ROLE_MODEL_OVERRIDES`
        的实际取值（``ablation_role_models``）：只有 ``planner`` / ``verifier``
        这两个角色会被换成小模型 ``deepseek-flash``，三个 solver 角色不变。
        计数口径与主链路一致（同一个 :class:`_CountingLLM` 包装），
        因此这些额外调用的 token / 成本也会进 ``summary.json``。
        """
        model = self._role_models.get(role)
        if not model:
            return None
        if self._inner_llm is not None:
            # 测试注入的假 LLM：直接复用（单测不区分模型）。
            return self._inner_llm
        backend = backend_from_tracks(self._track, model=model)
        backend.concurrency = int(concurrency)
        client = LLMClient(backend, budget=_client_budget(), seed=None)
        return _CountingLLM(
            client,
            temperature=self._sampling["temperature"],
            seed=None,
            thinking=False,
            reasoning_effort=THINKING_EFFORT_HIGH,
        )

    def attach_trace(self, writer: Any) -> None:
        """把 trace 写入器接到本后端（运行器在 run 目录就绪后调用）。

        **为什么后建**：``--fresh`` 会先 ``rmtree`` 产物目录，trace 文件必须在
        清目录**之后**创建，否则刚开的句柄指向的文件被删掉。
        """
        self._trace = writer

    async def run_item(self, item: dict[str, Any], *, seed: int | None, concurrency: int) -> ItemOutcome:
        from miniagent.types import Budget

        effective_seed = self._effective_seed(seed)
        counter = _CountingLLM(
            self._client(seed, concurrency),
            temperature=self._sampling["temperature"],
            seed=effective_seed,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
        )
        # ---- item 级根 span（``invoke_workflow item-{idx}``）
        # 它是这条 item 所有 span 的根：Supervisor 的节点 span、AgentLoop 的角色
        # span 及其下的 llm / tool span 都挂在它下面 → 面板能按 item 重建树。
        idx = int(item.get("idx") or 0)
        root = self._trace.start_span(
            type="node", name=f"invoke_workflow item-{idx}", tags=("miniagent",)
        )
        root.set_attributes(**{"miniagent.node": f"item-{idx}", "miniagent.item_idx": idx})
        try:
            if self._config_id == "A1":
                outcome = await self._run_a1(
                    item, counter, trace=self._trace, parent_span_id=root.span_id
                )
            else:
                outcome = await self._run_supervisor(
                    item, counter, root, concurrency=concurrency
                )
        except Exception as exc:  # noqa: BLE001 - 失败也要把 item 根 span 收尾
            root.set_error(type(exc).__name__, str(exc)[:400])
            self._trace.end_span(root, status="error")
            raise
        # item 根 span 收尾（子 span 都已结束）。
        self._trace.end_span(root, status="ok")
        return outcome

    async def _run_supervisor(
        self, item: dict[str, Any], counter: Any, root: Any, *, concurrency: int
    ) -> ItemOutcome:
        """Supervisor 路径（A2 / A3 / 消融臂）：产出 item 级指标。

        item 根 span（``root``）的**收尾**在 :meth:`run_item` 里统一做（两条路径
        只 end 一次，避免同一条 span 落两行）。
        """
        from miniagent.types import Budget

        # 阶段 3b：规划/校验角色的小模型客户端（各自计数，结束后并进 item 指标）。
        router_llm = self._role_llm("planner", concurrency) if self._use_llm_router else None
        verifier_llm = self._role_llm("verifier", concurrency) if self._use_llm_verifier else None

        supervisor = Supervisor(
            llm=counter,
            registry=self._registry,
            toolset_id=self._toolset_id,
            task_kind=self._task,
            role_specs=self._role_specs,
            trace=self._trace,
            parent_span_id=root.span_id,
            budget_factory=lambda: Budget(**self._budget_kwargs),
            long_term=self._long_term or None,
            max_section_retries=self._max_section_retries,
            enable_verifier=self._enable_verifier,
            force_convergence=self._force_convergence,
            enable_context_compression=self._enable_context_compression,
            enable_notes=self._enable_notes,
            feed_tool_errors=self._feed_tool_errors,
            require_tool_call=self._require_tool_call,
            strict_tools=self._strict_tools,
            router_llm=router_llm,
            verifier_llm=verifier_llm,
            use_llm_router=self._use_llm_router,
            use_llm_verifier=self._use_llm_verifier,
        )
        result = await supervisor.run_item(item)
        failures: list[dict[str, Any]] = [
            {"level": "verifier", "error": str(v)} for v in (result.violations or [])
        ]
        if result.graph_error:
            failures.append({"level": "graph", "error": str(result.graph_error)[:300]})
        record = normalize_record(self._task, int(item.get("idx") or 0), result.record)
        has_content = bool(record.get("choose_id")) or any(
            record.get("ans_qa_words", {}).values()
        ) or any(record.get("ans_qa_sents", {}).values()) or record.get("flag") is not None
        # 角色小模型的额外调用并进 item 指标（否则 summary 会漏记这部分 token/成本）。
        extra_calls = 0
        extra_prompt = 0
        extra_completion = 0
        extra_cached = 0
        extra_cost = 0.0
        extra_latency = 0
        extra_retries = 0
        extra_truncated = 0
        for client in (router_llm, verifier_llm):
            if isinstance(client, _CountingLLM):
                extra_calls += client.llm_calls
                extra_prompt += client.prompt_tokens
                extra_completion += client.completion_tokens
                extra_cached += client.cached_tokens
                extra_cost += client.cost_usd
                extra_latency += client.latency_ms
                extra_retries += client.retries
                extra_truncated += client.truncated_calls
        outcome = ItemOutcome(
            idx=int(item.get("idx") or 0),
            record=record,
            termination=str(result.termination or "ok"),
            llm_calls=counter.llm_calls + extra_calls,
            tool_calls=sum(int(s.tool_calls or 0) for s in (result.sections or {}).values()),
            prompt_tokens=counter.prompt_tokens + extra_prompt,
            completion_tokens=counter.completion_tokens + extra_completion,
            cached_tokens=counter.cached_tokens + extra_cached,
            cost_usd=counter.cost_usd + extra_cost,
            latency_ms=counter.latency_ms + extra_latency,
            retries=counter.retries + extra_retries,
            truncated_calls=counter.truncated_calls + extra_truncated,
            parse_ok=bool(result.termination == "ok" and has_content),
            finish_reason=counter.finish_reason,
            degraded=bool(result.degraded),
            failures=failures,
        )
        # item 根 span 由 :meth:`run_item` 统一收尾（两条路径只在这里 end 一次，
        # 避免同一条 span 落两行）。
        return outcome

    async def _run_a1(
        self,
        item: dict[str, Any],
        counter: Any,
        *,
        trace: Any = None,
        parent_span_id: str | None = None,
    ) -> ItemOutcome:
        """A1：单 Agent ReAct——一个 ``solver_all`` 角色一次提交整条记录（无编排、无回灌）。

        **trace**：A1 这条路径**同样**要落 span（历史上只接了 Supervisor 路径，
        差点又漏掉 A1）——``trace`` 传真实 writer，``parent_span_id`` 传 item 根 span。
        """
        from miniagent.agents.loop import AgentLoop
        from miniagent.agents.roles import TaskSpec
        from miniagent.memory import ContextManager, Memory
        from miniagent.types import Budget

        loop = AgentLoop(
            llm=counter,
            tools=self._registry,
            role=self._role_specs["solver_all"],
            memory=Memory(roles=("solver_all",)),
            ctx=ContextManager(),
            trace=trace if trace is not None else NullTraceWriter("null"),
            budget=Budget(**self._budget_kwargs),
            parent_span_id=parent_span_id,
        )
        task = TaskSpec(
            task_id=f"item-{item.get('idx')}",
            task_kind=self._task,
            item=item,
            instruction=(
                "请一次性完成三件事（字词释义 / 诗句翻译 / 情感选择），"
                "并用 submit_answer 提交**整条记录**（三个字段都要填）。"
            ),
            extra={"role": "solver_all"},
        )
        result = await loop.run(task, max_llm_calls=self._max_llm_calls)
        record = normalize_record(self._task, int(item.get("idx") or 0), result.record or {})
        has_content = bool(record.get("choose_id")) or any(
            record.get("ans_qa_words", {}).values()
        ) or any(record.get("ans_qa_sents", {}).values())
        return ItemOutcome(
            idx=int(item.get("idx") or 0),
            record=record,
            termination=str(result.termination or "ok"),
            llm_calls=counter.llm_calls,
            tool_calls=int(result.tool_calls or 0),
            prompt_tokens=counter.prompt_tokens,
            completion_tokens=counter.completion_tokens,
            cached_tokens=counter.cached_tokens,
            cost_usd=counter.cost_usd,
            latency_ms=counter.latency_ms,
            retries=counter.retries,
            truncated_calls=counter.truncated_calls,
            parse_ok=bool(result.termination == "ok" and has_content),
            finish_reason=counter.finish_reason,
            degraded=bool(result.degraded),
            failures=[{"level": "agent", "error": str(n)[:300]} for n in (result.notes or [])],
        )


class LangGraphBackend:
    """``framework=langgraph`` 后端：LG1（``create_agent``）或 LG2（同拓扑自建图）。"""

    name = "langgraph"

    @property
    def roles(self) -> tuple[str, ...]:
        return self._roles

    @property
    def toolset_id(self) -> str:
        return self._toolset_id

    def __init__(
        self,
        *,
        config_id: str,
        task: str,
        track: str,
        registry: ToolRegistry,
        contract: dict[str, Any],
        llm: Any | None = None,
        model: Any | None = None,
    ) -> None:
        from lgbaseline.lg1 import config_from_contract

        self._config_id = config_id
        self._task = task
        self._track = track
        self._registry = registry
        self._contract = contract
        self._model = model
        self._llm = llm
        self._roles = ("solver_task2",) if task == "task2" else (
            "solver_words",
            "solver_sents",
            "solver_emotion",
        )
        self._toolset_id = f"{task}_track{str(track).strip().upper()}"
        self._track_key = contract_track_key(track)
        limits = (contract.get("max_llm_calls") or {})
        budget = (contract.get("budget") or {})
        self._max_llm_calls = int(limits.get(task, 12))
        self._max_tool_calls = int(budget.get("max_tool_calls", 24))
        self._lg_config = config_from_contract(
            role=self._roles[0],
            task_kind=task,
            seed=None,
            track=self._track_key,
            contract=contract,
        )

    # ---- LG2 ------------------------------------------------------------------
    def _lg2_runner(self, seed: int | None) -> Any:
        from lgbaseline.lg2 import LG2Config, LG2Runner

        model = self._model
        if model is None:
            from lgbaseline.lg1 import build_chat_model

            model = build_chat_model(self._lg_config)
        # 副轨（DeepSeek）按契约不传 seed（API 无该参数）。
        effective_seed = seed if self._track_key == "trackA" else None
        cfg = LG2Config.from_contract(
            task_kind=self._task,
            track=self._track_key,
            toolset_id=self._toolset_id,
            seed=effective_seed,
            contract_path=CONTRACT_PATH,
        )
        return LG2Runner(model=model, registry=self._registry, config=cfg)

    async def _run_lg2(self, item: dict[str, Any], seed: int | None) -> ItemOutcome:
        result = await self._lg2_runner(seed).run_item(item)
        record = normalize_record(self._task, int(item.get("idx") or 0), result.record)
        violations = list(getattr(result, "violations", []) or [])
        failures = [{"level": "verifier", "error": str(v)} for v in violations]
        has_content = bool(record.get("choose_id")) or any(
            record.get("ans_qa_words", {}).values()
        ) or any(record.get("ans_qa_sents", {}).values()) or record.get("flag") is not None
        return ItemOutcome(
            idx=int(item.get("idx") or 0),
            record=record,
            termination=str(result.termination or "ok"),
            llm_calls=int(result.llm_calls),
            tool_calls=int(result.tool_calls),
            prompt_tokens=int(result.prompt_tokens),
            completion_tokens=int(result.completion_tokens),
            cached_tokens=int(result.cached_tokens),
            cost_usd=0.0,  # LangGraph 侧不回传成本（vLLM 成本为 0；DeepSeek 成本由基线口径记账）
            latency_ms=0,  # LangGraph 侧不暴露逐次调用延迟
            retries=0,
            truncated_calls=0,
            parse_ok=bool(result.termination == "ok" and has_content),
            finish_reason="",
            degraded=bool(result.degraded),
            failures=failures,
        )

    # ---- LG1 ------------------------------------------------------------------
    async def _run_lg1(self, item: dict[str, Any], seed: int | None) -> ItemOutcome:
        from lgbaseline.lg1 import run_lg1
        from miniagent.segments import ROLE_SECTIONS

        effective_seed = seed if self._track_key == "trackA" else None
        model = self._model
        if model is None:
            from lgbaseline.lg1 import build_chat_model

            model = build_chat_model(
                dataclasses.replace(self._lg_config, seed=effective_seed)
            )

        merged: dict[str, Any] = {"idx": int(item.get("idx") or 0)}
        totals = {"llm_calls": 0, "tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        termination = "ok"
        degraded = False
        failures: list[dict[str, Any]] = []

        for role in self._roles:
            section = ROLE_SECTIONS[role]
            # LG1 的 ``run_lg1`` 内部自建 item 级预算，因此角色级上限按
            # 「契约总上限 / 角色数」切分，保证 **item 级总调用数**与 MiniAgent
            # （Supervisor 三段共用一个 item 预算）同口径。
            cfg = dataclasses.replace(
                self._lg_config,
                role=role,
                max_llm_calls=max(1, self._max_llm_calls // len(self._roles)),
                max_tool_calls=max(1, self._max_tool_calls // len(self._roles)),
            )
            task = TaskSpec(
                task_id=f"item-{item.get('idx')}:{role}",
                task_kind=self._task,
                item=section_item(item, section),
                instruction=_instruction(section, ""),
                extra={"role": role, "section": section},
            )
            result = await run_lg1(self._registry, task=task, config=cfg, role=role, model=model)
            for key in totals:
                totals[key] += int(getattr(result, key, 0) or 0)
            if result.degraded:
                degraded = True
                if termination == "ok":
                    termination = str(result.termination or "degraded")
            for note in result.notes or []:
                failures.append({"level": str(role), "error": str(note)[:300]})
            payload = result.record if isinstance(result.record, dict) else {}
            if self._task == "task2":
                merged["flag"] = payload.get("flag")
                merged["answer"] = payload.get("answer", "")
            else:
                merged[section] = payload.get(section)

        record = normalize_record(self._task, int(item.get("idx") or 0), merged)
        has_content = bool(record.get("choose_id")) or any(
            record.get("ans_qa_words", {}).values()
        ) or any(record.get("ans_qa_sents", {}).values()) or record.get("flag") is not None
        return ItemOutcome(
            idx=int(item.get("idx") or 0),
            record=record,
            termination=termination,
            llm_calls=totals["llm_calls"],
            tool_calls=totals["tool_calls"],
            prompt_tokens=totals["prompt_tokens"],
            completion_tokens=totals["completion_tokens"],
            cached_tokens=totals["cached_tokens"],
            cost_usd=0.0,
            latency_ms=0,
            retries=0,
            truncated_calls=0,
            parse_ok=bool(termination == "ok" and has_content),
            finish_reason="",
            degraded=degraded,
            failures=failures,
        )

    async def run_item(self, item: dict[str, Any], *, seed: int | None, concurrency: int) -> ItemOutcome:
        if self._config_id == "LG1":
            return await self._run_lg1(item, seed)
        return await self._run_lg2(item, seed)


def build_backend(
    *,
    config_id: str,
    framework: str,
    task: str,
    track: str,
    registry: ToolRegistry,
    contract: dict[str, Any],
    llm: Any | None = None,
    model: Any | None = None,
    long_term: str = "",
) -> Any:
    """按 framework 选后端（``miniagent`` / ``langgraph``）。"""
    if framework == "miniagent":
        return MiniAgentBackend(
            task=task,
            track=track,
            registry=registry,
            contract=contract,
            llm=llm,
            model=model,
            long_term=long_term,
            config_id=config_id,
        )
    if framework == "langgraph":
        return LangGraphBackend(
            config_id=config_id,
            task=task,
            track=track,
            registry=registry,
            contract=contract,
            llm=llm,
            model=model,
        )
    raise ValueError(
        f"配置 {config_id!r} 的 framework={framework!r} 不由本运行器负责"
        "（基线族用 run_baseline；其余由 S4 矩阵级调度处理）"
    )


# ------------------------------------------------------------------ 汇总
def percentile(values: list[float], q: float) -> float:
    """分位数（与基线运行器同口径）。"""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ------------------------------------------------------------------ 主流程
async def run_experiment(
    *,
    config_id: str,
    track: str,
    eval_set: str,
    split: str | None,
    seed: int | None,
    concurrency: int,
    out: str | os.PathLike[str],
    limit: int = 0,
    fresh: bool = False,
    resume: bool = False,
    llm: Any | None = None,
    model: Any | None = None,
    matrix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """跑一次 agent run，返回 ``summary.json`` 的内容。

    Args:
        config_id: 配置 id（``A2`` / ``A3`` / ``LG1`` / ``LG2``）。
        track: 轨（``A`` / ``B``）。
        eval_set / split: 评测集与分片（经 ``_evalset`` 物化，只暴露 agent 可见字段）。
        seed: seed（``None`` 表示不传 seed）。
        concurrency: item 级并发上限。
        out: 产物目录。
        limit: 只跑前 N 条（冒烟）。
        fresh: 清空 ``out`` 重跑。
        resume: 跳过已有**终态分片**的 item。
        llm / model: 注入的假 LLM / 假 chat model（**仅测试用**；生产走真实客户端）。
        matrix: 注入的实验矩阵（测试用；默认读配置文件）。
    """
    blob = matrix if matrix is not None else load_matrix()
    configs = _matrix_configs(blob)
    ablation_ids = {str(x) for x in ((blob.get("ablations") or {}).get("run") or [])}
    known = set(configs) | ablation_ids | set(EXTRA_ABLATION_IDS)
    if config_id not in known:
        raise KeyError(
            f"实验矩阵里没有配置 {config_id!r}；可用：{sorted(configs)}"
            f"（消融：{sorted(ablation_ids)}；本模块新增：{sorted(EXTRA_ABLATION_IDS)}）"
        )
    for required in _MATRIX_REQUIRED_IDS:
        if required not in configs:
            raise KeyError(f"实验矩阵里缺少漂移对照配置 {required!r}")
    framework = matrix_framework(config_id, matrix=blob)
    if framework not in ("miniagent", "langgraph"):
        raise ValueError(
            f"配置 {config_id!r} 的 framework={framework!r} 不由本运行器负责"
        )
    allowed_tracks = matrix_tracks(config_id, matrix=blob)
    if allowed_tracks and str(track).upper() not in [t.upper() for t in allowed_tracks]:
        raise ValueError(
            f"配置 {config_id!r} 不允许轨 {track!r}；允许：{allowed_tracks}"
        )

    # ---- locked 守卫：先读**只读元信息**（拿 task / eval_set 名），再算哈希，
    # 最后才带 guard 去读记录。顺序不能反：没有 config_sha256 就无法放行 locked。
    meta = load_eval_set_meta(eval_set)
    task = str(meta["task"])
    eval_set_name = str(meta["eval_set"])

    out_dir = Path(out)
    contract = load_contract()
    registry = build_registry(task, track, config_id)
    long_term = agent_long_term(config_id)
    backend = build_backend(
        config_id=config_id,
        framework=framework,
        task=task,
        track=track,
        registry=registry,
        contract=contract,
        llm=llm,
        model=model,
        long_term=long_term,
    )

    resolved = agent_resolved_config(
        config_id=config_id,
        framework=framework,
        track=track,
        task=task,
        eval_set=eval_set_name,
        split=split,
        seed=seed,
        contract=contract,
        registry=registry,
        backend=backend,
        long_term=long_term,
    )
    guard = make_guard(
        eval_set=eval_set_name,
        split=split,
        config_sha256=resolved["config_sha256"],
        config_id=config_id,
        track=str(track).upper(),
        framework=framework,
        run_id=out_dir.name,
        actor="miniagent.runners.run_agent",
    )

    raw = load_eval_set(eval_set, split=split, guard=guard)
    if split is not None and raw.get("materialized_split") not in (None, split):
        raise ValueError("评测集分片物化异常")
    items = agent_items(raw)
    if limit:
        items = items[: int(limit)]

    if fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "records").mkdir(parents=True, exist_ok=True)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)

    # ---- trace 写入器（**纯附加产物**：`spans.jsonl` + `content/`）
    # 放在 ``--fresh`` 清目录**之后**：否则刚开的文件会被 rmtree 删掉。
    # 关闭开关（``MINIAGENT_TRACE=0``）时用 NullTraceWriter：不产生任何文件。
    # LangGraph 路径（LG1 / LG2）不接 trace（``src/lgbaseline/**`` 不在本次改动范围）。
    trace: Any = NullTraceWriter("null")
    if framework == "miniagent" and trace_enabled():
        trace = TraceWriter(out_dir, run_id=out_dir.name, tags=("miniagent",))
        backend.attach_trace(trace)

    resolved["n_items"] = len(items)
    resolved["limit"] = int(limit or 0)
    (out_dir / "config.json").write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    todo: list[dict[str, Any]] = []
    for it in items:
        rec_p = out_dir / "records" / f"{it['idx']}.json"
        itm_p = out_dir / "items" / f"{it['idx']}.json"
        if resume and rec_p.exists() and itm_p.exists():
            continue
        todo.append(it)
    print(
        f"[run_agent] 配置 {config_id}（framework={framework}）共 {len(items)} 条，"
        f"待跑 {len(todo)} 条（resume={resume}）"
    )

    sem = asyncio.Semaphore(int(concurrency))
    done = 0
    errors: list[dict[str, Any]] = []
    finished: list[ItemOutcome] = []

    async def one(it: dict[str, Any]) -> None:
        nonlocal done
        async with sem:
            try:
                outcome = await backend.run_item(it, seed=seed, concurrency=int(concurrency))
            except Exception as exc:  # noqa: BLE001 - 失败轮不落分片（P1 踩坑 #3）
                errors.append(
                    {"idx": it.get("idx"), "error": f"{type(exc).__name__}: {exc}"[:300]}
                )
                return
        # 只在**终态**写分片：失败轮不写空分片，续跑才会重跑这一条。
        (out_dir / "records" / f"{it['idx']}.json").write_text(
            json.dumps(outcome.record, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "items" / f"{it['idx']}.json").write_text(
            json.dumps(outcome.meta(), ensure_ascii=False) + "\n", encoding="utf-8"
        )
        finished.append(outcome)
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"[run_agent] 进度 {done}/{len(todo)}")

    started = time.monotonic()
    try:
        await asyncio.gather(*(one(it) for it in todo))
    finally:
        # span 全部落盘 → 关掉文件句柄（``TraceWriter.close`` 只 flush + close，
        # **不写** summary.json：run 的 summary.json 仍由本模块按原样产出）。
        trace.close()
    wall = time.monotonic() - started

    records: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    for it in items:
        rec_p = out_dir / "records" / f"{it['idx']}.json"
        itm_p = out_dir / "items" / f"{it['idx']}.json"
        if not (rec_p.exists() and itm_p.exists()):
            continue
        records.append(json.loads(rec_p.read_text(encoding="utf-8")))
        metas.append(json.loads(itm_p.read_text(encoding="utf-8")))
    records.sort(key=lambda r: r.get("idx", 0))
    metas.sort(key=lambda m: m.get("idx", 0))

    preds: dict[str, list[dict[str, Any]]] = {"task1": [], "task2": []}
    preds[task] = records
    (out_dir / "predictions.json").write_text(
        json.dumps(preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as fh:
        for m in metas:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")

    lat = [float(m["latency_ms"]) for m in metas]
    term: dict[str, int] = {}
    for m in metas:
        term[m["termination"]] = term.get(m["termination"], 0) + 1
    summary = {
        "run_id": out_dir.name,
        "config_sha256": resolved["config_sha256"],
        "config_id": config_id,
        "framework": framework,
        "backend": backend.name,
        "toolset_id": str(backend.toolset_id),
        "track": str(track).upper(),
        "task": task,
        "eval_set": raw["eval_set"],
        "split": split or "all",
        "split_sizes": split_sizes(raw),
        "n_items": len(metas),
        "n_failed_items": len(errors),
        "wall_seconds": round(wall, 2),
        "llm_calls_total": sum(m["llm_calls"] for m in metas),
        "llm_calls_mean": round(sum(m["llm_calls"] for m in metas) / max(len(metas), 1), 3),
        "tool_calls_total": sum(m["tool_calls"] for m in metas),
        "prompt_tokens": sum(m["prompt_tokens"] for m in metas),
        "completion_tokens": sum(m["completion_tokens"] for m in metas),
        "cached_tokens": sum(m["cached_tokens"] for m in metas),
        "cost_usd": round(sum(m["cost_usd"] for m in metas), 6),
        "latency_ms_p50": round(percentile(lat, 0.50), 1),
        "latency_ms_p95": round(percentile(lat, 0.95), 1),
        "retries_total": sum(m["retries"] for m in metas),
        "truncated_calls": sum(m["truncated_calls"] for m in metas),
        "parse_ok_rate": round(sum(1 for m in metas if m["parse_ok"]) / max(len(metas), 1), 4),
        "termination_counts": term,
        "degraded_items": sum(1 for m in metas if m["degraded"]),
        "errors": errors,
        "compliance": (
            COMPLIANCE_NOTES.get(config_id)
            or (
                "主轨合规：开源 Qwen2.5-7B-Instruct（≤10B），无查询时检索，无向量库"
                if str(track).upper() == "A"
                else "副轨：闭源 DeepSeek，不作为竞赛提交"
            )
        ),
        "flagged_ablation": bool(config_id in COMPLIANCE_NOTES),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[run_agent] 完成：{out_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# ------------------------------------------------------------------ CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S4 Agent 运行器（MiniAgent / LG1 / LG2）")
    ap.add_argument("--config", required=True, choices=list(CLI_CONFIG_IDS))
    ap.add_argument("--track", required=True, choices=["A", "B"])
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--split", default=None, help="dev / locked / all；省略表示全量")
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fresh", action="store_true", help="清空 out 目录重跑")
    ap.add_argument("--resume", action="store_true", help="跳过已有终态分片的 item")
    args = ap.parse_args(argv)
    try:
        asyncio.run(
            run_experiment(
                config_id=args.config,
                track=args.track,
                eval_set=args.eval_set,
                split=args.split,
                seed=args.seed,
                concurrency=args.concurrency,
                out=args.out,
                limit=args.limit,
                fresh=args.fresh,
                resume=args.resume,
            )
        )
    except Exception as exc:  # noqa: BLE001 - CLI 失败必须非零退出（禁止吞掉失败）
        print(f"[run_agent] 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
