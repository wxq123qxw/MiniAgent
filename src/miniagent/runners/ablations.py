"""参数/开关型消融臂的**接线表**（纯函数，离线可断言）。

为什么单独一个模块：所有消融臂的差异都集中在一张**表**里，「某个臂到底改了什么」
可以在单测里直接断言（不用真跑一次），而且**既有配置的行为不会因为新增臂而漂移**。

三张表（互相独立，避免「一个臂顺手改了另一层」）

- :data:`LLM_OVERRIDES` —— **LLM 调用层**参数（thinking / reasoning_effort / 模型名）；
- :data:`SAMPLING_OVERRIDES` —— **采样口径**（temperature / seed），进 ``config_sha256``；
- :data:`TOPOLOGY_OVERRIDES` —— **Agent 拓扑开关**（verifier / 重试 / 预算 /
  上下文压缩 / notes 注入 / 工具错误回灌 / tool_choice）。

**既有配置的哈希不得因此变化**：``extra["ablation"]`` 只给**本模块登记的新臂**用，
既有臂（``ABL_THINKING_HIGH`` / ``ABL_FLASH``）的 LLM 层差异**逐字保持不变**，
且既有臂（``ABL_NO_VERIFIER`` 等）根本不写 ``extra["ablation"]``。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ABLATION_BASE",
    "EXTRA_ABLATION_IDS",
    "LLM_OVERRIDES",
    "NEW_CAPABILITY_ABLATION_IDS",
    "SAMPLING_OVERRIDES",
    "TOOLSET_OVERRIDES",
    "TOPOLOGY_OVERRIDES",
    "TRACK_ONLY_OVERRIDES",
    "ablation_llm_overrides",
    "ablation_overrides",
    "ablation_role_models",
    "ablation_sampling_overrides",
    "ablation_toolset_id",
    "ablation_topology_overrides",
    "is_extra_ablation",
]

#: 所有消融臂的 base 拓扑（``configs/experiment_matrix.yaml`` 的 ``ablations.base``）。
ABLATION_BASE = "A2"

#: DeepSeek 的 ``reasoning_effort`` 档位。
#:
#: ``max`` 的取值依据：2026-12-10 用**最小请求**（``max_tokens=16``）直接探测
#: ``https://api.deepseek.com/chat/completions``，``low`` / ``high`` / ``max`` 三档
#: **均返回 200**（``deepseek-v4-pro``）。服务端是否按档位分配不同算力**无法从
#: 响应里观测**，因此 ``ABL_THINKING_MAX`` 与 ``ABL_THINKING_HIGH`` 的差异只能
#: 归因到「请求里带的档位不同」，这一点必须在报告里如实标注。
THINKING_EFFORT_LOW = "low"
THINKING_EFFORT_HIGH = "high"
THINKING_EFFORT_MAX = "max"

#: ``ABL_FLASH`` 用的模型名（``configs/tracks.yaml`` 的 B 轨 ``model_default`` 之外那一个）。
FLASH_MODEL = "deepseek-flash"

#: **LLM 调用层**差异（只改请求参数，不碰拓扑）。
LLM_OVERRIDES: dict[str, dict[str, Any]] = {
    # ---- 既有臂（逐字保持不变）----
    "ABL_THINKING_HIGH": {"thinking": True, "reasoning_effort": THINKING_EFFORT_HIGH},
    "ABL_FLASH": {"model": FLASH_MODEL},
    # ---- 新臂 ----
    "ABL_THINKING_LOW": {"thinking": True, "reasoning_effort": THINKING_EFFORT_LOW},
    "ABL_THINKING_MAX": {"thinking": True, "reasoning_effort": THINKING_EFFORT_MAX},
    # ---- 阶段 3b：按**角色**换模型（路由/规划类角色用小模型）----
    # ``role_models`` 的键是角色名（``planner`` / ``verifier``），值是模型名。
    "ABL_LLM_ROUTER": {"role_models": {"planner": FLASH_MODEL}},
    "ABL_LLM_VERIFIER": {"role_models": {"verifier": FLASH_MODEL}},
}

#: **角色 → 模型**的映射（阶段 3b 的两个 LLM 角色臂）由
#: :data:`LLM_OVERRIDES` 里的 ``role_models`` 键承载（唯一真源，不另设一张表）。

#: **采样口径**差异（进 ``config_sha256`` 的 ``sampling`` 键）。
SAMPLING_OVERRIDES: dict[str, dict[str, Any]] = {
    # 既有臂没有采样差异（``ABL_THINKING_*`` 只改调用层参数）。
    "ABL_TEMP_0": {"temperature": 0.0},
    "ABL_SEED_FIXED_OFF": {"seed": None},
}

#: **Agent 拓扑**差异（Supervisor / AgentLoop / ContextManager 的开关）。
TOPOLOGY_OVERRIDES: dict[str, dict[str, Any]] = {
    # ---- 既有臂（取值与改动前逐字一致）----
    "ABL_NO_VERIFIER": {"enable_verifier": False},
    "ABL_NO_RETRY": {"max_section_retries": 0},
    "ABL_TOOL_CHOICE_AUTO_FINAL": {"force_convergence": False},
    "ABL_MAX_CALLS_6": {"max_llm_calls": 6},
    # ---- 新臂 ----
    "ABL_MAX_CALLS_20": {"max_llm_calls": 20},
    # 关掉「工具错误结果回灌给模型」：工具失败时只给固定占位文案，不带错误详情。
    "ABL_NO_TOOL_ERROR_FEEDBACK": {"feed_tool_errors": False},
    # 关掉上下文压缩：ContextManager 不裁轮、不摘要、不截断工具结果、不做 token 预检。
    "ABL_NO_CONTEXT_COMPRESSION": {"enable_context_compression": False},
    # 关掉 notes / 经验规则注入：不再注入长期规则块，也不再把上一轮历史写回上下文。
    "ABL_NO_NOTES": {"enable_notes": False},
    # 强制 tool_choice=required（预算只剩 1 次调用时的具名 submit_answer 优先）。
    "ABL_TOOL_CHOICE_REQUIRED": {"require_tool_call": True, "tool_choice_default": "required"},
    # ---- 阶段 3b：需要新能力的 7 个臂 ----
    # strict schema 形态：tools 数组用 strict 版 + 走 DeepSeek 的 beta base_url。
    "ABL_STRICT_TOOLS": {"strict_tools": True},
    # 规划/路由角色改用 LLM（默认是确定性代码）。
    "ABL_LLM_ROUTER": {"use_llm_router": True},
    # 校验角色追加 LLM 自检（默认是确定性代码）。
    "ABL_LLM_VERIFIER": {"use_llm_verifier": True},
}

#: **toolset 覆盖**：某些臂需要**自己的**工具集文件（新增工具只对对应臂可见）。
#:
#: 为什么必须是新文件：``configs/toolsets/task1_trackB.json`` 等既有文件**一个字节都不能改**
#: —— 已跑的 18 个 B 轨 run 的 ``config_sha256`` 依赖它们，改了就没法复现。
#: 新臂因此各带一份 ``task1_trackB_abl_*.json``（角色→工具映射与 base 同构，
#: 只多出该臂自己的那个工具），并在 ``configs/harness_contract.json`` 里登记。
TOOLSET_OVERRIDES: dict[str, str] = {
    "ABL_STRICT_TOOLS": "task1_trackB_abl_strict",
    "ABL_RETRIEVAL_ON": "task1_trackB_abl_retrieval",
    "ABL_LEXICON_LOOKUP": "task1_trackB_abl_lexicon",
    "ABL_ALLUSION_HINTS_TOOL": "task1_trackB_abl_allusion",
    "ABL_EXPERIENCE_MEMORY": "task1_trackB_abl_memory",
}

#: 阶段 3b 的 7 个臂**只在副轨 B 跑**。
#:
#: - ``ABL_STRICT_TOOLS``：strict 形态只有副轨后端支持（``tracks.yaml`` 的
#:   ``supports_strict_tools``），主轨 vLLM 不支持；
#: - ``ABL_RETRIEVAL_ON`` / ``ABL_EXPERIENCE_MEMORY``：主轨明令禁止查询时检索 / 向量库；
#: - ``ABL_LLM_ROUTER`` / ``ABL_LLM_VERIFIER``：要用 ``deepseek-flash``（副轨专有模型）；
#: - ``ABL_LEXICON_LOOKUP`` / ``ABL_ALLUSION_HINTS_TOOL``：flagged 消融，只在副轨做对照。
TRACK_ONLY_OVERRIDES: dict[str, list[str]] = {
    "ABL_STRICT_TOOLS": ["B"],
    "ABL_LLM_ROUTER": ["B"],
    "ABL_LLM_VERIFIER": ["B"],
    "ABL_RETRIEVAL_ON": ["B"],
    "ABL_LEXICON_LOOKUP": ["B"],
    "ABL_ALLUSION_HINTS_TOOL": ["B"],
    "ABL_EXPERIENCE_MEMORY": ["B"],
}

#: 阶段 3b 新增的 7 个「**需要新能力**」的消融臂（方案 §9.2 的消融定义）。
#:
#: - ``ABL_STRICT_TOOLS`` —— strict schema 形态（``configs/schemas/*.strict.json``
#:   + ``tracks.yaml`` 的 ``strict_base_url``）；
#: - ``ABL_LLM_ROUTER`` —— 规划/路由角色改用小模型 ``deepseek-flash``；
#: - ``ABL_LLM_VERIFIER`` —— 校验角色改用 ``deepseek-flash``；
#: - ``ABL_RETRIEVAL_ON`` —— 接入检索工具（**副轨专属**，违反禁止 RAG，不作为竞赛提交）；
#: - ``ABL_LEXICON_LOOKUP`` —— 词表查询工具（**不暴露候选情感标签池**）；
#: - ``ABL_ALLUSION_HINTS_TOOL`` —— 典故提示工具（静态触发词表，只给类别、不给释义）；
#: - ``ABL_EXPERIENCE_MEMORY`` —— 向量记忆（**副轨专属**；本机无 embedding 服务，
#:   用不依赖模型的 hashing 向量近似）。
NEW_CAPABILITY_ABLATION_IDS: tuple[str, ...] = (
    "ABL_STRICT_TOOLS",
    "ABL_LLM_ROUTER",
    "ABL_LLM_VERIFIER",
    "ABL_RETRIEVAL_ON",
    "ABL_LEXICON_LOOKUP",
    "ABL_ALLUSION_HINTS_TOOL",
    "ABL_EXPERIENCE_MEMORY",
)

#: 本模块**新增登记**的消融臂（矩阵 ``configs/experiment_matrix.yaml`` 冻结在
#: ``ablations.not_run`` 段，未随本次改动更新；此处显式登记，运行时按 base=A2 处理）。
EXTRA_ABLATION_IDS: tuple[str, ...] = (
    "ABL_NO_TOOL_ERROR_FEEDBACK",
    "ABL_NO_CONTEXT_COMPRESSION",
    "ABL_NO_NOTES",
    "ABL_TOOL_CHOICE_REQUIRED",
    "ABL_MAX_CALLS_20",
    "ABL_THINKING_LOW",
    "ABL_THINKING_MAX",
    "ABL_TEMP_0",
    "ABL_SEED_FIXED_OFF",
) + NEW_CAPABILITY_ABLATION_IDS


def is_extra_ablation(config_id: str) -> bool:
    """该 id 是否是本模块新增登记的消融臂。"""
    return str(config_id) in EXTRA_ABLATION_IDS


def ablation_llm_overrides(config_id: str) -> dict[str, Any]:
    """该消融臂对 **LLM 调用层** 的实际差异（**纯函数**，可离线断言）。

    - ``ABL_THINKING_HIGH`` / ``ABL_THINKING_LOW`` / ``ABL_THINKING_MAX`` → 打开 thinking
      （``reasoning_effort`` 分别取 ``high`` / ``low`` / ``max``）；
    - ``ABL_FLASH`` → 换模型（``deepseek-flash``）；
    - 其余配置 → 空字典（**不改变任何既有行为**）。
    """
    return dict(LLM_OVERRIDES.get(str(config_id), {}))


def ablation_sampling_overrides(config_id: str) -> dict[str, Any]:
    """该消融臂对 **采样口径** 的差异（进 ``config_sha256`` 的 ``sampling`` 键）。"""
    return dict(SAMPLING_OVERRIDES.get(str(config_id), {}))


def ablation_topology_overrides(config_id: str) -> dict[str, Any]:
    """该消融臂对 **Agent 拓扑** 的差异（Supervisor / AgentLoop / ContextManager 开关）。"""
    return dict(TOPOLOGY_OVERRIDES.get(str(config_id), {}))


def ablation_toolset_id(config_id: str) -> str | None:
    """该消融臂**专属**的 toolset id；``None`` 表示沿用 ``{task}_track{track}``。

    只有需要**新增工具**的臂才有专属 toolset（``TOOLSET_OVERRIDES``）；其余臂
    （如两个 LLM 角色臂、strict 臂之外的纯参数臂）沿用 base 的工具集，
    因此 ``config_sha256`` 的差异只来自 ``extra["ablation"]``。
    """
    value = TOOLSET_OVERRIDES.get(str(config_id))
    return str(value) if value else None


def ablation_role_models(config_id: str) -> dict[str, str]:
    """该消融臂的**角色 → 模型**映射（``role_models``；空表示不改）。"""
    overrides = LLM_OVERRIDES.get(str(config_id), {})
    raw = overrides.get("role_models") or {}
    return {str(k): str(v) for k, v in raw.items()}


def ablation_overrides(config_id: str) -> dict[str, Any]:
    """该消融臂的**全部**差异（LLM 层 + 采样层 + 拓扑层，扁平合并）。

    只用于**新臂**的 ``extra["ablation"]``；既有臂的 ``extra`` 必须逐键不变
    （否则 ``config_sha256`` 漂移，``scripts/freeze_configs.py --check`` 会失配）。
    """
    out: dict[str, Any] = {}
    out.update(ablation_topology_overrides(config_id))
    out.update(ablation_sampling_overrides(config_id))
    out.update(ablation_llm_overrides(config_id))
    toolset_id = ablation_toolset_id(config_id)
    if toolset_id:
        # 专属 toolset 的臂：把 toolset id 也记进 ``ablation``（便于复现时定位文件）。
        out["toolset_id"] = toolset_id
    return out
