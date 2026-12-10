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
    "SAMPLING_OVERRIDES",
    "TOPOLOGY_OVERRIDES",
    "ablation_llm_overrides",
    "ablation_overrides",
    "ablation_sampling_overrides",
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
}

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
}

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
)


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


def ablation_overrides(config_id: str) -> dict[str, Any]:
    """该消融臂的**全部**差异（LLM 层 + 采样层 + 拓扑层，扁平合并）。

    只用于**新臂**的 ``extra["ablation"]``；既有臂的 ``extra`` 必须逐键不变
    （否则 ``config_sha256`` 漂移，``scripts/freeze_configs.py --check`` 会失配）。
    """
    out: dict[str, Any] = {}
    out.update(ablation_topology_overrides(config_id))
    out.update(ablation_sampling_overrides(config_id))
    out.update(ablation_llm_overrides(config_id))
    return out
