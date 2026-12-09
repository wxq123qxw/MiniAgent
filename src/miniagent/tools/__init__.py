"""``miniagent.tools``：工具注册表与内置工具（方案 §7.4 / §7.5）。

模块划分：

- ``registry.py``：``ToolRegistry``（注册 / 权限 / 超时 / 去重 / 并发 / observation 渲染）
  与**固定的**错误回灌模板；
- ``schema.py``：两套 schema 的构造与清洗（``to_strict_schema``）、归一化器、指纹；
- ``context.py``：``ToolContext``（预算 / 角色 / 草稿本 / 指纹计数 / 沙箱）；
- ``builtin/``：内置工具实现（纯规则 + 确定性校验 + 少量 flagged 消融工具）。

依赖方向（§7.1）：``tools`` 只依赖 ``miniagent.types``（P1 的校验器按文件位置**安全加载**
``vendor/p1/src/common.py``，**不经过** ``miniagent.eval`` —— harness 契约的
``gold_import_guard`` 要求 agent 侧 import 图里不出现 ``miniagent.eval``），
**不依赖** ``agents/``。
"""
from __future__ import annotations

from .builtin import register_builtin_tools
from .context import ToolContext
from .registry import (
    ERROR_TEMPLATES,
    OBSERVATION_LIMIT,
    PERMISSIONS,
    SIDE_EFFECTS,
    RegisteredTool,
    ToolRegistry,
    load_toolset,
    render_observation,
)
from .schema import (
    LLM_DESCRIPTION_LIMIT,
    UNSUPPORTED_STRICT_KEYWORDS,
    canonical_json,
    fingerprint,
    normalize_key_value_pairs,
    to_strict_schema,
)

__all__ = [
    "ToolRegistry",
    "RegisteredTool",
    "ToolContext",
    "ERROR_TEMPLATES",
    "OBSERVATION_LIMIT",
    "LLM_DESCRIPTION_LIMIT",
    "PERMISSIONS",
    "SIDE_EFFECTS",
    "UNSUPPORTED_STRICT_KEYWORDS",
    "canonical_json",
    "fingerprint",
    "normalize_key_value_pairs",
    "to_strict_schema",
    "load_toolset",
    "render_observation",
    "register_builtin_tools",
]
