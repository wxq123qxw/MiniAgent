"""S1 的 ``agents/`` 分片：单角色 ReAct 运行时（方案 §7.6）与角色规格（§7.8）。

分片边界（并行开发，互不等待）：

- ``agents/loop.py``：:class:`AgentLoop` + 消息不变量断言 + 段内校验规则；
- ``agents/roles.py``：:class:`RoleSpec` / :class:`TaskSpec` + toolset/prompt 加载。

本分片**不 import** ``miniagent.tools``（并行分片）与 ``miniagent.eval``
（harness 契约的 ``gold_import_guard``），只对着
:mod:`miniagent.interfaces` 里的 Protocol 编程。
"""

from __future__ import annotations

from miniagent.agents.loop import (
    AgentLoop,
    ContextManagerProtocol,
    LoopToolContext,
    MemoryProtocol,
    MessageInvariantError,
    NullContextManager,
    NullMemory,
    NullTraceWriter,
    assert_message_invariants,
    canonical_tools_bytes,
    extract_json_object,
    validate_record,
)
from miniagent.agents.roles import (
    DEFAULT_MAX_LLM_CALLS,
    DEFAULT_MAX_VALIDATOR_RETRIES,
    RoleSpec,
    TaskSpec,
    load_role_prompt,
    load_role_spec,
    load_toolset,
    role_tools,
)

__all__ = [
    "AgentLoop",
    "ContextManagerProtocol",
    "LoopToolContext",
    "MemoryProtocol",
    "MessageInvariantError",
    "NullContextManager",
    "NullMemory",
    "NullTraceWriter",
    "assert_message_invariants",
    "canonical_tools_bytes",
    "extract_json_object",
    "validate_record",
    "DEFAULT_MAX_LLM_CALLS",
    "DEFAULT_MAX_VALIDATOR_RETRIES",
    "RoleSpec",
    "TaskSpec",
    "load_role_prompt",
    "load_role_spec",
    "load_toolset",
    "role_tools",
]
