"""S1/S2 的 ``agents/`` 分片：单角色 ReAct 运行时（§7.6）、角色规格（§7.8）与编排（§7.8）。

依赖方向（方案 §7.1：``agents/`` 依赖以上全部，禁止反向依赖）：

- ``agents/loop.py`` 只对着 :mod:`miniagent.interfaces` 的 Protocol 编程，**不** import
  ``miniagent.tools``（S1 并行分片时的边界，保留）；
- ``agents/supervisor.py`` 作为编排层**可以** import ``miniagent.tools``（verifier 节点要调
  ``validate_task1_output`` / ``validate_task2_output``）、``miniagent.memory``、``miniagent.graph``；
- 本包**任何模块都不得** import ``miniagent.eval``（harness 契约的 ``gold_import_guard``）。
"""

from __future__ import annotations

from miniagent.agents.budget import BudgetGuard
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
from miniagent.agents.supervisor import (
    TASK1_ROLES,
    TASK2_ROLES,
    SectionResult,
    Supervisor,
    SupervisorResult,
)

__all__ = [
    "AgentLoop",
    "BudgetGuard",
    "ContextManagerProtocol",
    "LoopToolContext",
    "MemoryProtocol",
    "MessageInvariantError",
    "NullContextManager",
    "NullMemory",
    "NullTraceWriter",
    "SectionResult",
    "Supervisor",
    "SupervisorResult",
    "TASK1_ROLES",
    "TASK2_ROLES",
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
