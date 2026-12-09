"""观测对齐层的离线测试（方案 §7.10 + §8.5）。

锁住四件事：

1. **span 命名与类型**：LLM ``chat {model}``、工具 ``execute_tool {tool}``、
   agent ``invoke_agent {role}``、节点 ``invoke_workflow {node}``；
2. **属性键**用 ``gen_ai.*``，并带 ``miniagent.role`` / ``miniagent.step``；
3. **token / cost 口径**与 MiniAgent 一致：**cached 单列**，不与 prompt_tokens 相加；
4. **内容外置与脱敏**复用 ``miniagent.trace``（``write_content`` + ``redact``），
   凭证不出现在任何落盘文件里。
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from lgbaseline.observability import LGTraceCallbackHandler
from miniagent.trace import TraceWriter, read_spans


def make_handler(tmp_path: Path, **kwargs) -> tuple[LGTraceCallbackHandler, TraceWriter]:
    writer = TraceWriter(tmp_path / "run", "r_obs", tags=("p2", "trackA"))
    handler = LGTraceCallbackHandler(
        trace=writer,
        role=kwargs.pop("role", "solver_words"),
        provider=kwargs.pop("provider", "vllm"),
        model_name=kwargs.pop("model_name", "qwen2.5-7b"),
    )
    return handler, writer


def spans_of(tmp_path: Path) -> list[dict]:
    spans, skipped = read_spans(tmp_path / "run" / "spans.jsonl")
    assert skipped == 0
    return spans


# ------------------------------------------------------------------ 命名与类型
def test_llm_span_uses_chat_model_name_and_genai_attributes(tmp_path: Path) -> None:
    handler, writer = make_handler(tmp_path)
    handler.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[{"role": "user", "content": "你好"}]],
        run_id="r1",
        parent_run_id=None,
    )
    handler.on_llm_end(
        type(
            "R",
            (),
            {
                "generations": [
                    [
                        type(
                            "G",
                            (),
                            {
                                "message": AIMessage(
                                    content="答案",
                                    usage_metadata={
                                        "input_tokens": 30,
                                        "output_tokens": 7,
                                        "total_tokens": 37,
                                        "input_token_details": {"cache_read": 5},
                                    },
                                )
                            },
                        )()
                    ]
                ]
            },
        )(),
        run_id="r1",
    )
    writer.close()

    spans = spans_of(tmp_path)
    assert len(spans) == 1
    span = spans[0]
    assert span["type"] == "llm"
    assert span["name"] == "chat qwen2.5-7b"
    attrs = span["attributes"]
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.provider.name"] == "vllm"
    assert attrs["gen_ai.request.model"] == "qwen2.5-7b"
    assert attrs["miniagent.role"] == "solver_words"
    assert attrs["miniagent.step"] == 1


def test_cached_tokens_are_listed_separately(tmp_path: Path) -> None:
    """cached 单列，不与 prompt_tokens 相加（与 MiniAgent 同口径）。"""
    handler, writer = make_handler(tmp_path)
    handler.on_chat_model_start(
        {"name": "ChatOpenAI"}, [[{"role": "user", "content": "x"}]], run_id="r1"
    )
    handler.on_llm_end(
        _llm_result(input_tokens=100, output_tokens=20, cache_read=40), run_id="r1"
    )
    writer.close()

    span = spans_of(tmp_path)[0]
    assert span["tokens"] == {"prompt": 100, "completion": 20, "cached": 40, "total": 120}
    assert span["attributes"]["gen_ai.usage.input_tokens"] == 100
    assert span["attributes"]["gen_ai.usage.output_tokens"] == 20
    assert span["attributes"]["gen_ai.usage.cache_read.input_tokens"] == 40
    assert handler.prompt_tokens == 100
    assert handler.completion_tokens == 20
    assert handler.cached_tokens == 40


def test_tool_span_uses_execute_tool_name(tmp_path: Path) -> None:
    handler, writer = make_handler(tmp_path)
    handler.on_tool_start(
        {"name": "poem_structure"}, '{"content": "x"}', run_id="t1"
    )
    handler.on_tool_end(
        ToolMessage(content="clauses: 1", name="poem_structure", tool_call_id="c1"),
        run_id="t1",
    )
    writer.close()

    span = spans_of(tmp_path)[0]
    assert span["type"] == "tool"
    assert span["name"] == "execute_tool poem_structure"
    assert span["attributes"]["gen_ai.tool.name"] == "poem_structure"
    assert handler.tool_calls == 1


def test_agent_and_node_spans(tmp_path: Path) -> None:
    """根链 → ``invoke_agent {role}``；带 langgraph_node 的链 → ``invoke_workflow {node}``。"""
    handler, writer = make_handler(tmp_path)
    handler.on_chain_start(None, {}, run_id="root", parent_run_id=None,
                           metadata={"ls_integration": "langchain_create_agent"})
    handler.on_chain_start(None, {}, run_id="n1", parent_run_id="root",
                           metadata={"langgraph_node": "model", "langgraph_step": 1})
    handler.on_chat_model_start(
        {"name": "ChatOpenAI"}, [[{"role": "user", "content": "x"}]],
        run_id="llm1", parent_run_id="n1",
    )
    handler.on_llm_end(_llm_result(), run_id="llm1")
    handler.on_chain_end({}, run_id="n1")
    handler.on_chain_end({}, run_id="root")
    writer.close()

    spans = spans_of(tmp_path)
    by_type = {s["type"]: s for s in spans}
    assert by_type["agent"]["name"] == "invoke_agent solver_words"
    assert by_type["node"]["name"] == "invoke_workflow model"
    assert by_type["node"]["attributes"]["miniagent.node"] == "model"
    # 父子关系由 run_id / parent_run_id 还原
    assert by_type["node"]["parent_span_id"] == by_type["agent"]["span_id"]
    assert by_type["llm"]["parent_span_id"] == by_type["node"]["span_id"]


# ------------------------------------------------------------------ 外置与脱敏
def test_content_is_externally_stored_and_redacted(tmp_path: Path) -> None:
    """全文写 content sidecar（已脱敏），span 只留引用 + 预览；凭证不出现在落盘文件里。"""
    handler, writer = make_handler(tmp_path)
    secret = "sk-abcdefghijklmnop1234567890"
    handler.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[{"role": "user", "content": f"用这个 key：{secret}"}]],
        run_id="r1",
    )
    handler.on_llm_end(
        _llm_result(output="收到 password=hunter2 请保存"), run_id="r1"
    )
    writer.close()

    span = spans_of(tmp_path)[0]
    assert span["input_ref"].startswith("content/")
    assert (tmp_path / "run" / span["input_ref"]).exists()
    assert span["output_ref"].startswith("content/")
    assert (tmp_path / "run" / span["output_ref"]).exists()
    assert secret not in span["input_preview"]
    assert "REDACTED" in span["input_preview"]

    for path in (tmp_path / "run").rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert secret not in text
            assert "hunter2" not in text


def test_preview_is_truncated_to_300_chars(tmp_path: Path) -> None:
    handler, writer = make_handler(tmp_path)
    handler.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[{"role": "user", "content": "x" * 1000}]],
        run_id="r1",
    )
    handler.on_llm_end(_llm_result(), run_id="r1")
    writer.close()

    span = spans_of(tmp_path)[0]
    assert len(span["input_preview"]) <= 301  # 300 字 + 省略号


# ------------------------------------------------------------------ 辅助
def _llm_result(input_tokens: int = 0, output_tokens: int = 0, cache_read: int = 0, output: str = ""):
    message = AIMessage(
        content=output,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_token_details": {"cache_read": cache_read},
        },
    )
    return type(
        "R",
        (),
        {"generations": [[ChatGeneration(message=message)]]},
    )()
