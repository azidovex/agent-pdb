"""Tests for the optional LangGraph callback adapter (issue #10)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from agent_pdb.adapters.langgraph import LangGraphCallbackAdapter, langgraph_callback
from agent_pdb.models import StepKind, TokenUsage
from agent_pdb.recorder import AgentSession


def test_langgraph_callback_records_chat_model_step_with_tokens(tmp_path: Path) -> None:
    """A chat-model start/end pair becomes one LLM step with token usage."""
    run_id = uuid4()
    response = SimpleNamespace(
        llm_output={
            "token_usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        },
        generations=[],
    )

    with AgentSession(name="adapter-chat", db_path=tmp_path / "adapter.sqlite") as session:
        adapter = langgraph_callback()
        adapter.on_chat_model_start(
            {"name": "fake-chat-model"},
            [{"role": "user", "content": "hi"}],
            run_id=run_id,
        )
        adapter.on_llm_end(response, run_id=run_id)

    assert len(session.steps) == 1
    step = session.steps[0]
    assert step.kind == StepKind.LLM
    assert step.name == "fake-chat-model"
    assert step.input_data == [{"role": "user", "content": "hi"}]
    assert step.tokens == TokenUsage(
        prompt_tokens=11, completion_tokens=7, total_tokens=18, cost_usd=0.0
    )
    assert step.duration_ms >= 0


def test_langgraph_callback_records_tool_steps_and_tool_errors(tmp_path: Path) -> None:
    """Tool start/end and start/error pairs become TOOL steps."""
    ok_run = uuid4()
    bad_run = uuid4()

    with AgentSession(name="adapter-tools", db_path=tmp_path / "adapter.sqlite") as session:
        adapter = LangGraphCallbackAdapter()
        adapter.on_tool_start({"name": "search_web"}, "agent-pdb", run_id=ok_run)
        adapter.on_tool_end("results", run_id=ok_run)
        adapter.on_tool_start({"name": "search_web"}, "bad input", run_id=bad_run)
        adapter.on_tool_error(ValueError("boom"), run_id=bad_run)

    assert [step.kind for step in session.steps] == [StepKind.TOOL, StepKind.TOOL]
    assert session.steps[0].name == "search_web"
    assert session.steps[0].output_data == "results"
    assert session.steps[1].error == "boom"
    assert session.steps[1].error_type == "ValueError"


def test_langgraph_callback_records_chain_node_steps(tmp_path: Path) -> None:
    """on_chain_* hooks become AGENT steps, and record_chains=False opts out."""
    with AgentSession(name="adapter-chains", db_path=tmp_path / "adapter.sqlite") as session:
        adapter = LangGraphCallbackAdapter()
        chain_run = uuid4()
        adapter.on_chain_start({"name": "summarise_node"}, {"q": "x"}, run_id=chain_run)
        adapter.on_chain_end({"answer": "y"}, run_id=chain_run)

    assert len(session.steps) == 1
    assert session.steps[0].kind == StepKind.AGENT
    assert session.steps[0].name == "summarise_node"

    with AgentSession(name="adapter-no-chains", db_path=tmp_path / "adapter2.sqlite") as session:
        quiet = LangGraphCallbackAdapter(record_chains=False)
        quiet.on_chain_start({"name": "node"}, {}, run_id=uuid4())
        quiet.on_chain_end({}, run_id=uuid4())

    assert session.steps == []


def test_langgraph_callback_records_llm_errors_and_uses_explicit_session(tmp_path: Path) -> None:
    """An LLM error is recorded as an LLM step with error details."""
    session = AgentSession(name="adapter-explicit", db_path=tmp_path / "adapter.sqlite")
    with session:
        adapter = LangGraphCallbackAdapter(session)
        llm_run = uuid4()
        adapter.on_llm_start({"name": "gpt-test"}, ["prompt"], run_id=llm_run)
        adapter.on_llm_error(RuntimeError("timeout"), run_id=llm_run)

    assert len(session.steps) == 1
    assert session.steps[0].kind == StepKind.LLM
    assert session.steps[0].name == "gpt-test"
    assert session.steps[0].error_type == "RuntimeError"


def test_langgraph_callback_is_a_noop_without_an_active_session() -> None:
    """Callbacks outside an AgentSession must not raise."""
    adapter = LangGraphCallbackAdapter()
    adapter.on_llm_start({"name": "m"}, ["p"], run_id=uuid4())
    adapter.on_llm_end(SimpleNamespace(llm_output={}, generations=[]), run_id=uuid4())
    adapter.on_tool_start({"name": "t"}, "in", run_id=uuid4())
    adapter.on_tool_end("out", run_id=uuid4())


def test_langgraph_adapter_uses_usage_metadata_and_imports_no_framework(tmp_path: Path) -> None:
    """Uses generation usage_metadata as a fallback and never imports langchain."""
    assert "langchain_core" not in sys.modules
    message: Any = SimpleNamespace(usage_metadata={"input_tokens": 3, "output_tokens": 2})
    generation: Any = SimpleNamespace(message=message)
    response: Any = SimpleNamespace(llm_output=None, generations=[[generation]])

    with AgentSession(name="adapter-usage-metadata", db_path=tmp_path / "m.sqlite") as session:
        adapter = LangGraphCallbackAdapter()
        llm_run = uuid4()
        adapter.on_llm_start({"name": "chat"}, ["hi"], run_id=llm_run)
        adapter.on_llm_end(response, run_id=llm_run)

    assert session.steps[0].tokens == TokenUsage(
        prompt_tokens=3, completion_tokens=2, total_tokens=5
    )
    assert "langchain_core" not in sys.modules
