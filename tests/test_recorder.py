"""Unit and async tests for agent_pdb.recorder."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_pdb.models import RunStatus, StepKind, TokenUsage
from agent_pdb.recorder import (
    AgentSession,
    extract_token_usage,
    get_current_session,
    ollama_chat,
    trace_agent,
    trace_llm,
    trace_tool,
    wrap_anthropic_client,
    wrap_gemini_client,
    wrap_openai_client,
)
from agent_pdb.store import TraceStore


def test_sync_session_decorators_snapshots_and_tokens(tmp_path: Path) -> None:
    """Sync AgentSession captures @trace_llm, @trace_tool, snapshot(), and token usage."""
    db_path = tmp_path / "rec.sqlite"

    @trace_llm(model="gpt-4o-mini")
    def call_llm(prompt: str) -> dict[str, Any]:
        return {
            "content": f"Plan for {prompt}",
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 25,
                "cost_usd": 0.001,
            },
        }

    @trace_tool(name="custom_lookup")
    def lookup(item_id: int) -> dict[str, Any]:
        return {"id": item_id, "tags": {"fast", "verified"}}

    # Outside a session, decorators are transparent pass-throughs
    assert get_current_session() is None
    assert lookup(7)["id"] == 7

    with AgentSession(name="order-agent", db_path=db_path, tags=["sync"]) as sess:
        assert get_current_session() is sess
        resp = call_llm("order #42")
        sess.snapshot({"plan": resp["content"], "raw_bytes": b"abc"}, name="after_plan")
        res = lookup(42)
        assert res["id"] == 42
        assert len(sess.steps) == 3

    assert get_current_session() is None
    assert sess.run.status == RunStatus.COMPLETED
    assert sess.run.total_steps == 3
    assert sess.run.total_tokens == 75
    assert sess.run.total_cost_usd == pytest.approx(0.001)

    with TraceStore(db_path) as store:
        loaded = store.get_run(sess.run_id)
        assert [s.kind for s in loaded.steps] == [StepKind.LLM, StepKind.STATE, StepKind.TOOL]
        assert loaded.steps[0].metadata["model"] == "gpt-4o-mini"
        assert loaded.steps[2].name == "custom_lookup"
        # Non-JSON set was safely serialized
        assert loaded.steps[2].output_data == {"id": 42, "tags": ["fast", "verified"]}


def test_session_unentered_properties_raise() -> None:
    """Accessing .store or .run before entering AgentSession raises RuntimeError."""
    sess = AgentSession(name="not-started")
    with pytest.raises(RuntimeError):
        _ = sess.store
    with pytest.raises(RuntimeError):
        _ = sess.run
    assert sess.replay_context is None


def test_session_captures_exceptions_and_marks_failed(tmp_path: Path) -> None:
    """Unhandled exceptions in traced functions record step error and mark run FAILED."""
    db_path = tmp_path / "fail.sqlite"

    @trace_tool
    def explode(x: int) -> int:
        raise ValueError(f"cannot process {x}")

    with (
        TraceStore(db_path) as store,
        pytest.raises(ValueError, match="cannot process 9"),
        AgentSession(name="failing-agent", store=store) as sess,
    ):
        explode(9)

    with TraceStore(db_path) as store:
        loaded = store.get_run(sess.run_id)
        assert loaded.status == RunStatus.FAILED
        assert "ValueError" in (loaded.error or "")
        assert len(loaded.steps) == 1
        assert loaded.steps[0].error == "cannot process 9"
        assert loaded.steps[0].error_type == "ValueError"


def test_async_session_and_contextvar_isolation(tmp_path: Path) -> None:
    """Concurrent async AgentSessions are strictly isolated via contextvars."""
    db_path = tmp_path / "async.sqlite"

    @trace_llm
    async def async_llm(label: str) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        return {"text": label, "usage": {"input_tokens": 10, "output_tokens": 5}}

    @trace_tool
    async def async_tool(label: str) -> str:
        await asyncio.sleep(0.01)
        return f"done:{label}"

    @trace_tool
    async def async_fail() -> str:
        await asyncio.sleep(0.005)
        raise RuntimeError("async boom")

    async def run_one(store: TraceStore, label: str) -> str:
        async with AgentSession(name=f"agent-{label}", store=store) as sess:
            await async_llm(label)
            await async_tool(label)
            return sess.run_id

    async def main() -> tuple[str, str]:
        # Pass-through outside session
        assert await async_tool("outside") == "done:outside"

        with TraceStore(db_path) as store:
            r1, r2 = await asyncio.gather(run_one(store, "A"), run_one(store, "B"))

            # Async failure capture
            with pytest.raises(RuntimeError, match="async boom"):
                async with AgentSession(name="async-fail", store=store) as fail_sess:
                    await async_fail()
            failed = store.get_run(fail_sess.run_id)
            assert failed.status == RunStatus.FAILED
            assert failed.steps[0].error_type == "RuntimeError"

            return r1, r2

    run_a_id, run_b_id = asyncio.run(main())
    with TraceStore(db_path) as store:
        run_a = store.get_run(run_a_id)
        run_b = store.get_run(run_b_id)
        assert len(run_a.steps) == 2
        assert len(run_b.steps) == 2
        assert run_a.steps[0].input_data == {"label": "A"}
        assert run_b.steps[0].input_data == {"label": "B"}
        assert run_a.total_tokens == 15
        assert run_b.total_tokens == 15


def test_trace_agent_sync_and_async_reuses_active_session(tmp_path: Path) -> None:
    """@trace_agent creates a session when none is active and reuses an active one."""
    db_path = tmp_path / "agent_dec.sqlite"

    @trace_tool
    def step_fn(v: int) -> int:
        return v * 2

    @trace_agent(db_path=db_path, tags=["top"])
    def my_agent(x: int) -> int:
        return step_fn(x)

    assert my_agent(21) == 42

    with TraceStore(db_path) as store:
        runs = store.list_runs(include_steps=True)
        assert len(runs) == 1
        assert runs[0].name == "my_agent"
        assert runs[0].tags == ["top"]
        assert len(runs[0].steps) == 1

        # Inside an existing session, @trace_agent does NOT open a second run
        with AgentSession(name="outer", store=store) as outer:
            assert my_agent(5) == 10
        assert len(store.list_runs()) == 2
        assert len(store.get_run(outer.run_id).steps) == 1

    # Async @trace_agent
    @trace_agent(db_path=db_path, name="async-agent-dec")
    async def my_async_agent(x: int) -> int:
        return step_fn(x)

    assert asyncio.run(my_async_agent(3)) == 6
    with TraceStore(db_path) as store:
        assert any(r.name == "async-agent-dec" for r in store.list_runs())


def test_extract_token_usage_all_provider_formats() -> None:
    """extract_token_usage handles OpenAI, Anthropic, Gemini, Ollama, and TokenUsage."""
    assert extract_token_usage(None) is None
    assert extract_token_usage({"text": "no usage"}) is None

    direct = TokenUsage(prompt_tokens=1, completion_tokens=2)
    assert extract_token_usage(direct) is direct

    nested_tu = SimpleNamespace(usage=direct)
    assert extract_token_usage(nested_tu) is direct

    openai_resp = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    )
    assert extract_token_usage(openai_resp) == TokenUsage(
        prompt_tokens=10, completion_tokens=20, total_tokens=30
    )

    anthropic_resp = {"usage": {"input_tokens": 12, "output_tokens": 8}}
    assert extract_token_usage(anthropic_resp) == TokenUsage(
        prompt_tokens=12, completion_tokens=8, total_tokens=20
    )

    gemini_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=7, candidates_token_count=9, total_token_count=16
        )
    )
    assert extract_token_usage(gemini_resp) == TokenUsage(
        prompt_tokens=7, completion_tokens=9, total_tokens=16
    )

    ollama_resp = {"message": {"content": "hi"}, "prompt_eval_count": 11, "eval_count": 13}
    assert extract_token_usage(ollama_resp) == TokenUsage(
        prompt_tokens=11, completion_tokens=13, total_tokens=24
    )


def test_zero_dependency_client_wrappers(tmp_path: Path) -> None:
    """OpenAI, Anthropic, Gemini, and Ollama duck-typed wrappers trace LLM calls cleanly."""
    openai_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: {
                    "model": kw.get("model"),
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                }
            )
        )
    )
    anthropic_client = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **kw: {
                "model": kw.get("model"),
                "usage": {"input_tokens": 6, "output_tokens": 4},
            }
        )
    )
    gemini_client_models = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kw: {
                "text": "gem1",
                "usage_metadata": {"prompt_token_count": 3, "candidates_token_count": 7},
            }
        )
    )
    gemini_client_direct = SimpleNamespace(generate_content=lambda **kw: {"text": "gem2"})

    wrap_openai_client(openai_client)
    wrap_anthropic_client(anthropic_client)
    wrap_gemini_client(gemini_client_models)
    wrap_gemini_client(gemini_client_direct)
    wrapped_ollama = ollama_chat(lambda **kw: {"prompt_eval_count": 4, "eval_count": 6})

    with TraceStore(":memory:") as store:
        with AgentSession(name="wrappers", store=store) as sess:
            openai_client.chat.completions.create(model="gpt-4o")
            anthropic_client.messages.create(model="claude-3-7-sonnet")
            gemini_client_models.models.generate_content(model="gemini-2.5-pro")
            gemini_client_direct.generate_content(prompt="hi")
            wrapped_ollama(model="llama3")

        loaded = store.get_run(sess.run_id)
        assert len(loaded.steps) == 5
        assert [s.name for s in loaded.steps] == [
            "openai.chat.completions.create",
            "anthropic.messages.create",
            "gemini.generate_content",
            "gemini.generate_content",
            "ollama.chat",
        ]
        assert loaded.total_tokens == 40

    # Invalid clients raise TypeError
    with pytest.raises(TypeError):
        wrap_openai_client(SimpleNamespace())
    with pytest.raises(TypeError):
        wrap_anthropic_client(SimpleNamespace())
    with pytest.raises(TypeError):
        wrap_gemini_client(SimpleNamespace())


def test_regression_client_wrappers_are_idempotent() -> None:
    """Double-wrapping OpenAI/Anthropic/Gemini/Ollama clients records 1 step, not 2."""
    oa = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda: {"ok": 1}))
    )
    an = SimpleNamespace(messages=SimpleNamespace(create=lambda: {"ok": 2}))
    gm = SimpleNamespace(models=SimpleNamespace(generate_content=lambda: {"ok": 3}))

    wrap_openai_client(oa)
    wrap_openai_client(oa)
    wrap_anthropic_client(an)
    wrap_anthropic_client(an)
    wrap_gemini_client(gm)
    wrap_gemini_client(gm)
    ol = ollama_chat(ollama_chat(lambda: {"ok": 4}))

    with TraceStore(":memory:") as store:
        with AgentSession(name="idempotent-wrap", store=store) as sess:
            oa.chat.completions.create()
            an.messages.create()
            gm.models.generate_content()
            ol()
        loaded = store.get_run(sess.run_id)
        assert len(loaded.steps) == 4


def test_trace_llm_sync_generator_recording_redaction_and_errors(tmp_path: Path) -> None:
    """Sync @trace_llm generators yield live, aggregate, redact secrets, and handle errors."""
    db_path = tmp_path / "sync_stream.sqlite"
    secret = "sk-proj-StreamSecret1234567890abcdef"

    @trace_llm(model="gpt-4o-mini")
    def stream_tokens(prompt: str) -> Generator[str, None, None]:
        yield f"Hello {prompt}: "
        yield secret
        yield " done"

    @trace_llm(model="gpt-4o-mini")
    def stream_dict_chunks() -> Iterator[dict[str, Any]]:
        yield {"delta": "part-1"}
        yield {"delta": "part-2", "usage": {"prompt_tokens": 12, "completion_tokens": 8}}

    @trace_llm
    def failing_stream() -> Iterator[str]:
        yield "chunk-1"
        raise RuntimeError("stream interrupted")

    # Outside session: transparent pass-through
    assert list(stream_tokens("world")) == ["Hello world: ", secret, " done"]

    with AgentSession("sync-stream-run", db_path=db_path) as sess:
        received: list[str] = []
        gen = stream_tokens("user")
        for chunk in gen:
            received.append(chunk)
        assert received == ["Hello user: ", secret, " done"]

        dict_chunks = list(stream_dict_chunks())
        assert len(dict_chunks) == 2

        # Early close via break
        early_gen = stream_tokens("early")
        first = next(early_gen)
        assert first == "Hello early: "
        early_gen.close()

        # Mid-stream exception
        partial: list[str] = []
        with pytest.raises(RuntimeError, match="stream interrupted"):
            for item in failing_stream():
                partial.append(item)
        assert partial == ["chunk-1"]
        run_id = sess.run_id

    with TraceStore(db_path) as store:
        saved = store.get_run(run_id)
    assert saved is not None
    assert len(saved.steps) == 4

    # Step 1: aggregated string output and chunks redacted before persistence
    s1 = saved.steps[0]
    assert s1.kind == StepKind.LLM
    assert s1.metadata["stream"] is True
    assert s1.metadata["chunk_count"] == 3
    assert secret not in str(s1.output_data)
    assert "[REDACTED]" in str(s1.output_data)
    assert secret not in str(s1.metadata["chunks"])
    assert "[REDACTED]" in s1.metadata["chunks"]

    # Step 2: dict chunks preserve list output and extract usage from final chunk
    s2 = saved.steps[1]
    assert isinstance(s2.output_data, list)
    assert len(s2.output_data) == 2
    assert s2.tokens is not None
    assert s2.tokens.total_tokens == 20

    # Step 3: early close recorded cleanly
    s3 = saved.steps[2]
    assert s3.metadata["stream_closed_early"] is True
    assert s3.metadata["chunk_count"] == 1
    assert s3.output_data == "Hello early: "

    # Step 4: mid-stream exception records partial chunks and error details
    s4 = saved.steps[3]
    assert s4.error == "stream interrupted"
    assert s4.error_type == "RuntimeError"
    assert s4.output_data == "chunk-1"
    assert s4.metadata["chunks"] == ["chunk-1"]


def test_trace_llm_async_generator_recording_redaction_and_errors(tmp_path: Path) -> None:
    """Async @trace_llm generators yield live, aggregate, redact secrets, and handle errors."""
    db_path = tmp_path / "async_stream.sqlite"
    secret = "sk-ant-api03-AsyncStreamSecret1234567890"

    @trace_llm(model="claude-3-5-sonnet")
    async def astream_tokens(prompt: str) -> AsyncGenerator[str, None]:
        yield f"Hi {prompt} "
        await asyncio.sleep(0)
        yield secret

    @trace_llm
    async def afailing_stream() -> AsyncIterator[str]:
        yield "alpha"
        await asyncio.sleep(0)
        raise ValueError("async stream failed")

    async def _run() -> str:
        # Outside session pass-through
        outside = [c async for c in astream_tokens("guest")]
        assert outside == ["Hi guest ", secret]

        async with AgentSession("async-stream-run", db_path=db_path) as sess:
            chunks = [c async for c in astream_tokens("orion")]
            assert chunks == ["Hi orion ", secret]

            # Early close
            agen = astream_tokens("early")
            first = await agen.__anext__()
            assert first == "Hi early "
            await agen.aclose()

            # Mid-stream exception
            partial: list[str] = []
            with pytest.raises(ValueError, match="async stream failed"):
                async for item in afailing_stream():
                    partial.append(item)
            assert partial == ["alpha"]
            return sess.run_id

    run_id = asyncio.run(_run())

    with TraceStore(db_path) as store:
        saved = store.get_run(run_id)
    assert saved is not None
    assert len(saved.steps) == 3

    s1 = saved.steps[0]
    assert s1.metadata["stream"] is True
    assert s1.metadata["chunk_count"] == 2
    assert secret not in str(s1.output_data)
    assert secret not in str(s1.metadata["chunks"])
    assert "[REDACTED]" in str(s1.output_data)

    s2 = saved.steps[1]
    assert s2.metadata["stream_closed_early"] is True
    assert s2.output_data == "Hi early "

    s3 = saved.steps[2]
    assert s3.error == "async stream failed"
    assert s3.error_type == "ValueError"
    assert s3.output_data == "alpha"
    assert s3.metadata["chunks"] == ["alpha"]
