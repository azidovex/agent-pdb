"""Unit, async, and Hypothesis determinism tests for agent_pdb.replay."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_pdb.models import RunRecord, RunStatus, StepKind
from agent_pdb.recorder import AgentSession, ReplayedStepError, trace_llm, trace_tool
from agent_pdb.replay import ReplayEngine, ReplayError
from agent_pdb.store import TraceStore


def test_replay_zero_side_effects_for_prefix_and_live_from_step_n() -> None:
    """Steps 1..N-1 NEVER invoke real tool/LLM bodies; steps N..end execute live."""
    call_log: list[str] = []
    live_suffix = "v1"

    @trace_llm
    def plan_step(goal: str) -> dict[str, Any]:
        call_log.append("plan_step")
        return {
            "plan": f"{goal}:{live_suffix}",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    @trace_tool
    def charge_card(amount: int) -> dict[str, Any]:
        call_log.append("charge_card")
        return {"charged": amount, "version": live_suffix}

    @trace_tool
    def send_receipt(charge: dict[str, Any]) -> dict[str, Any]:
        call_log.append("send_receipt")
        return {"sent_for": charge["charged"], "version": live_suffix}

    @trace_llm
    def summarize(receipt: dict[str, Any]) -> str:
        call_log.append("summarize")
        return f"summary:{receipt['sent_for']}:{live_suffix}"

    def workflow(goal: str) -> str:
        plan_step(goal)
        charged = charge_card(99)
        receipt = send_receipt(charged)
        return summarize(receipt)

    with TraceStore(":memory:") as store:
        with AgentSession(name="billing-agent", store=store, tags=["prod"]) as parent_sess:
            workflow("invoice")

        assert call_log == ["plan_step", "charge_card", "send_receipt", "summarize"]
        call_log.clear()
        live_suffix = "v2"

        engine = ReplayEngine(store)
        assert engine.store is store
        child = engine.replay(parent_sess.run_id, workflow, from_step=3, args=("invoice",))

        # PROVE steps 1 & 2 did NOT invoke real tool/LLM bodies!
        assert call_log == ["send_receipt", "summarize"]

        assert child.status == RunStatus.REPLAYED
        assert child.parent_run_id == parent_sess.run_id
        assert child.fork_from_step == 3
        assert child.tags == ["prod"]
        assert [s.replayed for s in child.steps] == [True, True, False, False]
        # Steps 1..2 have v1 outputs from parent; steps 3..4 have live v2 outputs
        assert child.steps[1].output_data == {"charged": 99, "version": "v1"}
        assert child.steps[2].output_data == {"sent_for": 99, "version": "v2"}
        assert child.steps[3].output_data == "summary:99:v2"


def test_replay_with_overrides_at_prefix_and_fork_step() -> None:
    """Overrides replace step output both before N and at N itself without running the tool."""
    executed: list[str] = []

    @trace_tool
    def step_a() -> dict[str, Any]:
        executed.append("step_a")
        return {"val": 10}

    @trace_tool
    def step_b(prev: dict[str, Any]) -> dict[str, Any]:
        executed.append("step_b")
        return {"val": prev["val"] + 5}

    @trace_tool
    def step_c(prev: dict[str, Any]) -> dict[str, Any]:
        executed.append("step_c")
        return {"final": prev["val"] * 2}

    def agent() -> dict[str, Any]:
        a = step_a()
        b = step_b(a)
        return step_c(b)

    with TraceStore(":memory:") as store:
        with AgentSession(name="calc", store=store) as parent_sess:
            agent()
        executed.clear()

        engine = ReplayEngine(store)
        # Override step 2 (fork_from_step=2): step 1 mocked, step 2 overridden, step 3 live!
        child = engine.replay(
            parent_sess.run_id,
            agent,
            from_step=2,
            overrides={2: {"val": 100}},
        )

        assert executed == ["step_c"]
        assert child.steps[0].replayed is True
        assert child.steps[1].replayed is True
        assert child.steps[1].metadata.get("overridden") is True
        assert child.steps[2].replayed is False
        assert child.steps[2].output_data == {"final": 200}


def test_replay_replays_recorded_errors_and_handles_live_errors() -> None:
    """Recorded errors in prefix raise ReplayedStepError; raise_on_error=False returns FAILED."""

    @trace_tool
    def flaky(should_fail: bool) -> str:
        if should_fail:
            raise ValueError("network timeout")
        return "ok"

    @trace_tool
    def after(val: str) -> str:
        return f"after:{val}"

    def agent(fail_flag: bool) -> str:
        first = flaky(fail_flag)
        return after(first)

    with TraceStore(":memory:") as store:
        with pytest.raises(ValueError), AgentSession(name="err-run", store=store) as parent_sess:
            agent(True)

        engine = ReplayEngine(store)
        # Replaying from step 1 with override fixes step 1 and runs step 2 live!
        fixed = engine.replay(
            parent_sess.run_id,
            agent,
            from_step=1,
            args=(True,),
            overrides={1: "recovered"},
        )
        assert fixed.status == RunStatus.REPLAYED
        assert fixed.steps[1].output_data == "after:recovered"

        # Record a 2-step run where step 1 fails and is caught, then replay from step 2
        with AgentSession(name="err-run-2", store=store) as p2:
            with contextlib.suppress(ValueError):
                flaky(True)
            after("fallback")

        with pytest.raises(ReplayedStepError) as exc_info:
            engine.replay(p2.run_id, agent, from_step=2, args=(False,))
        assert exc_info.value.original_error_type == "ValueError"

        # raise_on_error=False returns the FAILED child RunRecord
        failed_child = engine.replay(
            p2.run_id,
            agent,
            from_step=2,
            args=(False,),
            raise_on_error=False,
        )
        assert failed_child.status == RunStatus.FAILED


def test_replay_bounds_and_divergence_errors() -> None:
    """Bad parent ID, empty run, out-of-range indices, or divergence raise ReplayError."""

    @trace_tool
    def tool_one() -> str:
        return "one"

    @trace_tool
    def tool_two() -> str:
        return "two"

    with TraceStore(":memory:") as store:
        engine = ReplayEngine(store)

        with pytest.raises(ReplayError, match="Unable to load"):
            engine.replay("missing-id", lambda: None, from_step=1)

        store.create_run(RunRecord(run_id="empty-run", name="empty", status=RunStatus.COMPLETED))
        with pytest.raises(ReplayError, match="no recorded steps"):
            engine.replay("empty-run", lambda: None, from_step=1)

        with AgentSession(name="two-step", store=store) as parent_sess:
            tool_one()
            tool_two()

        with pytest.raises(ReplayError, match="out of range"):
            engine.replay(parent_sess.run_id, lambda: None, from_step=0)
        with pytest.raises(ReplayError, match="out of range"):
            engine.replay(parent_sess.run_id, lambda: None, from_step=999)
        with pytest.raises(ReplayError, match="Override step index"):
            engine.replay(parent_sess.run_id, lambda: None, from_step=1, overrides={5: "bad"})

        # Divergence during mocked prefix (calls tool_two at step 1 instead of tool_one)
        with pytest.raises(ReplayError, match="Replay divergence"):
            engine.replay(parent_sess.run_id, lambda: (tool_two(), tool_one()), from_step=2)


def test_async_replay_with_snapshots_and_zero_side_effects() -> None:
    """areplay() mocks async steps 1..N-1 with zero execution and resumes live at step N."""
    calls: list[str] = []

    @trace_tool
    async def fetch(key: str) -> str:
        calls.append(f"fetch:{key}")
        await asyncio.sleep(0.001)
        return f"val:{key}"

    @trace_tool
    async def transform(val: str) -> str:
        calls.append(f"transform:{val}")
        await asyncio.sleep(0.001)
        return val.upper()

    async def async_agent(key: str) -> str:
        v = await fetch(key)
        sess = AgentSession  # keep type clean
        _ = sess
        return await transform(v)

    async def scenario() -> None:
        with TraceStore(":memory:") as store:
            async with AgentSession(name="async-wf", store=store) as parent:
                await async_agent("abc")
            assert calls == ["fetch:abc", "transform:val:abc"]
            calls.clear()

            engine = ReplayEngine(store)
            child = await engine.areplay(parent.run_id, async_agent, from_step=2, args=("abc",))
            assert calls == ["transform:val:abc"]
            assert child.status == RunStatus.REPLAYED
            assert child.parent_run_id == parent.run_id
            assert [s.replayed for s in child.steps] == [True, False]
            assert child.steps[1].output_data == "VAL:ABC"

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Hypothesis determinism property test
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    values=st.lists(st.integers(min_value=-1000, max_value=1000), min_size=2, max_size=6),
    fork_offset=st.integers(min_value=0, max_value=5),
)
def test_replay_property_deterministic_prefix_and_zero_prefix_side_effects(
    values: list[int],
    fork_offset: int,
) -> None:
    """For any step sequence and fork N, steps 1..N-1 never execute and outputs match parent."""
    n_steps = len(values)
    from_step = (fork_offset % n_steps) + 1  # 1 .. n_steps
    executed_indices: list[int] = []

    @trace_tool
    def compute(idx: int, x: int) -> int:
        executed_indices.append(idx)
        return x * 3 + idx

    def run_agent() -> list[int]:
        return [compute(i, v) for i, v in enumerate(values, start=1)]

    with TraceStore(":memory:") as store:
        with AgentSession(name="prop-agent", store=store) as parent:
            run_agent()
        executed_indices.clear()

        child = ReplayEngine(store).replay(parent.run_id, run_agent, from_step=from_step)

        # Steps 1..from_step-1 NEVER executed their real body
        assert executed_indices == list(range(from_step, n_steps + 1))
        # All outputs are deterministic and identical to parent
        assert [s.output_data for s in child.steps] == [s.output_data for s in parent.run.steps]
        assert [s.replayed for s in child.steps] == [i < from_step for i in range(1, n_steps + 1)]
        assert [s.kind for s in child.steps] == [StepKind.TOOL] * n_steps


def test_replay_regression_nested_tools_and_override_after_fork_step() -> None:
    """Regression: nested @trace_tool stays aligned; overrides > fork_from_step are applied."""
    calls: list[str] = []

    @trace_tool
    def inner_tool(x: int) -> int:
        calls.append("inner_tool")
        return x + 1

    @trace_tool
    def outer_tool(x: int) -> int:
        calls.append("outer_tool")
        return inner_tool(x) * 2

    @trace_tool
    def sibling_tool(v: int) -> int:
        calls.append("sibling_tool")
        return v + 100

    @trace_tool
    def final_tool(v: int) -> int:
        calls.append("final_tool")
        return v * 10

    def nested_agent() -> int:
        first = outer_tool(5)
        second = sibling_tool(first)
        return final_tool(second)

    with TraceStore(":memory:") as store:
        with AgentSession(name="nested", store=store) as parent:
            assert nested_agent() == 1120
        assert calls == ["outer_tool", "inner_tool", "sibling_tool", "final_tool"]
        calls.clear()

        # Parent steps: 1=outer_tool, 2=inner_tool, 3=sibling_tool, 4=final_tool
        # Replay from step 3 -> outer_tool & inner_tool mocked (zero calls), sibling_tool live,
        # AND override step 4 (> fork_from_step=3) so final_tool returns overridden value!
        child = ReplayEngine(store).replay(
            parent.run_id,
            nested_agent,
            from_step=3,
            overrides={4: 9999},
        )
        assert calls == ["sibling_tool"]
        assert child.steps[2].name == "sibling_tool"
        assert child.steps[2].replayed is False
        assert child.steps[2].output_data == 112
        assert child.steps[3].name == "final_tool"
        assert child.steps[3].output_data == 9999
        assert child.steps[3].metadata.get("overridden") is True


def test_replay_sync_streaming_generator_and_override_and_midstream_error() -> None:
    """ReplayEngine deterministically replays sync streaming generators, overrides, and errors."""
    live_calls: list[str] = []
    suffix = "v1"

    @trace_llm
    def stream_plan(goal: str) -> Iterator[str]:
        live_calls.append("stream_plan")
        yield f"{goal}:"
        yield f"stepA-{suffix}"

    @trace_tool
    def finalize(plan_text: str) -> str:
        live_calls.append("finalize")
        return f"done:{plan_text}:{suffix}"

    def workflow(goal: str) -> str:
        assembled = "".join(stream_plan(goal))
        return finalize(assembled)

    with TraceStore(":memory:") as store:
        with AgentSession("stream-parent", store=store) as parent_sess:
            out1 = workflow("ship")
        assert out1 == "done:ship:stepA-v1:v1"
        assert live_calls == ["stream_plan", "finalize"]

        live_calls.clear()
        suffix = "v2"
        engine = ReplayEngine(store)

        # Replay from step 2: step 1 (stream_plan) is mocked as a generator without calling body
        child = engine.replay(parent_sess.run_id, workflow, from_step=2, args=("ship",))
        assert live_calls == ["finalize"]
        assert child.steps[0].replayed is True
        assert child.steps[0].metadata["stream"] is True
        assert child.steps[0].metadata["chunks"] == ["ship:", "stepA-v1"]
        assert child.steps[1].replayed is False
        assert child.steps[1].output_data == "done:ship:stepA-v1:v2"

        # Replay with override on streaming step 1
        live_calls.clear()
        child_override = engine.replay(
            parent_sess.run_id,
            workflow,
            from_step=2,
            args=("ship",),
            overrides={1: ["override:", "chunks"]},
        )
        assert live_calls == ["finalize"]
        assert child_override.steps[0].metadata["chunks"] == ["override:", "chunks"]
        assert child_override.steps[1].output_data == "done:override:chunks:v2"

        # Mid-stream exception replay yields recorded partial chunks then raises ReplayedStepError
        @trace_llm
        def flaky_stream() -> Iterator[str]:
            live_calls.append("flaky_stream")
            yield "ok-1"
            raise RuntimeError("network drop")

        @trace_tool
        def recover(partial: list[str]) -> str:
            live_calls.append("recover")
            return f"recovered:{','.join(partial)}"

        def flaky_workflow() -> str:
            got: list[str] = []
            try:
                for ch in flaky_stream():
                    got.append(ch)
            except (RuntimeError, ReplayedStepError):
                pass
            return recover(got)

        live_calls.clear()
        with AgentSession("flaky-parent", store=store) as flaky_parent:
            assert flaky_workflow() == "recovered:ok-1"
        assert live_calls == ["flaky_stream", "recover"]

        live_calls.clear()
        replayed_chunks: list[str] = []

        def catch_replay_workflow() -> str:
            with pytest.raises(ReplayedStepError, match="network drop") as exc_info:
                for ch in flaky_stream():
                    replayed_chunks.append(ch)
            assert exc_info.value.original_error_type == "RuntimeError"
            return recover(replayed_chunks)

        err_child = engine.replay(flaky_parent.run_id, catch_replay_workflow, from_step=2)
        assert live_calls == ["recover"]
        assert replayed_chunks == ["ok-1"]
        assert err_child.steps[0].replayed is True
        assert err_child.steps[0].error == "network drop"


def test_replay_async_streaming_generator_and_midstream_error() -> None:
    """ReplayEngine deterministically replays async streaming generators and mid-stream errors."""
    live_calls: list[str] = []
    suffix = "v1"

    @trace_llm
    async def astream_plan(goal: str) -> AsyncIterator[str]:
        live_calls.append("astream_plan")
        yield f"{goal}:"
        await asyncio.sleep(0)
        yield f"async-{suffix}"

    @trace_tool
    async def afinalize(plan_text: str) -> str:
        live_calls.append("afinalize")
        return f"adone:{plan_text}:{suffix}"

    async def aworkflow(goal: str) -> str:
        parts = [chunk async for chunk in astream_plan(goal)]
        return await afinalize("".join(parts))

    @trace_llm
    async def aflaky_stream() -> AsyncIterator[str]:
        live_calls.append("aflaky_stream")
        yield "a-ok-1"
        await asyncio.sleep(0)
        raise ValueError("async drop")

    async def _run() -> None:
        with TraceStore(":memory:") as store:
            async with AgentSession("astream-parent", store=store) as parent_sess:
                out1 = await aworkflow("launch")
            assert out1 == "adone:launch:async-v1:v1"
            assert live_calls == ["astream_plan", "afinalize"]

            live_calls.clear()
            nonlocal suffix
            suffix = "v2"
            engine = ReplayEngine(store)

            child = await engine.areplay(
                parent_sess.run_id,
                aworkflow,
                from_step=2,
                args=("launch",),
            )
            assert live_calls == ["afinalize"]
            assert child.steps[0].replayed is True
            assert child.steps[0].metadata["stream"] is True
            assert child.steps[0].metadata["chunks"] == ["launch:", "async-v1"]
            assert child.steps[1].output_data == "adone:launch:async-v1:v2"

            # Async mid-stream exception replay
            @trace_tool
            async def arecover(partial: list[str]) -> str:
                live_calls.append("arecover")
                return f"arecovered:{','.join(partial)}"

            live_calls.clear()
            async with AgentSession("aflaky-parent", store=store) as flaky_parent:
                got: list[str] = []
                with contextlib.suppress(ValueError):
                    async for c in aflaky_stream():
                        got.append(c)
                assert await arecover(got) == "arecovered:a-ok-1"
            assert live_calls == ["aflaky_stream", "arecover"]

            live_calls.clear()
            replayed_chunks: list[str] = []

            async def catch_async_replay() -> str:
                with pytest.raises(ReplayedStepError, match="async drop") as exc_info:
                    async for ch in aflaky_stream():
                        replayed_chunks.append(ch)
                assert exc_info.value.original_error_type == "ValueError"
                return await arecover(replayed_chunks)

            err_child = await engine.areplay(flaky_parent.run_id, catch_async_replay, from_step=2)
            assert live_calls == ["arecover"]
            assert replayed_chunks == ["a-ok-1"]
            assert err_child.steps[0].replayed is True
            assert err_child.steps[0].error == "async drop"

    asyncio.run(_run())
