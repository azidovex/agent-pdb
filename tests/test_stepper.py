"""Scripted stdin/stdout tests for agent_pdb.stepper.InteractiveStepper."""

from __future__ import annotations

import io
from collections.abc import Callable

from agent_pdb.models import RunRecord, StepKind, StepRecord, TokenUsage
from agent_pdb.stepper import InteractiveStepper


def _run_scripted_stepper(
    run: RunRecord,
    commands: list[str],
    *,
    on_fork: Callable[[RunRecord, int], object] | None = None,
) -> tuple[InteractiveStepper, str]:
    """Run InteractiveStepper with scripted stdin lines and capture plain output."""
    in_buf = io.StringIO("\n".join(commands) + ("\n" if commands else ""))
    out_buf = io.StringIO()
    stepper = InteractiveStepper(
        run,
        input_stream=in_buf,
        output_stream=out_buf,
        on_fork=on_fork,
    )
    stepper.run()
    return stepper, out_buf.getvalue()


def test_stepper_navigation_inspect_diff_list_help_fork_quit(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Exercise n, b, p, g <n>, i, d, l, f, h, ?, invalid inputs, and q."""
    steps = [
        make_step(
            step_index=1,
            kind=StepKind.LLM,
            name="planner",
            input_data={"prompt": "x" * 250},
            output_data={"plan": "y" * 250},
            state_snapshot={"phase": "start", "meta": {"a": 1, "keep": True}},
            tokens=TokenUsage(prompt_tokens=20, completion_tokens=10, cost_usd=0.001),
            replayed=True,
        ),
        make_step(
            step_index=2,
            kind=StepKind.TOOL,
            name="lookup",
            state_snapshot={"phase": "lookup", "meta": {"a": 2, "keep": True, "added": "ok"}},
        ),
        make_step(
            step_index=3,
            kind=StepKind.ERROR,
            name="fail_step",
            state_snapshot=None,
            error="boom",
            error_type="RuntimeError",
        ),
    ]
    run = make_run(run_id="run-step-1", name="demo", steps=steps)

    commands = [
        "",  # blank ignored
        "b",  # already at first step
        "d",  # step #1 initial state snapshot
        "h",  # help
        "?",  # help alias
        "l",  # list all steps
        "n",  # -> step 2
        "d",  # state diff step 1 -> step 2
        "i",  # full inspect
        "n",  # -> step 3
        "n",  # already at last step
        "i",  # inspect error step
        "p",  # back alias -> step 2
        "g",  # missing arg
        "g abc",  # invalid int
        "g 99",  # out of range
        "g 1",  # jump to step 1
        "f",  # default fork hint
        "unknown_cmd",
        "q",
    ]
    stepper, output = _run_scripted_stepper(run, commands)

    assert stepper.run_record.run_id == "run-step-1"
    assert stepper.current_index == 0
    assert stepper.current_step is not None
    assert stepper.current_step.step_index == 1

    assert "Already at the first step." in output
    assert "Initial State Snapshot" in output
    assert "agent-pdb Stepper Commands" in output
    assert "State Diff (Step #1 -> Step #2)" in output
    assert "Inspect Step #2: lookup" in output
    assert "Already at the last step." in output
    assert "Usage: g <step_number>" in output
    assert "Invalid step number: 'abc'" in output
    assert "Step #99 not found" in output
    assert "agent-pdb replay run-step-1 --from-step 1" in output
    assert "Unknown command: 'unknown_cmd'" in output


def test_stepper_fork_callback_and_eof_and_empty_run(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Fork callback is invoked with (run, step_index); EOF and empty runs exit cleanly."""
    fork_calls: list[tuple[str, int]] = []

    def on_fork(r: RunRecord, step_idx: int) -> str:
        fork_calls.append((r.run_id, step_idx))
        return "forked-ok"

    steps = [
        make_step(step_index=1, state_snapshot=None),
        make_step(step_index=2, state_snapshot=None),
    ]
    run = make_run(run_id="run-cb", steps=steps)

    # No 'q' at end -> exits cleanly on EOF
    _, out = _run_scripted_stepper(run, ["n", "d", "f"], on_fork=on_fork)
    assert fork_calls == [("run-cb", 2)]
    assert "No state snapshots recorded" in out
    assert "Fork triggered from step #2: forked-ok" in out

    # Unchanged state diff
    same_state_run = make_run(
        run_id="run-same",
        steps=[
            make_step(step_index=1, state_snapshot={"k": 1}),
            make_step(step_index=2, state_snapshot={"k": 1}),
        ],
    )
    _, same_out = _run_scripted_stepper(same_state_run, ["n", "d", "q"])
    assert "State unchanged" in same_out

    # Empty run
    empty_run = make_run(run_id="run-empty", steps=[])
    empty_stepper, empty_out = _run_scripted_stepper(empty_run, [])
    assert empty_stepper.current_step is None
    assert "has no recorded steps" in empty_out


def test_stepper_regression_rich_markup_and_bool_vs_int_state_diff(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Regression: Rich markup in payloads never crashes; nested bool vs int state diff works."""
    markup = "[/bold][/red][cyan]tag[/cyan]"
    run = make_run(
        run_id="run-markup",
        name=f"agent {markup}",
        steps=[
            make_step(
                step_index=1,
                name=f"step {markup}",
                input_data={"text": markup},
                output_data={"text": markup},
                state_snapshot={"nested": {"flag": True}},
                error=f"err {markup}",
            ),
            make_step(
                step_index=2,
                name="step2",
                state_snapshot={"nested": {"flag": 1}},
            ),
        ],
    )
    _, out = _run_scripted_stepper(run, ["l", "i", "n", "d", "q"])
    assert "nested.flag" in out
    assert "true" in out
    assert "1" in out
