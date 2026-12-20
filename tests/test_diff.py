"""Unit and Hypothesis property tests for agent_pdb.diff."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_pdb.diff import DiffEngine, diff_runs
from agent_pdb.models import RunRecord, StepKind, StepRecord, TokenUsage


def test_diff_identical_runs_and_empty_runs(make_run: Callable[..., RunRecord]) -> None:
    """Identical runs and empty runs report identical=True and first_diverging_step=None."""
    run_a = make_run(run_id="run-a", duration_ms=100.0)
    run_b = make_run(run_id="run-b", duration_ms=125.5)

    diff = DiffEngine().diff(run_a, run_b)
    assert diff.identical is True
    assert diff.first_diverging_step is None
    assert all(sd.status == "unchanged" for sd in diff.step_diffs)
    assert diff.token_delta == 0
    assert diff.cost_delta_usd == 0.0
    assert diff.duration_delta_ms == pytest.approx(25.5)

    empty_a = make_run(run_id="empty-a", steps=[])
    empty_b = make_run(run_id="empty-b", steps=[])
    empty_diff = diff_runs(empty_a, empty_b)
    assert empty_diff.identical is True
    assert empty_diff.step_diffs == []


def test_diff_pinpoints_first_diverging_step_and_nested_changes(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Nested dict/list/bool-vs-int/error/kind/name diffs are captured with exact field paths."""
    step1_a = make_step(
        step_index=1,
        run_id="a",
        kind=StepKind.LLM,
        name="gpt-4o",
        tokens=TokenUsage(prompt_tokens=100, completion_tokens=50, cost_usd=0.002),
    )
    step1_b = step1_a.model_copy(update={"run_id": "b"})

    step2_a = make_step(
        step_index=2,
        run_id="a",
        kind=StepKind.TOOL,
        name="search",
        input_data={"limit": 1, "filters": {"active": True, "old_key": "x"}},
        output_data={"items": ["a", "b"]},
        state_snapshot={"turn": 2, "flags": [1, 2]},
        error="timeout",
        error_type="TimeoutError",
    )
    step2_b = make_step(
        step_index=2,
        run_id="b",
        kind=StepKind.TOOL,
        name="search_v2",
        input_data={"limit": True, "filters": {"active": True, "new_key": "y"}},
        output_data={"items": ["a", "c", "d"]},
        state_snapshot={"turn": 2, "flags": [1]},
        error=None,
        error_type=None,
    )

    step3_b = make_step(
        step_index=3,
        run_id="b",
        kind=StepKind.LLM,
        name="gpt-4o",
        tokens=TokenUsage(prompt_tokens=200, completion_tokens=100, cost_usd=0.005),
    )

    run_a = make_run(run_id="a", duration_ms=200.0, steps=[step1_a, step2_a])
    run_b = make_run(run_id="b", duration_ms=350.0, steps=[step1_b, step2_b, step3_b])

    diff = diff_runs(run_a, run_b)
    assert diff.identical is False
    assert diff.first_diverging_step == 2
    assert [sd.status for sd in diff.step_diffs] == ["unchanged", "modified", "added"]

    fields = {c.field: (c.before, c.after) for c in diff.step_diffs[1].changes}
    assert fields["name"] == ("search", "search_v2")
    # bool True != int 1
    assert fields["input_data.limit"] == (1, True)
    assert fields["input_data.filters.old_key"] == ("x", None)
    assert fields["input_data.filters.new_key"] == (None, "y")
    assert fields["output_data.items[1]"] == ("b", "c")
    assert fields["output_data.items[2]"] == (None, "d")
    assert fields["state_snapshot.flags[1]"] == (2, None)
    assert fields["error"] == ("timeout", None)
    assert fields["error_type"] == ("TimeoutError", None)

    assert diff.token_delta == 300
    assert diff.cost_delta_usd == pytest.approx(0.005)
    assert diff.duration_delta_ms == pytest.approx(150.0)


def test_diff_removed_step_and_kind_change(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Removed steps and kind changes are reported cleanly."""
    s1_a = make_step(step_index=1, kind=StepKind.TOOL, name="op")
    s2_a = make_step(step_index=2, kind=StepKind.STATE, name="snap")
    s1_b = make_step(step_index=1, kind=StepKind.LLM, name="op")

    run_a = make_run(run_id="a", steps=[s1_a, s2_a])
    run_b = make_run(run_id="b", steps=[s1_b])

    diff = diff_runs(run_a, run_b)
    assert diff.first_diverging_step == 1
    assert [sd.status for sd in diff.step_diffs] == ["modified", "removed"]
    assert any(c.field == "kind" for c in diff.step_diffs[0].changes)


# ---------------------------------------------------------------------------
# Hypothesis symmetry and identity property tests
# ---------------------------------------------------------------------------


_json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.text(max_size=12),
)

_step_payload = st.dictionaries(st.text(min_size=1, max_size=6), _json_scalars, max_size=4)


@settings(max_examples=60, deadline=None)
@given(
    outputs_a=st.lists(_step_payload, min_size=0, max_size=5),
    outputs_b=st.lists(_step_payload, min_size=0, max_size=5),
)
def test_diff_property_identity_and_symmetry(
    outputs_a: list[dict[str, Any]],
    outputs_b: list[dict[str, Any]],
) -> None:
    """diff(A, A) is identical; diff(A, B) and diff(B, A) agree on divergence & negated deltas."""
    steps_a = [
        StepRecord(step_index=i, run_id="a", kind=StepKind.TOOL, name="t", output_data=out)
        for i, out in enumerate(outputs_a, start=1)
    ]
    steps_b = [
        StepRecord(step_index=i, run_id="b", kind=StepKind.TOOL, name="t", output_data=out)
        for i, out in enumerate(outputs_b, start=1)
    ]
    run_a = RunRecord(
        run_id="a",
        name="agent",
        duration_ms=float(len(steps_a) * 10),
        total_tokens=len(steps_a) * 100,
        total_cost_usd=len(steps_a) * 0.01,
        steps=steps_a,
    )
    run_b = RunRecord(
        run_id="b",
        name="agent",
        duration_ms=float(len(steps_b) * 10),
        total_tokens=len(steps_b) * 100,
        total_cost_usd=len(steps_b) * 0.01,
        steps=steps_b,
    )

    # Reflexivity / identity
    self_diff = diff_runs(run_a, run_a)
    assert self_diff.identical is True
    assert self_diff.first_diverging_step is None
    assert self_diff.token_delta == 0

    # Symmetry
    ab = diff_runs(run_a, run_b)
    ba = diff_runs(run_b, run_a)
    assert ab.identical == ba.identical
    assert ab.first_diverging_step == ba.first_diverging_step
    assert ab.token_delta == -ba.token_delta
    assert ab.cost_delta_usd == pytest.approx(-ba.cost_delta_usd)
    assert ab.duration_delta_ms == pytest.approx(-ba.duration_delta_ms)


def test_diff_regression_bool_vs_int_and_missing_none_sentinel(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Regression: {'flag': True} vs {'flag': 1} diverges; None removal uses MISSING_SENTINEL."""
    from agent_pdb.diff import MISSING_SENTINEL

    s_a = make_step(
        step_index=1,
        output_data={"flag": True, "removed_none": None},
    )
    s_b = make_step(
        step_index=1,
        output_data={"flag": 1, "added_none": None},
    )
    diff = diff_runs(make_run(run_id="a", steps=[s_a]), make_run(run_id="b", steps=[s_b]))
    assert diff.identical is False
    assert diff.first_diverging_step == 1
    changes = {c.field: (c.before, c.after) for c in diff.step_diffs[0].changes}
    assert changes["output_data.flag"] == (True, 1)
    assert changes["output_data.removed_none"] == (None, MISSING_SENTINEL)
    assert changes["output_data.added_none"] == (MISSING_SENTINEL, None)
