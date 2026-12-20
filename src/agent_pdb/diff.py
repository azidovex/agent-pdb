"""Step-by-step run diff engine for pinpointing agent divergence and resource deltas."""

from __future__ import annotations

from typing import Any

from agent_pdb.models import FieldChange, RunDiff, RunRecord, StepDiff, StepRecord

MISSING_SENTINEL = "<missing>"


def _values_equal(a: Any, b: Any) -> bool:
    """Compare two JSON-safe scalar values strictly, distinguishing booleans from integers."""
    if type(a) is not type(b):
        return False
    return bool(a == b)


def _diff_values(prefix: str, before: Any, after: Any) -> list[FieldChange]:
    """Recursively compute field-level differences between two JSON-safe values."""
    if isinstance(before, dict) and isinstance(after, dict):
        changes: list[FieldChange] = []
        all_keys = sorted(set(before.keys()) | set(after.keys()), key=str)
        for key in all_keys:
            path = f"{prefix}.{key}"
            in_a = key in before
            in_b = key in after
            if in_a and in_b:
                changes.extend(_diff_values(path, before[key], after[key]))
            elif in_a:
                after_val: Any = MISSING_SENTINEL if before[key] is None else None
                changes.append(FieldChange(field=path, before=before[key], after=after_val))
            else:
                before_val: Any = MISSING_SENTINEL if after[key] is None else None
                changes.append(FieldChange(field=path, before=before_val, after=after[key]))
        return changes

    if isinstance(before, list) and isinstance(after, list):
        changes = []
        max_len = max(len(before), len(after))
        for idx in range(max_len):
            path = f"{prefix}[{idx}]"
            if idx < len(before) and idx < len(after):
                changes.extend(_diff_values(path, before[idx], after[idx]))
            elif idx < len(before):
                after_item: Any = MISSING_SENTINEL if before[idx] is None else None
                changes.append(FieldChange(field=path, before=before[idx], after=after_item))
            else:
                before_item: Any = MISSING_SENTINEL if after[idx] is None else None
                changes.append(FieldChange(field=path, before=before_item, after=after[idx]))
        return changes

    if _values_equal(before, after):
        return []

    return [FieldChange(field=prefix, before=before, after=after)]


def _compare_steps(step_a: StepRecord, step_b: StepRecord) -> list[FieldChange]:
    """Return all semantic field-level differences between two aligned steps."""
    changes: list[FieldChange] = []

    if step_a.kind != step_b.kind:
        changes.append(FieldChange(field="kind", before=step_a.kind.value, after=step_b.kind.value))
    if step_a.name != step_b.name:
        changes.append(FieldChange(field="name", before=step_a.name, after=step_b.name))

    changes.extend(_diff_values("input_data", step_a.input_data, step_b.input_data))
    changes.extend(_diff_values("output_data", step_a.output_data, step_b.output_data))
    changes.extend(_diff_values("state_snapshot", step_a.state_snapshot, step_b.state_snapshot))

    if step_a.error != step_b.error:
        changes.append(FieldChange(field="error", before=step_a.error, after=step_b.error))
    if step_a.error_type != step_b.error_type:
        changes.append(
            FieldChange(field="error_type", before=step_a.error_type, after=step_b.error_type)
        )

    return changes


def diff_runs(run_a: RunRecord, run_b: RunRecord) -> RunDiff:
    """Compare two :class:`RunRecord` executions step-by-step and compute resource deltas.

    Pinpoints ``first_diverging_step`` across aligned 1-based step indices, produces
    field-level :class:`FieldChange` entries for modified steps, and calculates token,
    cost, and latency deltas (``run_b - run_a``).

    Args:
        run_a: Baseline :class:`RunRecord`.
        run_b: Comparison :class:`RunRecord`.

    Returns:
        Structured :class:`RunDiff`.
    """
    steps_a: dict[int, StepRecord] = {step.step_index: step for step in run_a.steps}
    steps_b: dict[int, StepRecord] = {step.step_index: step for step in run_b.steps}
    all_indices = sorted(set(steps_a.keys()) | set(steps_b.keys()))

    step_diffs: list[StepDiff] = []
    first_diverging_step: int | None = None

    for idx in all_indices:
        sa = steps_a.get(idx)
        sb = steps_b.get(idx)

        if sa is not None and sb is not None:
            changes = _compare_steps(sa, sb)
            if changes:
                if first_diverging_step is None:
                    first_diverging_step = idx
                step_diffs.append(
                    StepDiff(
                        step_index=idx,
                        status="modified",
                        step_a_name=sa.name,
                        step_b_name=sb.name,
                        step_a_kind=sa.kind,
                        step_b_kind=sb.kind,
                        changes=changes,
                    )
                )
            else:
                step_diffs.append(
                    StepDiff(
                        step_index=idx,
                        status="unchanged",
                        step_a_name=sa.name,
                        step_b_name=sb.name,
                        step_a_kind=sa.kind,
                        step_b_kind=sb.kind,
                    )
                )
        elif sa is None and sb is not None:
            if first_diverging_step is None:
                first_diverging_step = idx
            step_diffs.append(
                StepDiff(
                    step_index=idx,
                    status="added",
                    step_b_name=sb.name,
                    step_b_kind=sb.kind,
                )
            )
        elif sa is not None:
            if first_diverging_step is None:
                first_diverging_step = idx
            step_diffs.append(
                StepDiff(
                    step_index=idx,
                    status="removed",
                    step_a_name=sa.name,
                    step_a_kind=sa.kind,
                )
            )

    tokens_a = (
        run_a.total_tokens
        if run_a.total_tokens > 0 or not run_a.steps
        else sum(s.tokens.total_tokens for s in run_a.steps if s.tokens)
    )
    tokens_b = (
        run_b.total_tokens
        if run_b.total_tokens > 0 or not run_b.steps
        else sum(s.tokens.total_tokens for s in run_b.steps if s.tokens)
    )
    cost_a = (
        run_a.total_cost_usd
        if run_a.total_cost_usd > 0.0 or not run_a.steps
        else sum(s.tokens.cost_usd for s in run_a.steps if s.tokens)
    )
    cost_b = (
        run_b.total_cost_usd
        if run_b.total_cost_usd > 0.0 or not run_b.steps
        else sum(s.tokens.cost_usd for s in run_b.steps if s.tokens)
    )

    return RunDiff(
        run_a_id=run_a.run_id,
        run_b_id=run_b.run_id,
        first_diverging_step=first_diverging_step,
        step_diffs=step_diffs,
        token_delta=tokens_b - tokens_a,
        cost_delta_usd=round(cost_b - cost_a, 10),
        duration_delta_ms=round(run_b.duration_ms - run_a.duration_ms, 6),
        identical=first_diverging_step is None,
    )


class DiffEngine:
    """Object-oriented facade over :func:`diff_runs`."""

    def diff(self, run_a: RunRecord, run_b: RunRecord) -> RunDiff:
        """Compare ``run_a`` and ``run_b`` and return a :class:`RunDiff`."""
        return diff_runs(run_a, run_b)
