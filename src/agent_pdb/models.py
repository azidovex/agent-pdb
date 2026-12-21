"""Core Pydantic v2 data models and safe serialization utilities for agent-pdb."""

from __future__ import annotations

import base64
import dataclasses
import math
import os
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time
from decimal import Decimal
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_MAX_BYTES_INLINE = 65_536


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class StepKind(StrEnum):
    """Classification of a recorded execution step within an agent run."""

    LLM = "llm"
    TOOL = "tool"
    STATE = "state"
    ERROR = "error"
    AGENT = "agent"


class RunStatus(StrEnum):
    """Lifecycle status of an agent run."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REPLAYED = "replayed"


class TokenUsage(BaseModel):
    """Token counts and estimated USD cost for a single LLM call or step."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0, description="Number of input/prompt tokens.")
    completion_tokens: int = Field(
        default=0,
        ge=0,
        description="Number of output/completion tokens.",
    )
    total_tokens: int = Field(
        default=0,
        ge=0,
        description="Total tokens consumed; auto-computed if omitted.",
    )
    cost_usd: float = Field(default=0.0, ge=0.0, description="Estimated cost in US dollars.")

    @model_validator(mode="after")
    def _fill_total_tokens(self) -> TokenUsage:
        """Populate total_tokens from prompt + completion when not explicitly set."""
        if self.total_tokens == 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        return self


class StepRecord(BaseModel):
    """A single recorded step (LLM call, tool invocation, state update, or error) in a run."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=1, description="1-based sequential index within the parent run.")
    run_id: str = Field(min_length=1, description="Identifier of the owning run.")
    kind: StepKind = Field(description="Category of step (llm, tool, state, error, agent).")
    name: str = Field(min_length=1, description="Human-readable name (e.g., tool or model name).")
    started_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp when the step started.",
    )
    duration_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock duration of the step in milliseconds.",
    )
    input_data: Any = Field(default=None, description="JSON-safe serialized step input.")
    output_data: Any = Field(default=None, description="JSON-safe serialized step output.")
    state_snapshot: dict[str, Any] | None = Field(
        default=None,
        description="Optional agent state snapshot captured at this step.",
    )
    error: str | None = Field(default=None, description="Error message if the step raised.")
    error_type: str | None = Field(
        default=None,
        description="Exception class name if the step raised.",
    )
    tokens: TokenUsage | None = Field(
        default=None,
        description="Token usage and cost metrics, if applicable.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary structured metadata attached to the step.",
    )
    replayed: bool = Field(
        default=False,
        description="True when this step's output was served from a prior recording during replay.",
    )


class RunRecord(BaseModel):
    """Top-level record of an agent execution, including lineage and recorded steps."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, description="Unique identifier for this run.")
    name: str = Field(min_length=1, description="Human-readable name of the agent or workflow.")
    status: RunStatus = Field(
        default=RunStatus.RUNNING,
        description="Current or final lifecycle status of the run.",
    )
    started_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp when the run started.",
    )
    ended_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when the run finished, or None if still running.",
    )
    duration_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Total wall-clock duration of the run in milliseconds.",
    )
    parent_run_id: str | None = Field(
        default=None,
        description="Parent run_id when this run was forked via time-travel replay.",
    )
    fork_from_step: int | None = Field(
        default=None,
        ge=1,
        description="1-based step index where live execution resumed from the parent run.",
    )
    total_steps: int = Field(default=0, ge=0, description="Total number of steps in this run.")
    total_tokens: int = Field(default=0, ge=0, description="Cumulative tokens across all steps.")
    total_cost_usd: float = Field(
        default=0.0,
        ge=0.0,
        description="Cumulative cost in USD across all steps.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="User-defined tags for filtering and grouping runs.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary run-level metadata.",
    )
    error: str | None = Field(
        default=None,
        description="Top-level error message if the run terminated with an unhandled failure.",
    )
    steps: list[StepRecord] = Field(
        default_factory=list,
        description="Ordered list of steps belonging to this run.",
    )


class FieldChange(BaseModel):
    """A single field-level difference between two corresponding steps."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(min_length=1, description="Dot-path or name of the changed field.")
    before: Any = Field(default=None, description="Value in run A.")
    after: Any = Field(default=None, description="Value in run B.")


class StepDiff(BaseModel):
    """Comparison result for a single step index between two runs."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=1, description="1-based step index being compared.")
    status: Literal["unchanged", "modified", "added", "removed"] = Field(
        description="Diff classification for this step.",
    )
    step_a_name: str | None = Field(default=None, description="Step name in run A, if present.")
    step_b_name: str | None = Field(default=None, description="Step name in run B, if present.")
    step_a_kind: StepKind | None = Field(
        default=None,
        description="Step kind in run A, if present.",
    )
    step_b_kind: StepKind | None = Field(
        default=None,
        description="Step kind in run B, if present.",
    )
    changes: list[FieldChange] = Field(
        default_factory=list,
        description="Detailed field-level differences for modified steps.",
    )


class RunDiff(BaseModel):
    """Structured diff comparing two agent runs step-by-step and by resource deltas."""

    model_config = ConfigDict(extra="forbid")

    run_a_id: str = Field(min_length=1, description="Baseline run identifier.")
    run_b_id: str = Field(min_length=1, description="Comparison run identifier.")
    first_diverging_step: int | None = Field(
        default=None,
        ge=1,
        description="1-based index of the first step that differs, or None if identical.",
    )
    step_diffs: list[StepDiff] = Field(
        default_factory=list,
        description="Per-step diff entries ordered by step_index.",
    )
    token_delta: int = Field(
        default=0,
        description="Difference in total tokens (run_b - run_a).",
    )
    cost_delta_usd: float = Field(
        default=0.0,
        description="Difference in total USD cost (run_b - run_a).",
    )
    duration_delta_ms: float = Field(
        default=0.0,
        description="Difference in total duration in milliseconds (run_b - run_a).",
    )
    identical: bool = Field(
        default=True,
        description="True when no step differences were detected.",
    )


class CheckContract(BaseModel):
    """Budget and behavioral assertions evaluated against a recorded agent run."""

    model_config = ConfigDict(extra="forbid")

    max_steps: int | None = Field(
        default=None,
        ge=0,
        description="Maximum allowed number of steps.",
    )
    max_duration_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Maximum allowed total run duration in milliseconds.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Maximum allowed total token count.",
    )
    max_cost_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="Maximum allowed total cost in US dollars.",
    )
    required_tools: list[str] = Field(
        default_factory=list,
        description="Tool step names that must appear at least once in the run.",
    )
    forbidden_tools: list[str] = Field(
        default_factory=list,
        description="Tool step names that must not appear in the run.",
    )
    allowed_statuses: list[RunStatus] = Field(
        default_factory=lambda: [RunStatus.COMPLETED, RunStatus.REPLAYED],
        description="Permitted terminal statuses for the run.",
    )


class CheckViolation(BaseModel):
    """A single failed assertion produced while evaluating a CheckContract."""

    model_config = ConfigDict(extra="forbid")

    rule: str = Field(min_length=1, description="Machine-readable name of the violated rule.")
    expected: Any = Field(description="Contract constraint or expected value.")
    actual: Any = Field(description="Observed value from the run.")
    message: str = Field(min_length=1, description="Human-readable explanation of the violation.")


class CheckResult(BaseModel):
    """Outcome of evaluating a CheckContract against a specific run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, description="Identifier of the checked run.")
    passed: bool = Field(description="True when zero violations were found.")
    violations: list[CheckViolation] = Field(
        default_factory=list,
        description="List of contract violations, empty when passed is True.",
    )


class AgentPdbConfig(BaseModel):
    """Runtime configuration for agent-pdb storage, redaction, and local Web UI."""

    model_config = ConfigDict(extra="forbid")

    trace_dir: str = Field(
        default=".agent_pdb",
        min_length=1,
        description="Directory where local trace databases and artifacts are stored.",
    )
    db_name: str = Field(
        default="traces.sqlite",
        min_length=1,
        description="SQLite database filename inside trace_dir.",
    )
    redact_secrets: bool = Field(
        default=True,
        description="Enable automatic secret redaction before persistence and export.",
    )
    custom_redaction_patterns: list[str] = Field(
        default_factory=list,
        description="Additional regular expressions whose matches are redacted.",
    )
    extra_redaction_patterns: list[str] = Field(
        default_factory=list,
        description="Extra regular expressions whose matches are redacted.",
    )
    default_host: str = Field(
        default="127.0.0.1",
        min_length=1,
        description="Default bind host for the offline Web UI (localhost-only by default).",
    )
    default_port: int = Field(
        default=8765,
        ge=1,
        le=65535,
        description="Default TCP port for the offline Web UI.",
    )

    @field_validator("custom_redaction_patterns", "extra_redaction_patterns")
    @classmethod
    def _validate_redaction_patterns(cls, patterns: list[str]) -> list[str]:
        """Validate that every configured redaction regex compiles cleanly."""
        validated: list[str] = []
        for idx, pattern in enumerate(patterns):
            if not pattern:
                raise ValueError(f"Redaction regex pattern at index {idx} must not be empty.")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"Invalid redaction regex pattern at index {idx} ({pattern!r}): {exc}"
                ) from exc
            validated.append(pattern)
        return validated

    @property
    def all_redaction_patterns(self) -> tuple[str, ...]:
        """Return all configured custom and extra redaction regex patterns in order."""
        return tuple(
            dict.fromkeys((*self.custom_redaction_patterns, *self.extra_redaction_patterns))
        )

    @property
    def db_path(self) -> Path:
        """Return the resolved path to the SQLite trace database file."""
        return Path(self.trace_dir) / self.db_name


def _serialize_bytes(raw: bytes) -> dict[str, Any]:
    """Encode raw bytes into a bounded, JSON-safe dictionary."""
    truncated = len(raw) > _MAX_BYTES_INLINE
    payload = raw[:_MAX_BYTES_INLINE]
    result: dict[str, Any] = {
        "__type__": "bytes",
        "encoding": "base64",
        "length": len(raw),
        "data": base64.b64encode(payload).decode("ascii"),
    }
    if truncated:
        result["truncated"] = True
    return result


def _safe_repr(value: Any) -> str:
    """Return repr(value) without ever raising an exception."""
    try:
        return repr(value)
    except Exception:
        return f"<unserializable {type(value).__qualname__}>"


def _serialize_impl(value: Any, *, depth: int, max_depth: int, seen: set[int]) -> Any:
    """Internal recursive serializer with cycle and depth protection."""
    if value is None or isinstance(value, (bool, int, str)):
        return value

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return value

    if isinstance(value, (bytes, bytearray)):
        return _serialize_bytes(bytes(value))

    if isinstance(value, memoryview):
        return _serialize_bytes(value.tobytes())

    if isinstance(value, (datetime, date, time)):
        return value.isoformat()

    if isinstance(value, UUID):
        return str(value)

    if isinstance(value, Decimal):
        return str(value)

    if isinstance(value, os.PathLike):
        fspath = os.fspath(value)
        return fspath.decode("utf-8", errors="replace") if isinstance(fspath, bytes) else fspath

    if isinstance(value, Enum):
        return _serialize_impl(value.value, depth=depth, max_depth=max_depth, seen=seen)

    if isinstance(value, BaseException):
        return {
            "__type__": type(value).__qualname__,
            "message": str(value),
        }

    obj_id = id(value)
    if obj_id in seen:
        return "<circular reference>"

    if depth >= max_depth:
        return "<max depth exceeded>"

    if isinstance(value, BaseModel):
        seen.add(obj_id)
        try:
            dumped = {
                field_name: getattr(value, field_name) for field_name in type(value).model_fields
            }
            if value.model_extra:
                dumped.update(value.model_extra)
            return {
                str(k): _serialize_impl(v, depth=depth + 1, max_depth=max_depth, seen=seen)
                for k, v in dumped.items()
            }
        finally:
            seen.discard(obj_id)

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        seen.add(obj_id)
        try:
            return {
                f.name: _serialize_impl(
                    getattr(value, f.name),
                    depth=depth + 1,
                    max_depth=max_depth,
                    seen=seen,
                )
                for f in dataclasses.fields(value)
            }
        finally:
            seen.discard(obj_id)

    if isinstance(value, Mapping):
        seen.add(obj_id)
        try:
            return {
                str(k): _serialize_impl(v, depth=depth + 1, max_depth=max_depth, seen=seen)
                for k, v in value.items()
            }
        finally:
            seen.discard(obj_id)

    if isinstance(value, (set, frozenset)):
        seen.add(obj_id)
        try:
            serialized_items = [
                _serialize_impl(item, depth=depth + 1, max_depth=max_depth, seen=seen)
                for item in value
            ]
            return sorted(serialized_items, key=_safe_repr)
        finally:
            seen.discard(obj_id)

    if isinstance(value, Sequence):
        seen.add(obj_id)
        try:
            return [
                _serialize_impl(item, depth=depth + 1, max_depth=max_depth, seen=seen)
                for item in value
            ]
        finally:
            seen.discard(obj_id)

    return _safe_repr(value)


def safe_serialize(value: Any, max_depth: int = 12) -> Any:
    """Convert an arbitrary Python value into a strictly JSON-serializable structure.

    Handles primitives, non-finite floats, bytes, datetimes, UUIDs, Paths, Decimals,
    Enums, Pydantic v2 models, dataclasses, mappings, sets, sequences, exceptions,
    arbitrary custom objects, deeply nested structures, and circular references without
    raising serialization errors.

    Args:
        value: Arbitrary Python object to convert.
        max_depth: Maximum nesting depth before substituting ``"<max depth exceeded>"``.

    Returns:
        A JSON-serializable Python object (``None``, ``bool``, ``int``, ``float``,
        ``str``, ``list``, or ``dict[str, Any]``).
    """
    return _serialize_impl(value, depth=0, max_depth=max(0, max_depth), seen=set())
