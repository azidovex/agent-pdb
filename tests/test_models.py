"""Unit and property-based tests for agent_pdb.models and safe_serialize."""

from __future__ import annotations

import base64
import dataclasses
import json
import math
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

import agent_pdb
from agent_pdb.models import (
    AgentPdbConfig,
    CheckContract,
    CheckResult,
    CheckViolation,
    FieldChange,
    RunDiff,
    RunRecord,
    RunStatus,
    StepDiff,
    StepKind,
    StepRecord,
    TokenUsage,
    safe_serialize,
)

# ---------------------------------------------------------------------------
# Public package exports
# ---------------------------------------------------------------------------


def test_public_exports_match_models() -> None:
    """Top-level package re-exports all core models, safe_serialize, and __version__."""
    assert agent_pdb.__version__ == "0.1.0"
    assert agent_pdb.RunRecord is RunRecord
    assert agent_pdb.StepRecord is StepRecord
    assert agent_pdb.safe_serialize is safe_serialize


# ---------------------------------------------------------------------------
# Enum & TokenUsage tests
# ---------------------------------------------------------------------------


def test_step_kind_and_run_status_values() -> None:
    """StrEnums serialize to expected lowercase wire values."""
    assert [k.value for k in StepKind] == ["llm", "tool", "state", "error", "agent"]
    assert [s.value for s in RunStatus] == ["running", "completed", "failed", "replayed"]
    assert str(StepKind.LLM) == "llm"
    assert str(RunStatus.COMPLETED) == "completed"


def test_token_usage_auto_computes_total_tokens() -> None:
    """total_tokens is derived from prompt + completion when omitted or zero."""
    usage = TokenUsage(prompt_tokens=150, completion_tokens=50, cost_usd=0.004)
    assert usage.total_tokens == 200
    assert usage.cost_usd == pytest.approx(0.004)

    only_prompt = TokenUsage(prompt_tokens=42)
    assert only_prompt.total_tokens == 42

    only_completion = TokenUsage(completion_tokens=17)
    assert only_completion.total_tokens == 17

    zeros = TokenUsage()
    assert zeros.total_tokens == 0
    assert zeros.cost_usd == 0.0


def test_token_usage_preserves_explicit_total_tokens() -> None:
    """Explicit non-zero total_tokens (e.g. including cached/reasoning tokens) is kept."""
    usage = TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=150)
    assert usage.total_tokens == 150


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prompt_tokens": -1},
        {"completion_tokens": -1},
        {"total_tokens": -1},
        {"cost_usd": -0.01},
        {"unexpected": 123},
    ],
)
def test_token_usage_validation_rejects_invalid(kwargs: dict[str, Any]) -> None:
    """Negative counts/costs and extra fields are rejected."""
    with pytest.raises(ValidationError):
        TokenUsage(**kwargs)


# ---------------------------------------------------------------------------
# StepRecord & RunRecord tests
# ---------------------------------------------------------------------------


def test_step_record_defaults_and_roundtrip(sample_token_usage: TokenUsage) -> None:
    """StepRecord populates UTC timestamp, defaults, and round-trips through JSON."""
    step = StepRecord(
        step_index=1,
        run_id="run-abc",
        kind=StepKind.LLM,
        name="claude-3-7-sonnet",
        input_data={"prompt": "hi"},
        output_data={"text": "hello"},
        state_snapshot={"turn": 1},
        tokens=sample_token_usage,
        metadata={"provider": "anthropic"},
    )
    assert step.started_at.tzinfo == UTC
    assert step.duration_ms == 0.0
    assert step.replayed is False
    assert step.error is None
    assert step.error_type is None

    dumped = step.model_dump_json()
    restored = StepRecord.model_validate_json(dumped)
    assert restored == step


@pytest.mark.parametrize(
    "kwargs",
    [
        {"step_index": 0, "run_id": "r1", "kind": StepKind.TOOL, "name": "t"},
        {"step_index": 1, "run_id": "", "kind": StepKind.TOOL, "name": "t"},
        {"step_index": 1, "run_id": "r1", "kind": StepKind.TOOL, "name": ""},
        {"step_index": 1, "run_id": "r1", "kind": StepKind.TOOL, "name": "t", "duration_ms": -1.0},
        {"step_index": 1, "run_id": "r1", "kind": StepKind.TOOL, "name": "t", "extra_field": True},
    ],
)
def test_step_record_validation_rejects_invalid(kwargs: dict[str, Any]) -> None:
    """StepRecord enforces step_index >= 1, non-empty strings, non-negative duration, no extras."""
    with pytest.raises(ValidationError):
        StepRecord(**kwargs)


def test_run_record_defaults_lineage_and_roundtrip(make_run: Callable[..., RunRecord]) -> None:
    """RunRecord defaults, fork lineage fields, and JSON round-trip work cleanly."""
    minimal = RunRecord(run_id="r-min", name="minimal")
    assert minimal.status == RunStatus.RUNNING
    assert minimal.started_at.tzinfo == UTC
    assert minimal.ended_at is None
    assert minimal.parent_run_id is None
    assert minimal.fork_from_step is None
    assert minimal.steps == []
    assert minimal.tags == []

    forked = make_run(
        run_id="r-child",
        status=RunStatus.REPLAYED,
        parent_run_id="r-parent",
        fork_from_step=2,
        tags=["ci", "replay"],
    )
    restored = RunRecord.model_validate_json(forked.model_dump_json())
    assert restored == forked
    assert restored.parent_run_id == "r-parent"
    assert restored.fork_from_step == 2
    assert len(restored.steps) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"run_id": "", "name": "agent"},
        {"run_id": "r1", "name": ""},
        {"run_id": "r1", "name": "agent", "duration_ms": -0.5},
        {"run_id": "r1", "name": "agent", "fork_from_step": 0},
        {"run_id": "r1", "name": "agent", "total_steps": -1},
        {"run_id": "r1", "name": "agent", "total_tokens": -1},
        {"run_id": "r1", "name": "agent", "total_cost_usd": -0.1},
        {"run_id": "r1", "name": "agent", "bogus": 1},
    ],
)
def test_run_record_validation_rejects_invalid(kwargs: dict[str, Any]) -> None:
    """RunRecord enforces non-empty identifiers, non-negative metrics, fork >= 1, extra=forbid."""
    with pytest.raises(ValidationError):
        RunRecord(**kwargs)


# ---------------------------------------------------------------------------
# Diff, Check, and Config models
# ---------------------------------------------------------------------------


def test_diff_models_roundtrip_and_constraints() -> None:
    """FieldChange, StepDiff, and RunDiff serialize and validate properly."""
    change = FieldChange(field="output_data.status", before="error", after="ok")
    step_diff = StepDiff(
        step_index=3,
        status="modified",
        step_a_name="charge_card",
        step_b_name="charge_card",
        step_a_kind=StepKind.TOOL,
        step_b_kind=StepKind.TOOL,
        changes=[change],
    )
    run_diff = RunDiff(
        run_a_id="run-a",
        run_b_id="run-b",
        first_diverging_step=3,
        step_diffs=[step_diff],
        token_delta=-42,
        cost_delta_usd=-0.0012,
        duration_delta_ms=15.5,
        identical=False,
    )
    assert RunDiff.model_validate_json(run_diff.model_dump_json()) == run_diff

    with pytest.raises(ValidationError):
        FieldChange(field="", before=1, after=2)
    with pytest.raises(ValidationError):
        StepDiff(step_index=1, status="invalid_status")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RunDiff(run_a_id="a", run_b_id="b", first_diverging_step=0)
    with pytest.raises(ValidationError):
        RunDiff(run_a_id="a", run_b_id="b", extra_key=1)  # type: ignore[call-arg]


def test_check_models_defaults_and_constraints() -> None:
    """CheckContract defaults, CheckViolation, and CheckResult validate properly."""
    contract = CheckContract(
        max_steps=10,
        max_duration_ms=5000.0,
        max_tokens=4000,
        max_cost_usd=0.25,
        required_tools=["search"],
        forbidden_tools=["drop_table"],
    )
    assert contract.allowed_statuses == [RunStatus.COMPLETED, RunStatus.REPLAYED]

    violation = CheckViolation(
        rule="max_steps",
        expected=10,
        actual=14,
        message="Run executed 14 steps (max allowed: 10)",
    )
    result = CheckResult(run_id="run-1", passed=False, violations=[violation])
    assert CheckResult.model_validate_json(result.model_dump_json()) == result

    with pytest.raises(ValidationError):
        CheckContract(max_steps=-1)
    with pytest.raises(ValidationError):
        CheckContract(max_cost_usd=-0.01)
    with pytest.raises(ValidationError):
        CheckViolation(rule="", expected=1, actual=2, message="bad")
    with pytest.raises(ValidationError):
        CheckResult(run_id="", passed=True)


def test_agent_pdb_config_defaults_and_db_path() -> None:
    """AgentPdbConfig defaults to localhost-only, redaction on, and resolves db_path."""
    cfg = AgentPdbConfig()
    assert cfg.trace_dir == ".agent_pdb"
    assert cfg.db_name == "traces.sqlite"
    assert cfg.redact_secrets is True
    assert cfg.custom_redaction_patterns == []
    assert cfg.default_host == "127.0.0.1"
    assert cfg.default_port == 8765
    assert cfg.db_path == Path(".agent_pdb") / "traces.sqlite"

    custom = AgentPdbConfig(trace_dir="/tmp/custom_traces", db_name="ci.sqlite", default_port=9000)
    assert custom.db_path == Path("/tmp/custom_traces/ci.sqlite")

    with pytest.raises(ValidationError):
        AgentPdbConfig(default_port=0)
    with pytest.raises(ValidationError):
        AgentPdbConfig(default_port=65536)
    with pytest.raises(ValidationError):
        AgentPdbConfig(trace_dir="")
    with pytest.raises(ValidationError):
        AgentPdbConfig(unknown_option=True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# safe_serialize unit tests
# ---------------------------------------------------------------------------


def test_safe_serialize_primitives_and_non_finite_floats() -> None:
    """Primitives pass through; NaN and +/-Inf convert to strings so JSON is strict."""
    assert safe_serialize(None) is None
    assert safe_serialize(True) is True
    assert safe_serialize(False) is False
    assert safe_serialize(42) == 42
    assert safe_serialize(3.14) == pytest.approx(3.14)
    assert safe_serialize("hello") == "hello"

    assert safe_serialize(float("nan")) == "nan"
    assert safe_serialize(float("inf")) == "inf"
    assert safe_serialize(float("-inf")) == "-inf"
    # Verify strict JSON compatibility
    json.dumps(safe_serialize([float("nan"), float("inf"), float("-inf")]), allow_nan=False)


def test_safe_serialize_bytes_bytearray_memoryview_and_truncation() -> None:
    """Binary payloads serialize to bounded base64 dicts with truncation flag over 64 KiB."""
    small = b"hello\x00world"
    expected_b64 = base64.b64encode(small).decode("ascii")

    for binary_obj in (small, bytearray(small), memoryview(small)):
        serialized = safe_serialize(binary_obj)
        assert serialized == {
            "__type__": "bytes",
            "encoding": "base64",
            "length": len(small),
            "data": expected_b64,
        }
        assert "truncated" not in serialized

    exact_limit = b"x" * 65_536
    serialized_exact = safe_serialize(exact_limit)
    assert serialized_exact["length"] == 65_536
    assert "truncated" not in serialized_exact

    oversized = b"a" * 65_536 + b"b" * 100
    serialized_over = safe_serialize(oversized)
    assert serialized_over["length"] == 65_636
    assert serialized_over["truncated"] is True
    assert base64.b64decode(serialized_over["data"]) == b"a" * 65_536


def test_safe_serialize_datetime_uuid_decimal_path_enum_exception() -> None:
    """Standard library rich types convert cleanly to JSON-safe representations."""
    dt = datetime(2026, 6, 1, 15, 30, 45, tzinfo=UTC)
    d = date(2026, 6, 1)
    t = time(15, 30, 45)
    uid = UUID("12345678-1234-5678-1234-567812345678")
    dec = Decimal("19.995")
    path = Path("/var/log/agent.log")

    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"/tmp/bytes\xffpath"

    class _Color(Enum):
        RED = 1
        NESTED = ("r", "g", "b")

    assert safe_serialize(dt) == "2026-06-01T15:30:45+00:00"
    assert safe_serialize(d) == "2026-06-01"
    assert safe_serialize(t) == "15:30:45"
    assert safe_serialize(uid) == "12345678-1234-5678-1234-567812345678"
    assert safe_serialize(dec) == "19.995"
    assert safe_serialize(path) == "/var/log/agent.log"
    assert safe_serialize(_BytesPath()) == "/tmp/bytes\ufffdpath"
    assert safe_serialize(_Color.RED) == 1
    assert safe_serialize(_Color.NESTED) == ["r", "g", "b"]
    assert safe_serialize(StepKind.TOOL) == "tool"
    assert safe_serialize(ValueError("bad input")) == {
        "__type__": "ValueError",
        "message": "bad input",
    }


def test_safe_serialize_pydantic_dataclass_mapping_sets_sequences() -> None:
    """Nested Pydantic models (including extra fields), dataclasses, mappings, sets, sequences."""

    class _FlexibleModel(BaseModel):
        model_config = ConfigDict(extra="allow")
        label: str

    @dataclasses.dataclass
    class _Item:
        name: str
        tags: set[str]

    class _CustomMapping(Mapping[Any, Any]):
        def __init__(self, data: dict[Any, Any]) -> None:
            self._data = data

        def __getitem__(self, key: Any) -> Any:
            return self._data[key]

        def __iter__(self) -> Iterator[Any]:
            return iter(self._data)

        def __len__(self) -> int:
            return len(self._data)

    payload = {
        "model": _FlexibleModel(label="ok", extra_set=frozenset({3, 1, 2})),  # type: ignore[call-arg]
        "strict_model": TokenUsage(prompt_tokens=5, completion_tokens=3),
        "dataclass": _Item(name="widget", tags={"z", "a", "m"}),
        "dataclass_type": _Item,
        "mapping": _CustomMapping({1: "one", "two": (10, 20)}),
        "mixed_set": {1, "a", 2},
    }

    serialized = safe_serialize(payload)
    assert serialized["model"] == {"label": "ok", "extra_set": [1, 2, 3]}
    assert serialized["strict_model"] == {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "total_tokens": 8,
        "cost_usd": 0.0,
    }
    assert serialized["dataclass"] == {"name": "widget", "tags": ["a", "m", "z"]}
    assert isinstance(serialized["dataclass_type"], str)
    assert serialized["mapping"] == {"1": "one", "two": [10, 20]}
    assert serialized["mixed_set"] == ["a", 1, 2]
    json.dumps(serialized, allow_nan=False)


def test_safe_serialize_custom_objects_and_broken_repr() -> None:
    """Custom objects fall back to repr(), and broken __repr__ never raises."""

    class _Friendly:
        def __repr__(self) -> str:
            return "Friendly(ok)"

    class _Hostile:
        def __repr__(self) -> str:
            raise RuntimeError("boom in repr")

    assert safe_serialize(_Friendly()) == "Friendly(ok)"
    hostile_out = safe_serialize(_Hostile())
    assert hostile_out.startswith("<unserializable ")
    assert "_Hostile" in hostile_out


def test_safe_serialize_circular_references_and_shared_dag_nodes() -> None:
    """Cycles become '<circular reference>'; shared non-cyclic references serialize fully."""
    cyclic_list: list[Any] = [1]
    cyclic_list.append(cyclic_list)
    assert safe_serialize(cyclic_list) == [1, "<circular reference>"]

    cyclic_dict: dict[str, Any] = {"a": 1}
    cyclic_dict["self"] = cyclic_dict
    assert safe_serialize(cyclic_dict) == {"a": 1, "self": "<circular reference>"}

    # Mutual cycle A -> B -> A
    node_a: dict[str, Any] = {}
    node_b: dict[str, Any] = {"a": node_a}
    node_a["b"] = node_b
    assert safe_serialize(node_a) == {"b": {"a": "<circular reference>"}}

    # Shared non-cyclic object referenced twice (DAG) must NOT be flagged as circular
    shared = {"k": "v"}
    dag = [shared, shared]
    assert safe_serialize(dag) == [{"k": "v"}, {"k": "v"}]


def test_safe_serialize_max_depth() -> None:
    """Deeply nested structures stop at max_depth and clamp negative max_depth to 0."""
    nested: dict[str, Any] = {"level": 4}
    for lvl in (3, 2, 1):
        nested = {"level": lvl, "child": nested}

    shallow = safe_serialize(nested, max_depth=2)
    assert shallow == {
        "level": 1,
        "child": {
            "level": 2,
            "child": "<max depth exceeded>",
        },
    }

    assert safe_serialize({"a": 1}, max_depth=0) == "<max depth exceeded>"
    assert safe_serialize({"a": 1}, max_depth=-5) == "<max depth exceeded>"
    # Primitives at depth 0 still serialize directly
    assert safe_serialize("scalar", max_depth=0) == "scalar"


def test_safe_serialize_unicode_and_emoji() -> None:
    """Unicode scripts, combining characters, and multi-codepoint emoji round-trip cleanly."""
    payload = {
        "emoji": "🐛🔍🚀👩‍💻",
        "cjk": "日本語テスト",
        "arabic": "مرحبا بالعالم",
        "rtl_and_null": "a\x00b\u200dc",
    }
    serialized = safe_serialize(payload)
    assert serialized == payload
    encoded = json.dumps(serialized, allow_nan=False)
    assert json.loads(encoded) == payload


# ---------------------------------------------------------------------------
# Hypothesis property-based tests for safe_serialize
# ---------------------------------------------------------------------------


_leaf_values = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10**18), max_value=10**18),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=50),
    st.binary(max_size=128),
    st.datetimes(timezones=st.just(UTC)),
    st.dates(),
    st.times(),
    st.uuids(),
    st.decimals(allow_nan=False, allow_infinity=False),
    st.sampled_from(list(StepKind)),
)

_arbitrary_values = st.recursive(
    _leaf_values,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.tuples(children, children),
        st.sets(st.one_of(st.integers(), st.text(max_size=10)), max_size=5),
        st.frozensets(st.integers(), max_size=5),
        st.dictionaries(st.text(max_size=10), children, max_size=5),
    ),
    max_leaves=25,
)


def _assert_strict_json_types(value: Any) -> None:
    """Recursively verify value contains only strict JSON types (no NaN/Inf)."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        assert math.isfinite(value)
        return
    if isinstance(value, list):
        for item in value:
            _assert_strict_json_types(item)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            assert isinstance(k, str)
            _assert_strict_json_types(v)
        return
    pytest.fail(f"Unexpected non-JSON type produced by safe_serialize: {type(value)!r}")


@settings(max_examples=100, deadline=None)
@given(value=_arbitrary_values, max_depth=st.integers(min_value=0, max_value=15))
def test_safe_serialize_property_always_strict_json(value: Any, max_depth: int) -> None:
    """For any nested Python value and depth limit, safe_serialize emits strict JSON."""
    serialized = safe_serialize(value, max_depth=max_depth)
    _assert_strict_json_types(serialized)
    encoded = json.dumps(serialized, allow_nan=False)
    assert isinstance(encoded, str)
