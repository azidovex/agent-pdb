"""Shared pytest fixtures for the agent-pdb test suite."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent_pdb.models import (
    AgentPdbConfig,
    RunRecord,
    RunStatus,
    StepKind,
    StepRecord,
    TokenUsage,
)


@pytest.fixture
def tmp_trace_dir(tmp_path: Path) -> Path:
    """Return an isolated temporary directory for trace storage."""
    trace_dir = tmp_path / ".agent_pdb"
    trace_dir.mkdir(parents=True, exist_ok=True)
    return trace_dir


@pytest.fixture
def sample_config(tmp_trace_dir: Path) -> AgentPdbConfig:
    """Return an AgentPdbConfig pointing at the temporary trace directory."""
    return AgentPdbConfig(trace_dir=str(tmp_trace_dir))


@pytest.fixture
def sample_token_usage() -> TokenUsage:
    """Return a typical TokenUsage instance."""
    return TokenUsage(prompt_tokens=120, completion_tokens=45, cost_usd=0.0025)


@pytest.fixture
def make_step() -> Callable[..., StepRecord]:
    """Factory fixture for creating valid StepRecord instances with sensible defaults."""

    def _factory(
        *,
        step_index: int = 1,
        run_id: str = "run-001",
        kind: StepKind = StepKind.TOOL,
        name: str = "search_docs",
        duration_ms: float = 12.5,
        input_data: Any = None,
        output_data: Any = None,
        state_snapshot: dict[str, Any] | None = None,
        error: str | None = None,
        error_type: str | None = None,
        tokens: TokenUsage | None = None,
        metadata: dict[str, Any] | None = None,
        replayed: bool = False,
    ) -> StepRecord:
        return StepRecord(
            step_index=step_index,
            run_id=run_id,
            kind=kind,
            name=name,
            started_at=datetime(2026, 1, 15, 12, 0, step_index % 60, tzinfo=UTC),
            duration_ms=duration_ms,
            input_data=input_data if input_data is not None else {"query": "agent-pdb"},
            output_data=output_data if output_data is not None else {"hits": 3},
            state_snapshot=state_snapshot,
            error=error,
            error_type=error_type,
            tokens=tokens,
            metadata=metadata or {},
            replayed=replayed,
        )

    return _factory


@pytest.fixture
def make_run(make_step: Callable[..., StepRecord]) -> Callable[..., RunRecord]:
    """Factory fixture for creating valid RunRecord instances with optional steps."""

    def _factory(
        *,
        run_id: str = "run-001",
        name: str = "support-agent",
        status: RunStatus = RunStatus.COMPLETED,
        duration_ms: float = 250.0,
        parent_run_id: str | None = None,
        fork_from_step: int | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        error: str | None = None,
        steps: list[StepRecord] | None = None,
    ) -> RunRecord:
        resolved_steps = (
            steps
            if steps is not None
            else [
                make_step(
                    step_index=1,
                    run_id=run_id,
                    kind=StepKind.LLM,
                    name="gpt-4o-mini",
                    tokens=TokenUsage(prompt_tokens=100, completion_tokens=40, cost_usd=0.001),
                ),
                make_step(
                    step_index=2,
                    run_id=run_id,
                    kind=StepKind.TOOL,
                    name="lookup_order",
                ),
            ]
        )
        total_tokens = sum(s.tokens.total_tokens for s in resolved_steps if s.tokens is not None)
        total_cost = sum(s.tokens.cost_usd for s in resolved_steps if s.tokens is not None)
        return RunRecord(
            run_id=run_id,
            name=name,
            status=status,
            started_at=datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC),
            ended_at=datetime(2026, 1, 15, 12, 0, 1, tzinfo=UTC),
            duration_ms=duration_ms,
            parent_run_id=parent_run_id,
            fork_from_step=fork_from_step,
            total_steps=len(resolved_steps),
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            tags=tags or [],
            metadata=metadata or {},
            error=error,
            steps=resolved_steps,
        )

    return _factory
