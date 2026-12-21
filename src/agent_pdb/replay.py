"""Deterministic time-travel replay engine for agent runs."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from agent_pdb.models import RunRecord, StepKind, StepRecord
from agent_pdb.recorder import AgentSession, ReplayResolution, _aggregate_stream_chunks
from agent_pdb.store import TraceStore, TraceStoreError


class ReplayError(Exception):
    """Raised when a replay request is invalid or diverges from its recorded prefix."""


class ReplayContext:
    """State holder driving deterministic step mocking during a replay session.

    For steps ``1..fork_from_step - 1`` (and for ``fork_from_step`` when explicitly
    overridden), :meth:`should_mock` returns ``True`` so decorated tools and LLMs
    never execute their real bodies.
    """

    def __init__(
        self,
        parent_run: RunRecord,
        *,
        fork_from_step: int,
        overrides: Mapping[int, Any] | None = None,
        strict_match: bool = True,
    ) -> None:
        """Initialize a replay context backed by ``parent_run``."""
        self._parent_run = parent_run
        self._fork_from_step = fork_from_step
        self._overrides: dict[int, Any] = dict(overrides) if overrides is not None else {}
        self._strict_match = strict_match
        self._steps_by_index: dict[int, StepRecord] = {
            step.step_index: step for step in parent_run.steps
        }

    @property
    def parent_run(self) -> RunRecord:
        """Return the parent :class:`RunRecord` being replayed."""
        return self._parent_run

    @property
    def fork_from_step(self) -> int:
        """Return the 1-based step index where live execution resumes."""
        return self._fork_from_step

    @property
    def overrides(self) -> dict[int, Any]:
        """Return a copy of the step output overrides."""
        return dict(self._overrides)

    def should_mock(self, step_index: int) -> bool:
        """Return True if ``step_index`` should be served from replay/override without executing."""
        return step_index < self._fork_from_step or step_index in self._overrides

    def resolve_step(
        self,
        step_index: int,
        *,
        kind: StepKind,
        name: str,
    ) -> ReplayResolution:
        """Resolve the mocked output (or recorded error) for ``step_index``.

        Args:
            step_index: 1-based step index currently executing.
            kind: Expected :class:`StepKind` of the invoked step.
            name: Expected step name (tool or LLM name).

        Returns:
            :class:`ReplayResolution` containing the output or error to replay.

        Raises:
            ReplayError: If no parent step exists at ``step_index`` or (when
                ``strict_match=True``) the step kind/name does not match the parent trace.
        """
        parent_step = self._steps_by_index.get(step_index)
        if parent_step is None:
            raise ReplayError(
                f"Cannot replay step {step_index} ('{name}'): "
                f"parent run '{self._parent_run.run_id}' has no step at index {step_index}."
            )

        if self._strict_match and (parent_step.kind != kind or parent_step.name != name):
            raise ReplayError(
                f"Replay divergence at step {step_index}: expected "
                f"{parent_step.kind.value}:'{parent_step.name}' from parent run "
                f"'{self._parent_run.run_id}', but agent invoked {kind.value}:'{name}'."
            )

        raw_nested = parent_step.metadata.get("nested_step_count", 0)
        nested_count = int(raw_nested) if isinstance(raw_nested, int) and raw_nested > 0 else 0
        nested_steps = tuple(
            self._steps_by_index[idx]
            for idx in range(step_index + 1, step_index + 1 + nested_count)
            if idx in self._steps_by_index
        )

        extra_meta: dict[str, Any] = {"replayed_from_step": step_index}
        if nested_count > 0:
            extra_meta["nested_step_count"] = nested_count

        is_stream = bool(parent_step.metadata.get("stream", False))

        if step_index in self._overrides:
            override_val = self._overrides[step_index]
            if is_stream:
                override_chunks: tuple[Any, ...] = (
                    tuple(override_val)
                    if isinstance(override_val, (list, tuple))
                    else (override_val,)
                )
                extra_meta["stream"] = True
                extra_meta["chunks"] = list(override_chunks)
                extra_meta["chunk_count"] = len(override_chunks)
                return ReplayResolution(
                    output_data=_aggregate_stream_chunks(override_chunks),
                    tokens=None,
                    metadata=extra_meta,
                    overridden=True,
                    nested_steps=nested_steps,
                    stream=True,
                    chunks=override_chunks,
                )
            return ReplayResolution(
                output_data=override_val,
                tokens=None,
                metadata=extra_meta,
                overridden=True,
                nested_steps=nested_steps,
            )

        recorded_chunks: tuple[Any, ...] = ()
        if is_stream:
            raw_chunks = parent_step.metadata.get("chunks")
            if isinstance(raw_chunks, list):
                recorded_chunks = tuple(raw_chunks)
            elif parent_step.output_data is not None:
                recorded_chunks = (parent_step.output_data,)
            extra_meta["stream"] = True
            extra_meta["chunks"] = list(recorded_chunks)
            extra_meta["chunk_count"] = len(recorded_chunks)

        return ReplayResolution(
            output_data=parent_step.output_data,
            tokens=parent_step.tokens,
            metadata=extra_meta,
            error=parent_step.error,
            error_type=parent_step.error_type,
            overridden=False,
            nested_steps=nested_steps,
            stream=is_stream,
            chunks=recorded_chunks,
        )


class ReplayEngine:
    """Executes deterministic time-travel replays from any recorded step ``N``.

    Steps ``1..N-1`` are served from the parent run's recorded outputs (or optional
    ``overrides``) with zero real tool or LLM execution. Starting at step ``N``, live
    execution resumes normally and all steps are saved to a linked child run with
    ``parent_run_id`` and ``fork_from_step=N``.
    """

    def __init__(self, store: TraceStore) -> None:
        """Create a :class:`ReplayEngine` bound to a :class:`TraceStore`."""
        self._store = store

    @property
    def store(self) -> TraceStore:
        """Return the underlying :class:`TraceStore`."""
        return self._store

    def _load_and_validate(
        self,
        parent_run_id: str,
        from_step: int,
        overrides: Mapping[int, Any] | None = None,
    ) -> RunRecord:
        """Load the parent run and validate ``from_step`` and override indices."""
        try:
            parent_run = self._store.find_run_by_prefix(parent_run_id, include_steps=True)
        except TraceStoreError as exc:
            raise ReplayError(f"Unable to load parent run '{parent_run_id}': {exc}") from exc

        total_steps = len(parent_run.steps)
        if total_steps == 0:
            raise ReplayError(f"Parent run '{parent_run.run_id}' has no recorded steps to replay.")
        if from_step < 1 or from_step > total_steps:
            raise ReplayError(
                f"from_step={from_step} is out of range for run '{parent_run.run_id}' "
                f"(valid range: 1..{total_steps})."
            )

        if overrides is not None:
            for step_idx in overrides:
                if step_idx < 1 or step_idx > total_steps:
                    raise ReplayError(
                        f"Override step index {step_idx} is out of range for run "
                        f"'{parent_run.run_id}' (valid range: 1..{total_steps})."
                    )

        return parent_run

    def session(
        self,
        parent_run_id: str,
        *,
        from_step: int = 1,
        overrides: Mapping[int, Any] | None = None,
        name: str | None = None,
        tags: list[str] | None = None,
        strict_match: bool = True,
    ) -> AgentSession:
        """Create a replay :class:`AgentSession` context manager forked from ``from_step``.

        Args:
            parent_run_id: Full ID or unique prefix of the parent run to replay.
            from_step: 1-based step index where live execution resumes.
            overrides: Optional mapping of ``{step_index: value}`` output overrides.
            name: Optional name for the child run (defaults to ``"<parent.name> (replay)"``).
            tags: Optional tags for the child run.
            strict_match: When True, verify step kind and name match the parent during replay.

        Returns:
            An :class:`AgentSession` configured with a :class:`ReplayContext`.

        Raises:
            ReplayError: If the parent run is missing or ``from_step`` is out of bounds.
        """
        parent_run = self._load_and_validate(parent_run_id, from_step, overrides)
        ctx = ReplayContext(
            parent_run,
            fork_from_step=from_step,
            overrides=overrides,
            strict_match=strict_match,
        )
        child_name = name if name is not None else f"{parent_run.name} (replay)"
        child_tags = list(tags) if tags is not None else list(parent_run.tags)
        return AgentSession(
            name=child_name,
            store=self._store,
            parent_run_id=parent_run.run_id,
            fork_from_step=from_step,
            tags=child_tags,
            replay_context=ctx,
        )

    def replay(
        self,
        parent_run_id: str,
        agent_fn: Callable[..., Any],
        *,
        from_step: int = 1,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        overrides: Mapping[int, Any] | None = None,
        name: str | None = None,
        tags: list[str] | None = None,
        strict_match: bool = True,
        raise_on_error: bool = True,
    ) -> RunRecord:
        """Replay a synchronous agent function from ``from_step`` and return the child run.

        Args:
            parent_run_id: Full ID or unique prefix of the parent run.
            agent_fn: Callable implementing the agent workflow.
            from_step: 1-based step index where live execution resumes.
            args: Positional arguments forwarded to ``agent_fn``.
            kwargs: Keyword arguments forwarded to ``agent_fn``.
            overrides: Optional mapping of ``{step_index: value}`` output overrides.
            name: Optional name for the child run.
            tags: Optional tags for the child run.
            strict_match: Verify step kind and name match the parent during mocked steps.
            raise_on_error: When True (default), re-raise exceptions from ``agent_fn`` after
                persisting the child run with ``status=RunStatus.FAILED``. When False, return
                the failed child :class:`RunRecord`.

        Returns:
            The finalized child :class:`RunRecord`.

        Raises:
            ReplayError: If the parent run is missing, ``from_step`` is out of bounds, or
                replay diverges during mocked steps.
        """
        replay_session = self.session(
            parent_run_id,
            from_step=from_step,
            overrides=overrides,
            name=name,
            tags=tags,
            strict_match=strict_match,
        )
        call_kwargs = dict(kwargs) if kwargs is not None else {}
        try:
            with replay_session:
                agent_fn(*args, **call_kwargs)
        except ReplayError:
            raise
        except Exception:
            if raise_on_error:
                raise
        return replay_session.run

    async def areplay(
        self,
        parent_run_id: str,
        agent_fn: Callable[..., Awaitable[Any]],
        *,
        from_step: int = 1,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        overrides: Mapping[int, Any] | None = None,
        name: str | None = None,
        tags: list[str] | None = None,
        strict_match: bool = True,
        raise_on_error: bool = True,
    ) -> RunRecord:
        """Replay an asynchronous agent function from ``from_step`` and return the child run.

        Args:
            parent_run_id: Full ID or unique prefix of the parent run.
            agent_fn: Async callable implementing the agent workflow.
            from_step: 1-based step index where live execution resumes.
            args: Positional arguments forwarded to ``agent_fn``.
            kwargs: Keyword arguments forwarded to ``agent_fn``.
            overrides: Optional mapping of ``{step_index: value}`` output overrides.
            name: Optional name for the child run.
            tags: Optional tags for the child run.
            strict_match: Verify step kind and name match the parent during mocked steps.
            raise_on_error: When True (default), re-raise exceptions from ``agent_fn`` after
                persisting the child run with ``status=RunStatus.FAILED``. When False, return
                the failed child :class:`RunRecord`.

        Returns:
            The finalized child :class:`RunRecord`.
        """
        replay_session = self.session(
            parent_run_id,
            from_step=from_step,
            overrides=overrides,
            name=name,
            tags=tags,
            strict_match=strict_match,
        )
        call_kwargs = dict(kwargs) if kwargs is not None else {}
        try:
            async with replay_session:
                await agent_fn(*args, **call_kwargs)
        except ReplayError:
            raise
        except Exception:
            if raise_on_error:
                raise
        return replay_session.run
