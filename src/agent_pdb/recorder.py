"""Context-isolated session recorder, decorators, and lightweight LLM client wrappers."""

from __future__ import annotations

import contextvars
import functools
import inspect
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, ParamSpec, Protocol, TypeVar, overload

from agent_pdb.config import load_config, resolve_db_path
from agent_pdb.models import (
    AgentPdbConfig,
    RunRecord,
    RunStatus,
    StepKind,
    StepRecord,
    TokenUsage,
    safe_serialize,
)
from agent_pdb.store import TraceStore

P = ParamSpec("P")
R = TypeVar("R")


class ReplayedStepError(RuntimeError):
    """Raised during time-travel replay when a replayed step originally failed."""

    def __init__(self, message: str, *, original_error_type: str | None = None) -> None:
        super().__init__(message)
        self.original_error_type = original_error_type


@dataclass(frozen=True, slots=True)
class ReplayResolution:
    """Result of resolving a single mocked step against a parent recording."""

    output_data: Any
    tokens: TokenUsage | None = None
    metadata: dict[str, Any] | None = None
    error: str | None = None
    error_type: str | None = None
    overridden: bool = False
    nested_steps: tuple[StepRecord, ...] = ()
    stream: bool = False
    chunks: tuple[Any, ...] = ()


class ReplayContextProtocol(Protocol):
    """Protocol implemented by :class:`agent_pdb.replay.ReplayContext`."""

    @property
    def fork_from_step(self) -> int:
        """1-based step index where live execution resumes."""
        ...

    def should_mock(self, step_index: int) -> bool:
        """Return True if ``step_index`` should be served from replay/override without executing."""
        ...

    def resolve_step(
        self,
        step_index: int,
        *,
        kind: StepKind,
        name: str,
    ) -> ReplayResolution:
        """Resolve the recorded or overridden outcome for ``step_index``."""
        ...


_current_session: contextvars.ContextVar[AgentSession | None] = contextvars.ContextVar(
    "agent_pdb_current_session",
    default=None,
)


def get_current_session() -> AgentSession | None:
    """Return the active :class:`AgentSession` in the current execution context, or ``None``."""
    return _current_session.get()


def _capture_call_inputs(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Bind call arguments to parameter names and return a JSON-safe dictionary."""
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        items: dict[str, Any] = {}
        for idx, (param_name, value) in enumerate(bound.arguments.items()):
            if (
                idx == 0
                and param_name in ("self", "cls")
                and not isinstance(value, (str, int, float, bool, dict, list, type(None)))
            ):
                continue
            items[param_name] = safe_serialize(value)
        return items
    except (TypeError, ValueError):
        return {
            "args": safe_serialize(list(args)),
            "kwargs": safe_serialize(kwargs),
        }


def _get_attr_or_key(obj: Any, name: str) -> Any:
    """Fetch a key from a mapping or an attribute from an object, returning None if absent."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def extract_token_usage(result: Any) -> TokenUsage | None:
    """Best-effort extraction of :class:`TokenUsage` from common LLM SDK response objects/dicts."""
    if result is None:
        return None
    if isinstance(result, TokenUsage):
        return result

    usage = _get_attr_or_key(result, "usage")
    if usage is None:
        usage = _get_attr_or_key(result, "usage_metadata")

    if usage is not None:
        if isinstance(usage, TokenUsage):
            return usage

        prompt = _get_attr_or_key(usage, "prompt_tokens")
        if prompt is None:
            prompt = _get_attr_or_key(usage, "input_tokens")
        if prompt is None:
            prompt = _get_attr_or_key(usage, "prompt_token_count")

        completion = _get_attr_or_key(usage, "completion_tokens")
        if completion is None:
            completion = _get_attr_or_key(usage, "output_tokens")
        if completion is None:
            completion = _get_attr_or_key(usage, "candidates_token_count")

        total = _get_attr_or_key(usage, "total_tokens")
        if total is None:
            total = _get_attr_or_key(usage, "total_token_count")

        cost = _get_attr_or_key(usage, "cost_usd")
        if any(v is not None for v in (prompt, completion, total, cost)):
            return TokenUsage(
                prompt_tokens=int(prompt or 0),
                completion_tokens=int(completion or 0),
                total_tokens=int(total or 0),
                cost_usd=float(cost or 0.0),
            )

    # Ollama chat response format: {"prompt_eval_count": ..., "eval_count": ...}
    prompt_eval = _get_attr_or_key(result, "prompt_eval_count")
    eval_count = _get_attr_or_key(result, "eval_count")
    if prompt_eval is not None or eval_count is not None:
        return TokenUsage(
            prompt_tokens=int(prompt_eval or 0),
            completion_tokens=int(eval_count or 0),
        )

    return None


class AgentSession:
    """Context-isolated recording session for an agent execution run.

    Uses :mod:`contextvars` so nested and concurrent async/threaded sessions are
    strictly isolated from one another. Works as both a synchronous and asynchronous
    context manager.
    """

    def __init__(
        self,
        name: str = "agent-run",
        *,
        store: TraceStore | None = None,
        db_path: str | Path | None = None,
        run_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        parent_run_id: str | None = None,
        fork_from_step: int | None = None,
        redact_secrets: bool | None = None,
        config: AgentPdbConfig | None = None,
        replay_context: ReplayContextProtocol | None = None,
    ) -> None:
        """Initialize a new recording session.

        Args:
            name: Human-readable name for the agent run.
            store: Existing :class:`TraceStore` to write to. If omitted, one is opened
                automatically and closed when the session exits.
            db_path: Optional path to the SQLite database (ignored if ``store`` is supplied).
            run_id: Optional explicit run ID; defaults to a 16-character hex UUID prefix.
            tags: Optional list of string tags for filtering runs.
            metadata: Optional arbitrary run-level metadata dictionary.
            parent_run_id: Parent run ID when this session is a time-travel replay fork.
            fork_from_step: 1-based step index where live execution resumes during replay.
            redact_secrets: Override secret redaction when creating an internal store.
            config: Optional :class:`AgentPdbConfig` used when creating an internal store.
            replay_context: Internal replay context provided by :class:`ReplayEngine`.
        """
        self._name = name
        self._external_store = store is not None
        self._store = store
        self._db_path = db_path
        self._config = config
        self._redact_secrets = redact_secrets
        self._run_id = run_id if run_id is not None else uuid.uuid4().hex[:16]
        self._tags = list(tags) if tags is not None else []
        self._metadata = dict(metadata) if metadata is not None else {}
        self._parent_run_id = parent_run_id
        self._fork_from_step = fork_from_step
        self._replay_context = replay_context

        self._step_counter = 0
        self._steps: list[StepRecord] = []
        self._token: contextvars.Token[AgentSession | None] | None = None
        self._started_at: datetime = datetime.now(UTC)
        self._start_perf: float = 0.0
        self._run: RunRecord | None = None
        self._active = False

    @property
    def run_id(self) -> str:
        """Return the unique identifier for this session's run."""
        return self._run_id

    @property
    def store(self) -> TraceStore:
        """Return the active :class:`TraceStore` backing this session."""
        if self._store is None:
            raise RuntimeError("AgentSession has not been entered yet.")
        return self._store

    @property
    def steps(self) -> list[StepRecord]:
        """Return a shallow copy of all steps recorded so far in this session."""
        return list(self._steps)

    @property
    def run(self) -> RunRecord:
        """Return the current or finalized :class:`RunRecord` for this session."""
        if self._run is None:
            raise RuntimeError("AgentSession has not been entered yet.")
        return self._run

    @property
    def replay_context(self) -> ReplayContextProtocol | None:
        """Return the active replay context, if this session is replaying a prior run."""
        return self._replay_context

    def _open_store_if_needed(self) -> TraceStore:
        """Ensure a TraceStore is available for this session."""
        if self._store is not None:
            return self._store
        cfg = self._config if self._config is not None else load_config()
        resolved_path: str | Path = (
            self._db_path if self._db_path is not None else resolve_db_path(cfg)
        )
        should_redact = (
            self._redact_secrets if self._redact_secrets is not None else cfg.redact_secrets
        )
        self._store = TraceStore(
            db_path=resolved_path,
            redact_secrets=should_redact,
            custom_redaction_patterns=cfg.custom_redaction_patterns,
        )
        return self._store

    def _start(self) -> AgentSession:
        """Activate the session, persist the initial RUNNING record, and bind contextvar."""
        store = self._open_store_if_needed()
        self._started_at = datetime.now(UTC)
        self._start_perf = time.perf_counter()
        initial_run = RunRecord(
            run_id=self._run_id,
            name=self._name,
            status=RunStatus.RUNNING,
            started_at=self._started_at,
            parent_run_id=self._parent_run_id,
            fork_from_step=self._fork_from_step,
            tags=self._tags,
            metadata=self._metadata,
        )
        self._run = store.create_run(initial_run)
        self._token = _current_session.set(self)
        self._active = True
        return self

    def _finish(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
    ) -> None:
        """Finalize the run record, restore the previous contextvar, and close owned store."""
        if not self._active:
            return
        self._active = False
        if self._token is not None:
            _current_session.reset(self._token)
            self._token = None

        elapsed_ms = max(0.0, (time.perf_counter() - self._start_perf) * 1000.0)
        ended_at = datetime.now(UTC)

        if exc_type is not None:
            status = RunStatus.FAILED
            error_msg = (
                f"{exc_type.__name__}: {exc_val}" if exc_val is not None else exc_type.__name__
            )
        elif self._replay_context is not None:
            status = RunStatus.REPLAYED
            error_msg = None
        else:
            status = RunStatus.COMPLETED
            error_msg = None

        try:
            if self._store is not None:
                self._run = self._store.finalize_run(
                    self._run_id,
                    status=status,
                    ended_at=ended_at,
                    duration_ms=elapsed_ms,
                    error=error_msg,
                )
        finally:
            if not self._external_store and self._store is not None:
                self._store.close()

    def __enter__(self) -> AgentSession:
        """Enter synchronous recording session."""
        return self._start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit synchronous recording session without suppressing exceptions."""
        self._finish(exc_type, exc_val)

    async def __aenter__(self) -> AgentSession:
        """Enter asynchronous recording session."""
        return self._start()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit asynchronous recording session without suppressing exceptions."""
        self._finish(exc_type, exc_val)

    def next_step_index(self) -> int:
        """Increment and return the next 1-based step index for this run."""
        self._step_counter += 1
        return self._step_counter

    def record_step(
        self,
        *,
        kind: StepKind,
        name: str,
        input_data: Any = None,
        output_data: Any = None,
        state_snapshot: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
        error: str | None = None,
        error_type: str | None = None,
        tokens: TokenUsage | None = None,
        metadata: dict[str, Any] | None = None,
        replayed: bool = False,
        step_index: int | None = None,
        started_at: datetime | None = None,
    ) -> StepRecord:
        """Record and persist a single execution step in this session.

        Args:
            kind: Category of step (:class:`StepKind`).
            name: Human-readable step name (tool, model, or state checkpoint name).
            input_data: Step input payload (automatically safe-serialized).
            output_data: Step output payload (automatically safe-serialized).
            state_snapshot: Optional agent state dictionary snapshot.
            duration_ms: Wall-clock duration in milliseconds.
            error: Optional error message if the step raised an exception.
            error_type: Optional exception class name.
            tokens: Optional :class:`TokenUsage` metrics.
            metadata: Optional structured step metadata.
            replayed: True if output was served from a prior recording during replay.
            step_index: Optional explicit 1-based step index; auto-incremented if omitted.
            started_at: Optional UTC start timestamp; defaults to now.

        Returns:
            The persisted :class:`StepRecord`.
        """
        idx = step_index if step_index is not None else self.next_step_index()
        serialized_state = safe_serialize(state_snapshot) if state_snapshot is not None else None
        step = StepRecord(
            step_index=idx,
            run_id=self._run_id,
            kind=kind,
            name=name,
            started_at=started_at if started_at is not None else datetime.now(UTC),
            duration_ms=max(0.0, duration_ms),
            input_data=safe_serialize(input_data),
            output_data=safe_serialize(output_data),
            state_snapshot=serialized_state if isinstance(serialized_state, dict) else None,
            error=error,
            error_type=error_type,
            tokens=tokens,
            metadata=dict(metadata) if metadata is not None else {},
            replayed=replayed,
        )
        persisted = self.store.append_step(step)
        self._steps.append(persisted)
        return persisted

    def snapshot(
        self,
        state: dict[str, Any],
        *,
        name: str = "state_snapshot",
        metadata: dict[str, Any] | None = None,
    ) -> StepRecord:
        """Record an explicit agent state snapshot step.

        During time-travel replay for steps ``1..N-1``, the snapshot step is marked
        with ``replayed=True`` so step numbering stays aligned with the parent run.

        Args:
            state: Dictionary representing the current agent state.
            name: Optional label for the state snapshot.
            metadata: Optional metadata dictionary.

        Returns:
            The persisted :class:`StepRecord`.
        """
        step_index = self.next_step_index()
        is_replayed = self._replay_context is not None and self._replay_context.should_mock(
            step_index
        )
        return self.record_step(
            kind=StepKind.STATE,
            name=name,
            state_snapshot=state,
            metadata=metadata,
            replayed=is_replayed,
            step_index=step_index,
        )

    def _execute_traced_sync(
        self,
        func: Callable[P, R],
        *,
        kind: StepKind,
        step_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token_extractor: Callable[[Any], TokenUsage | None] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> R:
        """Execute (or replay-mock) a synchronous traced function."""
        step_index = self.next_step_index()
        started_at = datetime.now(UTC)
        captured_input = _capture_call_inputs(func, args, kwargs)
        meta = dict(extra_metadata) if extra_metadata is not None else {}

        if self._replay_context is not None and self._replay_context.should_mock(step_index):
            resolution = self._replay_context.resolve_step(
                step_index,
                kind=kind,
                name=step_name,
            )
            if resolution.metadata:
                meta.update(resolution.metadata)
            if resolution.overridden:
                meta["overridden"] = True

            if resolution.error is not None:
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    error=resolution.error,
                    error_type=resolution.error_type,
                    tokens=resolution.tokens,
                    metadata=meta,
                    replayed=True,
                    step_index=step_index,
                    started_at=started_at,
                )
                raise ReplayedStepError(
                    resolution.error,
                    original_error_type=resolution.error_type,
                )

            self.record_step(
                kind=kind,
                name=step_name,
                input_data=captured_input,
                output_data=resolution.output_data,
                tokens=resolution.tokens,
                metadata=meta,
                replayed=True,
                step_index=step_index,
                started_at=started_at,
            )
            self._record_replayed_nested_steps(resolution.nested_steps)
            return resolution.output_data  # type: ignore[no-any-return]

        start_perf = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        except BaseException as exc:
            elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
            nested_count = self._step_counter - step_index
            if nested_count > 0:
                meta["nested_step_count"] = nested_count
            self.record_step(
                kind=kind,
                name=step_name,
                input_data=captured_input,
                duration_ms=elapsed_ms,
                error=str(exc),
                error_type=type(exc).__name__,
                metadata=meta,
                replayed=False,
                step_index=step_index,
                started_at=started_at,
            )
            raise

        elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
        nested_count = self._step_counter - step_index
        if nested_count > 0:
            meta["nested_step_count"] = nested_count
        tokens: TokenUsage | None = None
        if kind == StepKind.LLM:
            tokens = (
                token_extractor(result)
                if token_extractor is not None
                else extract_token_usage(result)
            )
        self.record_step(
            kind=kind,
            name=step_name,
            input_data=captured_input,
            output_data=result,
            duration_ms=elapsed_ms,
            tokens=tokens,
            metadata=meta,
            replayed=False,
            step_index=step_index,
            started_at=started_at,
        )
        return result

    def _record_replayed_nested_steps(self, nested_steps: tuple[StepRecord, ...]) -> None:
        """Record skipped nested child steps as replayed and advance the step counter."""
        for child in nested_steps:
            nested_idx = self.next_step_index()
            self.record_step(
                kind=child.kind,
                name=child.name,
                input_data=child.input_data,
                output_data=child.output_data,
                state_snapshot=child.state_snapshot,
                duration_ms=0.0,
                error=child.error,
                error_type=child.error_type,
                tokens=child.tokens,
                metadata={**child.metadata, "replayed_from_step": child.step_index},
                replayed=True,
                step_index=nested_idx,
            )

    async def _execute_traced_async(
        self,
        func: Callable[P, Any],
        *,
        kind: StepKind,
        step_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token_extractor: Callable[[Any], TokenUsage | None] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Execute (or replay-mock) an asynchronous traced function."""
        step_index = self.next_step_index()
        started_at = datetime.now(UTC)
        captured_input = _capture_call_inputs(func, args, kwargs)
        meta = dict(extra_metadata) if extra_metadata is not None else {}

        if self._replay_context is not None and self._replay_context.should_mock(step_index):
            resolution = self._replay_context.resolve_step(
                step_index,
                kind=kind,
                name=step_name,
            )
            if resolution.metadata:
                meta.update(resolution.metadata)
            if resolution.overridden:
                meta["overridden"] = True

            if resolution.error is not None:
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    error=resolution.error,
                    error_type=resolution.error_type,
                    tokens=resolution.tokens,
                    metadata=meta,
                    replayed=True,
                    step_index=step_index,
                    started_at=started_at,
                )
                raise ReplayedStepError(
                    resolution.error,
                    original_error_type=resolution.error_type,
                )

            self.record_step(
                kind=kind,
                name=step_name,
                input_data=captured_input,
                output_data=resolution.output_data,
                tokens=resolution.tokens,
                metadata=meta,
                replayed=True,
                step_index=step_index,
                started_at=started_at,
            )
            self._record_replayed_nested_steps(resolution.nested_steps)
            return resolution.output_data

        start_perf = time.perf_counter()
        try:
            result = await func(*args, **kwargs)
        except BaseException as exc:
            elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
            nested_count = self._step_counter - step_index
            if nested_count > 0:
                meta["nested_step_count"] = nested_count
            self.record_step(
                kind=kind,
                name=step_name,
                input_data=captured_input,
                duration_ms=elapsed_ms,
                error=str(exc),
                error_type=type(exc).__name__,
                metadata=meta,
                replayed=False,
                step_index=step_index,
                started_at=started_at,
            )
            raise

        elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
        nested_count = self._step_counter - step_index
        if nested_count > 0:
            meta["nested_step_count"] = nested_count
        tokens: TokenUsage | None = None
        if kind == StepKind.LLM:
            tokens = (
                token_extractor(result)
                if token_extractor is not None
                else extract_token_usage(result)
            )
        self.record_step(
            kind=kind,
            name=step_name,
            input_data=captured_input,
            output_data=result,
            duration_ms=elapsed_ms,
            tokens=tokens,
            metadata=meta,
            replayed=False,
            step_index=step_index,
            started_at=started_at,
        )
        return result

    def _execute_traced_sync_gen(
        self,
        func: Callable[P, Iterator[Any]],
        *,
        kind: StepKind,
        step_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token_extractor: Callable[[Any], TokenUsage | None] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Execute (or replay-mock) a synchronous generator function, yielding chunks live."""
        step_index = self.next_step_index()
        started_at = datetime.now(UTC)
        captured_input = _capture_call_inputs(func, args, kwargs)
        meta = dict(extra_metadata) if extra_metadata is not None else {}

        if self._replay_context is not None and self._replay_context.should_mock(step_index):
            resolution = self._replay_context.resolve_step(
                step_index,
                kind=kind,
                name=step_name,
            )
            if resolution.metadata:
                meta.update(resolution.metadata)
            if resolution.overridden:
                meta["overridden"] = True
            replay_chunks = _resolve_replay_chunks(resolution)

            def _replay_gen() -> Iterator[Any]:
                yielded: list[Any] = []
                try:
                    for chunk in replay_chunks:
                        yielded.append(chunk)
                        yield chunk
                    if resolution.error is not None:
                        step_meta = {
                            **meta,
                            "stream": True,
                            "chunks": list(yielded),
                            "chunk_count": len(yielded),
                        }
                        self.record_step(
                            kind=kind,
                            name=step_name,
                            input_data=captured_input,
                            output_data=_aggregate_stream_chunks(yielded) if yielded else None,
                            error=resolution.error,
                            error_type=resolution.error_type,
                            tokens=resolution.tokens,
                            metadata=step_meta,
                            replayed=True,
                            step_index=step_index,
                            started_at=started_at,
                        )
                        raise ReplayedStepError(
                            resolution.error,
                            original_error_type=resolution.error_type,
                        )
                except GeneratorExit:
                    step_meta = {
                        **meta,
                        "stream": True,
                        "chunks": list(yielded),
                        "chunk_count": len(yielded),
                        "stream_closed_early": True,
                    }
                    self.record_step(
                        kind=kind,
                        name=step_name,
                        input_data=captured_input,
                        output_data=_aggregate_stream_chunks(yielded),
                        tokens=resolution.tokens,
                        metadata=step_meta,
                        replayed=True,
                        step_index=step_index,
                        started_at=started_at,
                    )
                    raise

                step_meta = {
                    **meta,
                    "stream": True,
                    "chunks": list(yielded),
                    "chunk_count": len(yielded),
                }
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    output_data=resolution.output_data,
                    tokens=resolution.tokens,
                    metadata=step_meta,
                    replayed=True,
                    step_index=step_index,
                    started_at=started_at,
                )
                self._record_replayed_nested_steps(resolution.nested_steps)

            return _replay_gen()

        start_perf = time.perf_counter()
        raw_gen = func(*args, **kwargs)

        def _live_gen() -> Iterator[Any]:
            chunks: list[Any] = []
            try:
                for chunk in raw_gen:
                    chunks.append(chunk)
                    yield chunk
            except GeneratorExit:
                elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
                aggregated = _aggregate_stream_chunks(chunks)
                tokens = (
                    _extract_stream_tokens(chunks, aggregated, token_extractor)
                    if kind == StepKind.LLM
                    else None
                )
                step_meta = {
                    **meta,
                    "stream": True,
                    "chunks": list(chunks),
                    "chunk_count": len(chunks),
                    "stream_closed_early": True,
                }
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    output_data=aggregated,
                    duration_ms=elapsed_ms,
                    tokens=tokens,
                    metadata=step_meta,
                    replayed=False,
                    step_index=step_index,
                    started_at=started_at,
                )
                raise
            except BaseException as exc:
                elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
                nested_count = self._step_counter - step_index
                step_meta = {
                    **meta,
                    "stream": True,
                    "chunks": list(chunks),
                    "chunk_count": len(chunks),
                }
                if nested_count > 0:
                    step_meta["nested_step_count"] = nested_count
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    output_data=_aggregate_stream_chunks(chunks) if chunks else None,
                    duration_ms=elapsed_ms,
                    error=str(exc),
                    error_type=type(exc).__name__,
                    metadata=step_meta,
                    replayed=False,
                    step_index=step_index,
                    started_at=started_at,
                )
                raise

            elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
            nested_count = self._step_counter - step_index
            aggregated = _aggregate_stream_chunks(chunks)
            tokens = (
                _extract_stream_tokens(chunks, aggregated, token_extractor)
                if kind == StepKind.LLM
                else None
            )
            step_meta = {
                **meta,
                "stream": True,
                "chunks": list(chunks),
                "chunk_count": len(chunks),
            }
            if nested_count > 0:
                step_meta["nested_step_count"] = nested_count
            self.record_step(
                kind=kind,
                name=step_name,
                input_data=captured_input,
                output_data=aggregated,
                duration_ms=elapsed_ms,
                tokens=tokens,
                metadata=step_meta,
                replayed=False,
                step_index=step_index,
                started_at=started_at,
            )

        return _live_gen()

    def _execute_traced_async_gen(
        self,
        func: Callable[P, AsyncIterator[Any]],
        *,
        kind: StepKind,
        step_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token_extractor: Callable[[Any], TokenUsage | None] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[Any]:
        """Execute (or replay-mock) an async generator function, yielding chunks live."""
        step_index = self.next_step_index()
        started_at = datetime.now(UTC)
        captured_input = _capture_call_inputs(func, args, kwargs)
        meta = dict(extra_metadata) if extra_metadata is not None else {}

        if self._replay_context is not None and self._replay_context.should_mock(step_index):
            resolution = self._replay_context.resolve_step(
                step_index,
                kind=kind,
                name=step_name,
            )
            if resolution.metadata:
                meta.update(resolution.metadata)
            if resolution.overridden:
                meta["overridden"] = True
            replay_chunks = _resolve_replay_chunks(resolution)

            async def _replay_agen() -> AsyncIterator[Any]:
                yielded: list[Any] = []
                try:
                    for chunk in replay_chunks:
                        yielded.append(chunk)
                        yield chunk
                    if resolution.error is not None:
                        step_meta = {
                            **meta,
                            "stream": True,
                            "chunks": list(yielded),
                            "chunk_count": len(yielded),
                        }
                        self.record_step(
                            kind=kind,
                            name=step_name,
                            input_data=captured_input,
                            output_data=_aggregate_stream_chunks(yielded) if yielded else None,
                            error=resolution.error,
                            error_type=resolution.error_type,
                            tokens=resolution.tokens,
                            metadata=step_meta,
                            replayed=True,
                            step_index=step_index,
                            started_at=started_at,
                        )
                        raise ReplayedStepError(
                            resolution.error,
                            original_error_type=resolution.error_type,
                        )
                except GeneratorExit:
                    step_meta = {
                        **meta,
                        "stream": True,
                        "chunks": list(yielded),
                        "chunk_count": len(yielded),
                        "stream_closed_early": True,
                    }
                    self.record_step(
                        kind=kind,
                        name=step_name,
                        input_data=captured_input,
                        output_data=_aggregate_stream_chunks(yielded),
                        tokens=resolution.tokens,
                        metadata=step_meta,
                        replayed=True,
                        step_index=step_index,
                        started_at=started_at,
                    )
                    raise

                step_meta = {
                    **meta,
                    "stream": True,
                    "chunks": list(yielded),
                    "chunk_count": len(yielded),
                }
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    output_data=resolution.output_data,
                    tokens=resolution.tokens,
                    metadata=step_meta,
                    replayed=True,
                    step_index=step_index,
                    started_at=started_at,
                )
                self._record_replayed_nested_steps(resolution.nested_steps)

            return _replay_agen()

        start_perf = time.perf_counter()
        raw_agen = func(*args, **kwargs)

        async def _live_agen() -> AsyncIterator[Any]:
            chunks: list[Any] = []
            try:
                async for chunk in raw_agen:
                    chunks.append(chunk)
                    yield chunk
            except GeneratorExit:
                elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
                aggregated = _aggregate_stream_chunks(chunks)
                tokens = (
                    _extract_stream_tokens(chunks, aggregated, token_extractor)
                    if kind == StepKind.LLM
                    else None
                )
                step_meta = {
                    **meta,
                    "stream": True,
                    "chunks": list(chunks),
                    "chunk_count": len(chunks),
                    "stream_closed_early": True,
                }
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    output_data=aggregated,
                    duration_ms=elapsed_ms,
                    tokens=tokens,
                    metadata=step_meta,
                    replayed=False,
                    step_index=step_index,
                    started_at=started_at,
                )
                raise
            except BaseException as exc:
                elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
                nested_count = self._step_counter - step_index
                step_meta = {
                    **meta,
                    "stream": True,
                    "chunks": list(chunks),
                    "chunk_count": len(chunks),
                }
                if nested_count > 0:
                    step_meta["nested_step_count"] = nested_count
                self.record_step(
                    kind=kind,
                    name=step_name,
                    input_data=captured_input,
                    output_data=_aggregate_stream_chunks(chunks) if chunks else None,
                    duration_ms=elapsed_ms,
                    error=str(exc),
                    error_type=type(exc).__name__,
                    metadata=step_meta,
                    replayed=False,
                    step_index=step_index,
                    started_at=started_at,
                )
                raise

            elapsed_ms = max(0.0, (time.perf_counter() - start_perf) * 1000.0)
            nested_count = self._step_counter - step_index
            aggregated = _aggregate_stream_chunks(chunks)
            tokens = (
                _extract_stream_tokens(chunks, aggregated, token_extractor)
                if kind == StepKind.LLM
                else None
            )
            step_meta = {
                **meta,
                "stream": True,
                "chunks": list(chunks),
                "chunk_count": len(chunks),
            }
            if nested_count > 0:
                step_meta["nested_step_count"] = nested_count
            self.record_step(
                kind=kind,
                name=step_name,
                input_data=captured_input,
                output_data=aggregated,
                duration_ms=elapsed_ms,
                tokens=tokens,
                metadata=step_meta,
                replayed=False,
                step_index=step_index,
                started_at=started_at,
            )

        return _live_agen()


def _aggregate_stream_chunks(chunks: Sequence[Any]) -> Any:
    """Aggregate streamed chunks into a single output payload."""
    if not chunks:
        return []
    if all(isinstance(chunk, str) for chunk in chunks):
        return "".join(chunks)
    return list(chunks)


def _extract_stream_tokens(
    chunks: Sequence[Any],
    aggregated: Any,
    token_extractor: Callable[[Any], TokenUsage | None] | None,
) -> TokenUsage | None:
    """Extract token usage from an aggregated stream output or the final chunk carrying usage."""
    if token_extractor is not None:
        return token_extractor(aggregated)
    usage = extract_token_usage(aggregated)
    if usage is not None:
        return usage
    for chunk in reversed(chunks):
        chunk_usage = extract_token_usage(chunk)
        if chunk_usage is not None:
            return chunk_usage
    return None


def _resolve_replay_chunks(resolution: ReplayResolution) -> tuple[Any, ...]:
    """Determine the sequence of chunks to yield when replaying a streaming step."""
    if resolution.stream or resolution.chunks:
        return resolution.chunks
    if isinstance(resolution.output_data, list):
        return tuple(resolution.output_data)
    if resolution.output_data is not None:
        return (resolution.output_data,)
    return ()


def _make_step_decorator(
    kind: StepKind,
    *,
    name: str | None = None,
    token_extractor: Callable[[Any], TokenUsage | None] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Build a sync/async decorator that records calls of ``kind`` in the active session."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        step_name = name if name is not None else getattr(func, "__name__", str(func))

        if inspect.isasyncgenfunction(func):

            @functools.wraps(func)
            def async_gen_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                session = get_current_session()
                if session is None:
                    return func(*args, **kwargs)
                return session._execute_traced_async_gen(
                    func,
                    kind=kind,
                    step_name=step_name,
                    args=args,
                    kwargs=kwargs,
                    token_extractor=token_extractor,
                    extra_metadata=extra_metadata,
                )

            return async_gen_wrapper

        if inspect.isgeneratorfunction(func):

            @functools.wraps(func)
            def sync_gen_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                session = get_current_session()
                if session is None:
                    return func(*args, **kwargs)
                return session._execute_traced_sync_gen(
                    func,
                    kind=kind,
                    step_name=step_name,
                    args=args,
                    kwargs=kwargs,
                    token_extractor=token_extractor,
                    extra_metadata=extra_metadata,
                )

            return sync_gen_wrapper

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                session = get_current_session()
                if session is None:
                    return await func(*args, **kwargs)
                return await session._execute_traced_async(
                    func,
                    kind=kind,
                    step_name=step_name,
                    args=args,
                    kwargs=kwargs,
                    token_extractor=token_extractor,
                    extra_metadata=extra_metadata,
                )

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            session = get_current_session()
            if session is None:
                return func(*args, **kwargs)
            return session._execute_traced_sync(
                func,
                kind=kind,
                step_name=step_name,
                args=args,
                kwargs=kwargs,
                token_extractor=token_extractor,
                extra_metadata=extra_metadata,
            )

        return sync_wrapper

    return decorator


@overload
def trace_tool(func: Callable[P, R]) -> Callable[P, R]: ...


@overload
def trace_tool(
    func: None = None,
    *,
    name: str | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace_tool(
    func: Callable[P, R] | None = None,
    *,
    name: str | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate a sync or async tool function to trace its calls in the active session.

    When executed inside a :class:`ReplayEngine` context for steps ``1..N-1``, the
    decorated function body is NOT invoked; instead the recorded (or overridden)
    output is returned directly.
    """
    decorator = _make_step_decorator(StepKind.TOOL, name=name)
    if func is not None:
        return decorator(func)
    return decorator


@overload
def trace_llm(func: Callable[P, R]) -> Callable[P, R]: ...


@overload
def trace_llm(
    func: None = None,
    *,
    name: str | None = None,
    model: str | None = None,
    token_extractor: Callable[[Any], TokenUsage | None] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace_llm(
    func: Callable[P, R] | None = None,
    *,
    name: str | None = None,
    model: str | None = None,
    token_extractor: Callable[[Any], TokenUsage | None] | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate a sync or async LLM call function to trace prompts, outputs, and token usage.

    When executed inside a :class:`ReplayEngine` context for steps ``1..N-1``, the
    decorated function body is NOT invoked; instead the recorded (or overridden)
    output is returned directly.
    """
    extra_meta = {"model": model} if model is not None else None
    decorator = _make_step_decorator(
        StepKind.LLM,
        name=name,
        token_extractor=token_extractor,
        extra_metadata=extra_meta,
    )
    if func is not None:
        return decorator(func)
    return decorator


@overload
def trace_agent(func: Callable[P, R]) -> Callable[P, R]: ...


@overload
def trace_agent(
    func: None = None,
    *,
    name: str | None = None,
    store: TraceStore | None = None,
    db_path: str | Path | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    redact_secrets: bool | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace_agent(
    func: Callable[P, R] | None = None,
    *,
    name: str | None = None,
    store: TraceStore | None = None,
    db_path: str | Path | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    redact_secrets: bool | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate a sync or async agent entrypoint function to run inside an :class:`AgentSession`.

    If an :class:`AgentSession` is already active in the current context (for example
    when invoked via :class:`ReplayEngine`), the function executes directly within that
    session so step numbering stays consistent.
    """

    def decorator(target: Callable[P, R]) -> Callable[P, R]:
        run_name = name if name is not None else getattr(target, "__name__", "agent-run")

        if inspect.iscoroutinefunction(target):

            @functools.wraps(target)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                if get_current_session() is not None:
                    return await target(*args, **kwargs)
                async with AgentSession(
                    name=run_name,
                    store=store,
                    db_path=db_path,
                    tags=tags,
                    metadata=metadata,
                    redact_secrets=redact_secrets,
                ):
                    return await target(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(target)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if get_current_session() is not None:
                return target(*args, **kwargs)
            with AgentSession(
                name=run_name,
                store=store,
                db_path=db_path,
                tags=tags,
                metadata=metadata,
                redact_secrets=redact_secrets,
            ):
                return target(*args, **kwargs)

        return sync_wrapper

    if func is not None:
        return decorator(func)
    return decorator


def wrap_openai_client(
    client: Any,
    *,
    name: str = "openai.chat.completions.create",
) -> Any:
    """Instrument an OpenAI-compatible client's ``chat.completions.create`` method in place.

    Idempotent: calling this function multiple times on the same client will not
    double-record steps. Requires no OpenAI SDK dependency.
    """
    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None) if chat is not None else None
    create_fn = getattr(completions, "create", None) if completions is not None else None
    if completions is None or not callable(create_fn):
        raise TypeError("Expected an OpenAI-compatible client with 'chat.completions.create'.")
    if getattr(create_fn, "_agent_pdb_traced", False):
        return client
    wrapped = trace_llm(name=name)(create_fn)
    wrapped._agent_pdb_traced = True  # type: ignore[attr-defined]
    completions.create = wrapped
    return client


def wrap_anthropic_client(
    client: Any,
    *,
    name: str = "anthropic.messages.create",
) -> Any:
    """Instrument an Anthropic-compatible client's ``messages.create`` method in place.

    Idempotent: calling this function multiple times on the same client will not
    double-record steps. Requires no Anthropic SDK dependency.
    """
    messages = getattr(client, "messages", None)
    create_fn = getattr(messages, "create", None) if messages is not None else None
    if messages is None or not callable(create_fn):
        raise TypeError("Expected an Anthropic-compatible client with 'messages.create'.")
    if getattr(create_fn, "_agent_pdb_traced", False):
        return client
    wrapped = trace_llm(name=name)(create_fn)
    wrapped._agent_pdb_traced = True  # type: ignore[attr-defined]
    messages.create = wrapped
    return client


def wrap_gemini_client(
    client: Any,
    *,
    name: str = "gemini.generate_content",
) -> Any:
    """Instrument a Gemini-compatible client's ``generate_content`` method in place.

    Idempotent: calling this function multiple times on the same client will not
    double-record steps. Supports both ``client.models.generate_content`` and
    ``client.generate_content`` without requiring any Google SDK to be installed.
    """
    models_ns = getattr(client, "models", None)
    if models_ns is not None and callable(getattr(models_ns, "generate_content", None)):
        fn = models_ns.generate_content
        if getattr(fn, "_agent_pdb_traced", False):
            return client
        wrapped = trace_llm(name=name)(fn)
        wrapped._agent_pdb_traced = True  # type: ignore[attr-defined]
        models_ns.generate_content = wrapped
        return client
    if callable(getattr(client, "generate_content", None)):
        fn = client.generate_content
        if getattr(fn, "_agent_pdb_traced", False):
            return client
        wrapped = trace_llm(name=name)(fn)
        wrapped._agent_pdb_traced = True  # type: ignore[attr-defined]
        client.generate_content = wrapped
        return client
    raise TypeError(
        "Expected a Gemini-compatible client with 'models.generate_content' or 'generate_content'."
    )


def ollama_chat(
    chat_fn: Callable[P, R],
    *,
    name: str = "ollama.chat",
) -> Callable[P, R]:
    """Return a traced wrapper around an Ollama ``chat`` callable.

    Idempotent: passing an already-wrapped callable returns it unchanged.
    Requires no Ollama SDK dependency; works with any sync or async callable.
    """
    if getattr(chat_fn, "_agent_pdb_traced", False):
        return chat_fn
    wrapped = trace_llm(name=name)(chat_fn)
    wrapped._agent_pdb_traced = True  # type: ignore[attr-defined]
    return wrapped
