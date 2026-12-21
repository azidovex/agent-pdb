"""SQLite-backed trace persistence store with WAL mode, migrations, and redaction."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Any

from pydantic import ValidationError

from agent_pdb.models import (
    AgentPdbConfig,
    RunRecord,
    RunStatus,
    StepKind,
    StepRecord,
    TokenUsage,
    safe_serialize,
)
from agent_pdb.redactor import Redactor

_SCHEMA_VERSION = 1

_MIGRATION_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version     INTEGER PRIMARY KEY,
        applied_at  TEXT    NOT NULL,
        description TEXT    NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id          TEXT    PRIMARY KEY,
        name            TEXT    NOT NULL,
        status          TEXT    NOT NULL
                        CHECK (status IN ('running', 'completed', 'failed', 'replayed')),
        started_at      TEXT    NOT NULL,
        ended_at        TEXT,
        duration_ms     REAL    NOT NULL DEFAULT 0.0,
        parent_run_id   TEXT    REFERENCES runs(run_id) ON DELETE SET NULL,
        fork_from_step  INTEGER CHECK (fork_from_step IS NULL OR fork_from_step >= 1),
        total_steps     INTEGER NOT NULL DEFAULT 0,
        total_tokens    INTEGER NOT NULL DEFAULT 0,
        total_cost_usd  REAL    NOT NULL DEFAULT 0.0,
        tags_json       TEXT    NOT NULL DEFAULT '[]',
        metadata_json   TEXT    NOT NULL DEFAULT '{}',
        error           TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS steps (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id              TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        step_index          INTEGER NOT NULL CHECK (step_index >= 1),
        kind                TEXT    NOT NULL
                            CHECK (kind IN ('llm', 'tool', 'state', 'error', 'agent')),
        name                TEXT    NOT NULL,
        started_at          TEXT    NOT NULL,
        duration_ms         REAL    NOT NULL DEFAULT 0.0,
        input_json          TEXT,
        output_json         TEXT,
        state_snapshot_json TEXT,
        error               TEXT,
        error_type          TEXT,
        prompt_tokens       INTEGER,
        completion_tokens   INTEGER,
        total_tokens        INTEGER,
        cost_usd            REAL,
        metadata_json       TEXT    NOT NULL DEFAULT '{}',
        replayed            INTEGER NOT NULL DEFAULT 0 CHECK (replayed IN (0, 1)),
        UNIQUE (run_id, step_index)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_runs_started_at    ON runs(started_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_runs_status        ON runs(status)",
    "CREATE INDEX IF NOT EXISTS idx_runs_parent_run_id ON runs(parent_run_id)",
    "CREATE INDEX IF NOT EXISTS idx_steps_run_step     ON steps(run_id, step_index ASC)",
    "CREATE INDEX IF NOT EXISTS idx_steps_kind_name    ON steps(kind, name)",
)


class TraceStoreError(Exception):
    """Base exception raised for SQLite trace storage, corruption, or lookup errors."""


class RunNotFoundError(TraceStoreError):
    """Raised when a requested run identifier does not exist in the trace store."""


def _utc_iso(dt: datetime) -> str:
    """Format a datetime as an ISO-8601 UTC string."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC).isoformat()
    return dt.astimezone(UTC).isoformat()


def _parse_iso(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _dump_json(value: Any) -> str:
    """Serialize an already safe-serialized value to compact JSON."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _load_json(raw: str | None) -> Any:
    """Deserialize a JSON string, returning None for SQL NULL."""
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TraceStoreError(f"Corrupted JSON payload in trace database: {exc}") from exc


class TraceStore:
    """Local SQLite persistence layer for agent runs and execution steps.

    Configures WAL mode, ``busy_timeout=5000``, and ``foreign_keys=ON``, applies
    forward-only schema migrations, and redacts sensitive payloads before writes
    when ``redact_secrets=True``.
    """

    def __init__(
        self,
        db_path: str | Path = ".agent_pdb/traces.sqlite",
        *,
        redact_secrets: bool = True,
        redactor: Redactor | None = None,
        custom_redaction_patterns: Sequence[str] = (),
        extra_redaction_patterns: Sequence[str] = (),
        config: AgentPdbConfig | None = None,
    ) -> None:
        """Open (and initialize if needed) the SQLite trace database.

        Args:
            db_path: Filesystem path to the SQLite file, or ``":memory:"``.
            redact_secrets: When True, recursively redact payloads before persisting.
            redactor: Optional pre-configured :class:`Redactor` instance.
            custom_redaction_patterns: Additional regex patterns when creating a default redactor.
            extra_redaction_patterns: Extra regex patterns merged into the default redactor.
            config: Optional :class:`AgentPdbConfig` providing configured redaction patterns.

        Raises:
            TraceStoreError: If the database cannot be opened or is corrupted.
        """
        self._is_memory = str(db_path) == ":memory:"
        self._db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        self._redact_secrets = redact_secrets
        if redactor is not None:
            self._redactor = redactor
        else:
            combined_patterns: list[str] = []
            if config is not None:
                combined_patterns.extend(config.all_redaction_patterns)
            combined_patterns.extend(custom_redaction_patterns)
            combined_patterns.extend(extra_redaction_patterns)
            self._redactor = Redactor(custom_patterns=tuple(dict.fromkeys(combined_patterns)))
        self._lock = threading.RLock()
        self._closed = False

        if not self._is_memory:
            try:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise TraceStoreError(
                    f"Failed to create trace directory '{self._db_path.parent}': {exc}"
                ) from exc

        try:
            self._conn = sqlite3.connect(
                ":memory:" if self._is_memory else str(self._db_path),
                timeout=5.0,
                check_same_thread=False,
            )
            self._conn.row_factory = sqlite3.Row
            self._configure_pragmas()
            self._run_migrations()
        except TraceStoreError:
            raise
        except sqlite3.Error as exc:
            self._safe_close_conn()
            raise TraceStoreError(
                f"Failed to initialize trace database '{db_path}': {exc}"
            ) from exc

    @property
    def db_path(self) -> Path:
        """Return the configured database path."""
        return self._db_path

    @property
    def redact_secrets(self) -> bool:
        """Return True if pre-persistence secret redaction is enabled."""
        return self._redact_secrets

    @property
    def redactor(self) -> Redactor:
        """Return the :class:`Redactor` used by this store."""
        return self._redactor

    def __enter__(self) -> TraceStore:
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the underlying SQLite connection on context exit."""
        self.close()

    def _safe_close_conn(self) -> None:
        """Close connection without raising."""
        conn = getattr(self, "_conn", None)
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()

    def close(self) -> None:
        """Close the SQLite database connection."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._safe_close_conn()

    def _ensure_open(self) -> None:
        """Raise TraceStoreError if the store has been closed."""
        if self._closed:
            raise TraceStoreError("TraceStore connection is already closed.")

    def _configure_pragmas(self) -> None:
        """Configure SQLite busy timeout, WAL mode, and foreign key enforcement."""
        cur = self._conn.cursor()
        try:
            # Set busy_timeout FIRST so concurrent initializers wait instead of failing.
            cur.execute("PRAGMA busy_timeout = 5000;")
            if not self._is_memory:
                for attempt in range(5):
                    try:
                        cur.execute("PRAGMA journal_mode = WAL;")
                        break
                    except sqlite3.OperationalError as exc:
                        if "locked" in str(exc).lower() and attempt < 4:
                            time.sleep(0.05 * (attempt + 1))
                            continue
                        raise
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA foreign_keys = ON;")
            # Verify database integrity header / readability early on open.
            cur.execute("SELECT name FROM sqlite_master WHERE type = 'table' LIMIT 1;")
        finally:
            cur.close()

    def _run_migrations(self) -> None:
        """Apply pending forward-only schema migrations atomically under a write lock."""
        with self._lock:
            for attempt in range(5):
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                    try:
                        self._conn.execute(_MIGRATION_V1_STATEMENTS[0])
                        row = self._conn.execute(
                            "SELECT COALESCE(MAX(version), 0) AS max_ver FROM schema_migrations"
                        ).fetchone()
                        current_version = int(row["max_ver"]) if row is not None else 0

                        if current_version < _SCHEMA_VERSION:
                            for stmt in _MIGRATION_V1_STATEMENTS[1:]:
                                self._conn.execute(stmt)
                            self._conn.execute(
                                """
                                INSERT OR IGNORE INTO schema_migrations
                                    (version, applied_at, description)
                                VALUES (?, ?, ?)
                                """,
                                (
                                    _SCHEMA_VERSION,
                                    _utc_iso(datetime.now(UTC)),
                                    "Initial runs, steps, and indexes schema",
                                ),
                            )
                        self._conn.commit()
                    except BaseException:
                        with contextlib.suppress(sqlite3.Error):
                            self._conn.rollback()
                        raise
                    return
                except sqlite3.OperationalError as exc:
                    if "locked" in str(exc).lower() and attempt < 4:
                        time.sleep(0.05 * (attempt + 1))
                        continue
                    raise

    def _sanitize_value(self, value: Any) -> Any:
        """Safely serialize and optionally redact an arbitrary payload."""
        serialized = safe_serialize(value)
        if self._redact_secrets:
            return self._redactor.redact_value(serialized)
        return serialized

    def _sanitize_text(self, text: str | None) -> str | None:
        """Optionally redact a text string."""
        if text is None:
            return None
        if self._redact_secrets:
            return self._redactor.redact_text(text)
        return text

    def _prepare_step_for_storage(self, step: StepRecord) -> StepRecord:
        """Return a safe-serialized and optionally redacted copy of a step."""
        state = (
            self._sanitize_value(step.state_snapshot) if step.state_snapshot is not None else None
        )
        metadata = self._sanitize_value(step.metadata)
        clean_name = self._sanitize_text(step.name)
        return step.model_copy(
            update={
                "name": clean_name if clean_name else step.name,
                "input_data": self._sanitize_value(step.input_data),
                "output_data": self._sanitize_value(step.output_data),
                "state_snapshot": state if isinstance(state, dict) else None,
                "error": self._sanitize_text(step.error),
                "metadata": metadata if isinstance(metadata, dict) else {},
            }
        )

    def _prepare_run_for_storage(self, run: RunRecord) -> RunRecord:
        """Return a safe-serialized and optionally redacted copy of a run and its steps."""
        metadata = self._sanitize_value(run.metadata)
        clean_name = self._sanitize_text(run.name)
        clean_tags = [self._sanitize_text(tag) or tag for tag in run.tags]
        prepared_steps = [self._prepare_step_for_storage(step) for step in run.steps]
        return run.model_copy(
            update={
                "name": clean_name if clean_name else run.name,
                "tags": clean_tags,
                "metadata": metadata if isinstance(metadata, dict) else {},
                "error": self._sanitize_text(run.error),
                "steps": prepared_steps,
            }
        )

    def _insert_step_row(
        self,
        cur: sqlite3.Cursor,
        step: StepRecord,
        *,
        replace: bool = False,
    ) -> None:
        """Insert (or optionally replace) a single step row using an active cursor."""
        tokens = step.tokens
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        cur.execute(
            f"""
            {verb} INTO steps (
                run_id, step_index, kind, name, started_at, duration_ms,
                input_json, output_json, state_snapshot_json,
                error, error_type,
                prompt_tokens, completion_tokens, total_tokens, cost_usd,
                metadata_json, replayed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                step.run_id,
                step.step_index,
                step.kind.value,
                step.name,
                _utc_iso(step.started_at),
                step.duration_ms,
                _dump_json(step.input_data) if step.input_data is not None else None,
                _dump_json(step.output_data) if step.output_data is not None else None,
                _dump_json(step.state_snapshot) if step.state_snapshot is not None else None,
                step.error,
                step.error_type,
                tokens.prompt_tokens if tokens is not None else None,
                tokens.completion_tokens if tokens is not None else None,
                tokens.total_tokens if tokens is not None else None,
                tokens.cost_usd if tokens is not None else None,
                _dump_json(step.metadata),
                1 if step.replayed else 0,
            ),
        )

    def _row_to_step(self, row: sqlite3.Row) -> StepRecord:
        """Convert a SQLite steps row into a validated StepRecord."""
        try:
            prompt_tokens = row["prompt_tokens"]
            completion_tokens = row["completion_tokens"]
            total_tokens = row["total_tokens"]
            cost_usd = row["cost_usd"]
            tokens: TokenUsage | None = None
            if any(
                v is not None for v in (prompt_tokens, completion_tokens, total_tokens, cost_usd)
            ):
                tokens = TokenUsage(
                    prompt_tokens=int(prompt_tokens or 0),
                    completion_tokens=int(completion_tokens or 0),
                    total_tokens=int(total_tokens or 0),
                    cost_usd=float(cost_usd or 0.0),
                )

            state_loaded = _load_json(row["state_snapshot_json"])
            metadata_loaded = _load_json(row["metadata_json"])

            return StepRecord(
                step_index=int(row["step_index"]),
                run_id=str(row["run_id"]),
                kind=StepKind(str(row["kind"])),
                name=str(row["name"]),
                started_at=_parse_iso(str(row["started_at"])),
                duration_ms=float(row["duration_ms"]),
                input_data=_load_json(row["input_json"]),
                output_data=_load_json(row["output_json"]),
                state_snapshot=state_loaded if isinstance(state_loaded, dict) else None,
                error=str(row["error"]) if row["error"] is not None else None,
                error_type=str(row["error_type"]) if row["error_type"] is not None else None,
                tokens=tokens,
                metadata=metadata_loaded if isinstance(metadata_loaded, dict) else {},
                replayed=bool(row["replayed"]),
            )
        except (ValueError, TypeError, ValidationError) as exc:
            raise TraceStoreError(f"Corrupted step row in trace database: {exc}") from exc

    def _row_to_run(self, row: sqlite3.Row, steps: list[StepRecord]) -> RunRecord:
        """Convert a SQLite runs row and optional steps list into a validated RunRecord."""
        try:
            tags_loaded = _load_json(row["tags_json"])
            metadata_loaded = _load_json(row["metadata_json"])
            return RunRecord(
                run_id=str(row["run_id"]),
                name=str(row["name"]),
                status=RunStatus(str(row["status"])),
                started_at=_parse_iso(str(row["started_at"])),
                ended_at=(
                    _parse_iso(str(row["ended_at"])) if row["ended_at"] is not None else None
                ),
                duration_ms=float(row["duration_ms"]),
                parent_run_id=(
                    str(row["parent_run_id"]) if row["parent_run_id"] is not None else None
                ),
                fork_from_step=(
                    int(row["fork_from_step"]) if row["fork_from_step"] is not None else None
                ),
                total_steps=int(row["total_steps"]),
                total_tokens=int(row["total_tokens"]),
                total_cost_usd=float(row["total_cost_usd"]),
                tags=tags_loaded if isinstance(tags_loaded, list) else [],
                metadata=metadata_loaded if isinstance(metadata_loaded, dict) else {},
                error=str(row["error"]) if row["error"] is not None else None,
                steps=steps,
            )
        except (ValueError, TypeError, ValidationError) as exc:
            raise TraceStoreError(f"Corrupted run row in trace database: {exc}") from exc

    def create_run(self, run: RunRecord) -> RunRecord:
        """Insert a new run record (and any initial steps) into the database.

        Args:
            run: The :class:`RunRecord` to persist.

        Returns:
            The persisted (and redacted, if enabled) :class:`RunRecord`.

        Raises:
            TraceStoreError: If the run cannot be inserted (e.g. duplicate run_id or DB error).
        """
        prepared = self._prepare_run_for_storage(run)
        total_steps = max(prepared.total_steps, len(prepared.steps))
        total_tokens = prepared.total_tokens
        total_cost_usd = prepared.total_cost_usd
        if prepared.steps and total_tokens == 0:
            total_tokens = sum(s.tokens.total_tokens for s in prepared.steps if s.tokens)
        if prepared.steps and total_cost_usd == 0.0:
            total_cost_usd = sum(s.tokens.cost_usd for s in prepared.steps if s.tokens)

        prepared = prepared.model_copy(
            update={
                "total_steps": total_steps,
                "total_tokens": total_tokens,
                "total_cost_usd": total_cost_usd,
            }
        )

        with self._lock:
            self._ensure_open()
            try:
                with self._conn:
                    cur = self._conn.cursor()
                    cur.execute(
                        """
                        INSERT INTO runs (
                            run_id, name, status, started_at, ended_at, duration_ms,
                            parent_run_id, fork_from_step,
                            total_steps, total_tokens, total_cost_usd,
                            tags_json, metadata_json, error
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            prepared.run_id,
                            prepared.name,
                            prepared.status.value,
                            _utc_iso(prepared.started_at),
                            _utc_iso(prepared.ended_at) if prepared.ended_at is not None else None,
                            prepared.duration_ms,
                            prepared.parent_run_id,
                            prepared.fork_from_step,
                            prepared.total_steps,
                            prepared.total_tokens,
                            prepared.total_cost_usd,
                            _dump_json(prepared.tags),
                            _dump_json(prepared.metadata),
                            prepared.error,
                        ),
                    )
                    for step in prepared.steps:
                        self._insert_step_row(cur, step)
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to create run '{run.run_id}': {exc}") from exc

        return prepared

    def save_run(self, run: RunRecord) -> RunRecord:
        """Atomically upsert a complete :class:`RunRecord` and all its steps.

        Args:
            run: The complete :class:`RunRecord` to save.

        Returns:
            The persisted (and redacted, if enabled) :class:`RunRecord`.

        Raises:
            TraceStoreError: On SQLite persistence errors.
        """
        prepared = self._prepare_run_for_storage(run)
        total_steps = max(prepared.total_steps, len(prepared.steps))
        total_tokens = (
            sum(s.tokens.total_tokens for s in prepared.steps if s.tokens)
            if prepared.steps
            else prepared.total_tokens
        )
        total_cost_usd = (
            sum(s.tokens.cost_usd for s in prepared.steps if s.tokens)
            if prepared.steps
            else prepared.total_cost_usd
        )
        prepared = prepared.model_copy(
            update={
                "total_steps": total_steps,
                "total_tokens": total_tokens,
                "total_cost_usd": total_cost_usd,
            }
        )

        with self._lock:
            self._ensure_open()
            try:
                with self._conn:
                    cur = self._conn.cursor()
                    cur.execute(
                        """
                        INSERT INTO runs (
                            run_id, name, status, started_at, ended_at, duration_ms,
                            parent_run_id, fork_from_step,
                            total_steps, total_tokens, total_cost_usd,
                            tags_json, metadata_json, error
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(run_id) DO UPDATE SET
                            name = excluded.name,
                            status = excluded.status,
                            started_at = excluded.started_at,
                            ended_at = excluded.ended_at,
                            duration_ms = excluded.duration_ms,
                            parent_run_id = excluded.parent_run_id,
                            fork_from_step = excluded.fork_from_step,
                            total_steps = excluded.total_steps,
                            total_tokens = excluded.total_tokens,
                            total_cost_usd = excluded.total_cost_usd,
                            tags_json = excluded.tags_json,
                            metadata_json = excluded.metadata_json,
                            error = excluded.error
                        """,
                        (
                            prepared.run_id,
                            prepared.name,
                            prepared.status.value,
                            _utc_iso(prepared.started_at),
                            _utc_iso(prepared.ended_at) if prepared.ended_at is not None else None,
                            prepared.duration_ms,
                            prepared.parent_run_id,
                            prepared.fork_from_step,
                            prepared.total_steps,
                            prepared.total_tokens,
                            prepared.total_cost_usd,
                            _dump_json(prepared.tags),
                            _dump_json(prepared.metadata),
                            prepared.error,
                        ),
                    )
                    cur.execute("DELETE FROM steps WHERE run_id = ?", (prepared.run_id,))
                    for step in prepared.steps:
                        self._insert_step_row(cur, step)
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to save run '{run.run_id}': {exc}") from exc

        return prepared

    def append_step(self, step: StepRecord) -> StepRecord:
        """Append a single step to an existing run and update run aggregate totals.

        Args:
            step: The :class:`StepRecord` to persist.

        Returns:
            The persisted (and redacted, if enabled) :class:`StepRecord`.

        Raises:
            TraceStoreError: If the parent run does not exist or persistence fails.
        """
        prepared = self._prepare_step_for_storage(step)
        with self._lock:
            self._ensure_open()
            try:
                with self._conn:
                    cur = self._conn.cursor()
                    exists = cur.execute(
                        "SELECT 1 FROM runs WHERE run_id = ?", (prepared.run_id,)
                    ).fetchone()
                    if exists is None:
                        raise RunNotFoundError(f"Run '{prepared.run_id}' does not exist.")

                    self._insert_step_row(cur, prepared)
                    cur.execute(
                        """
                        UPDATE runs
                        SET total_steps = (SELECT COUNT(*) FROM steps WHERE run_id = ?),
                            total_tokens = (
                                SELECT COALESCE(SUM(total_tokens), 0)
                                FROM steps WHERE run_id = ?
                            ),
                            total_cost_usd = (
                                SELECT COALESCE(SUM(cost_usd), 0.0)
                                FROM steps WHERE run_id = ?
                            )
                        WHERE run_id = ?
                        """,
                        (prepared.run_id, prepared.run_id, prepared.run_id, prepared.run_id),
                    )
            except TraceStoreError:
                raise
            except sqlite3.Error as exc:
                raise TraceStoreError(
                    f"Failed to append step {step.step_index} to run '{step.run_id}': {exc}"
                ) from exc

        return prepared

    def finalize_run(
        self,
        run_id: str,
        *,
        status: RunStatus,
        ended_at: datetime | None = None,
        duration_ms: float | None = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RunRecord:
        """Finalize a run with its terminal status, end timestamp, duration, and optional error.

        Args:
            run_id: Identifier of the run to finalize.
            status: Terminal :class:`RunStatus` (e.g. COMPLETED, FAILED, REPLAYED).
            ended_at: UTC completion timestamp; defaults to now.
            duration_ms: Wall-clock duration in ms; computed from ``started_at`` if omitted.
            error: Optional error message if the run failed.
            metadata: Optional metadata dictionary to replace the run's metadata.

        Returns:
            The finalized :class:`RunRecord` including all recorded steps.

        Raises:
            RunNotFoundError: If ``run_id`` does not exist.
            TraceStoreError: On SQLite errors.
        """
        final_ended = ended_at if ended_at is not None else datetime.now(UTC)
        clean_error = self._sanitize_text(error)
        clean_meta = self._sanitize_value(metadata) if metadata is not None else None

        with self._lock:
            self._ensure_open()
            try:
                with self._conn:
                    row = self._conn.execute(
                        "SELECT started_at, metadata_json FROM runs WHERE run_id = ?",
                        (run_id,),
                    ).fetchone()
                    if row is None:
                        raise RunNotFoundError(f"Run '{run_id}' not found.")

                    started_dt = _parse_iso(str(row["started_at"]))
                    computed_duration = (
                        duration_ms
                        if duration_ms is not None
                        else max(0.0, (final_ended - started_dt).total_seconds() * 1000.0)
                    )
                    meta_json = (
                        _dump_json(clean_meta)
                        if isinstance(clean_meta, dict)
                        else str(row["metadata_json"])
                    )
                    self._conn.execute(
                        """
                        UPDATE runs
                        SET status = ?,
                            ended_at = ?,
                            duration_ms = ?,
                            error = ?,
                            metadata_json = ?,
                            total_steps = (SELECT COUNT(*) FROM steps WHERE run_id = ?),
                            total_tokens = (
                                SELECT COALESCE(SUM(total_tokens), 0)
                                FROM steps WHERE run_id = ?
                            ),
                            total_cost_usd = (
                                SELECT COALESCE(SUM(cost_usd), 0.0)
                                FROM steps WHERE run_id = ?
                            )
                        WHERE run_id = ?
                        """,
                        (
                            status.value,
                            _utc_iso(final_ended),
                            computed_duration,
                            clean_error,
                            meta_json,
                            run_id,
                            run_id,
                            run_id,
                            run_id,
                        ),
                    )
            except TraceStoreError:
                raise
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to finalize run '{run_id}': {exc}") from exc

        return self.get_run(run_id, include_steps=True)

    def get_steps(self, run_id: str) -> list[StepRecord]:
        """Return all steps for a run ordered by ascending ``step_index``."""
        with self._lock:
            self._ensure_open()
            try:
                rows = self._conn.execute(
                    "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index ASC",
                    (run_id,),
                ).fetchall()
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to read steps for run '{run_id}': {exc}") from exc
        return [self._row_to_step(row) for row in rows]

    def get_run(self, run_id: str, *, include_steps: bool = True) -> RunRecord:
        """Fetch a run record by exact ``run_id``.

        Args:
            run_id: Exact run identifier.
            include_steps: When True, load all associated steps ordered by ``step_index``.

        Returns:
            The matching :class:`RunRecord`.

        Raises:
            RunNotFoundError: If no run with ``run_id`` exists.
            TraceStoreError: On SQLite or deserialization errors.
        """
        with self._lock:
            self._ensure_open()
            try:
                row = self._conn.execute(
                    "SELECT * FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to load run '{run_id}': {exc}") from exc

            if row is None:
                raise RunNotFoundError(f"Run '{run_id}' not found.")

            steps = self.get_steps(run_id) if include_steps else []
            return self._row_to_run(row, steps)

    def find_run_by_prefix(self, prefix: str, *, include_steps: bool = True) -> RunRecord:
        """Locate a run by exact ID or unambiguous ID prefix.

        Args:
            prefix: Full run ID or unique prefix (e.g. first 6-8 characters).
            include_steps: When True, include all recorded steps.

        Returns:
            The uniquely matching :class:`RunRecord`.

        Raises:
            RunNotFoundError: If no run matches the prefix.
            TraceStoreError: If the prefix is empty or matches multiple runs.
        """
        cleaned = prefix.strip()
        if not cleaned:
            raise TraceStoreError("Run ID prefix must not be empty.")

        with self._lock:
            self._ensure_open()
            try:
                exact = self._conn.execute(
                    "SELECT * FROM runs WHERE run_id = ?",
                    (cleaned,),
                ).fetchone()
                if exact is not None:
                    steps = self.get_steps(cleaned) if include_steps else []
                    return self._row_to_run(exact, steps)

                escaped = cleaned.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                rows = self._conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE run_id LIKE ? ESCAPE '\\'
                    ORDER BY started_at DESC
                    LIMIT 5
                    """,
                    (f"{escaped}%",),
                ).fetchall()
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to search run prefix '{prefix}': {exc}") from exc

            if not rows:
                raise RunNotFoundError(f"No run found matching prefix '{cleaned}'.")
            if len(rows) > 1:
                matches = ", ".join(str(r["run_id"]) for r in rows)
                raise TraceStoreError(
                    f"Ambiguous run prefix '{cleaned}' matches multiple runs: {matches}"
                )

            run_id = str(rows[0]["run_id"])
            steps = self.get_steps(run_id) if include_steps else []
            return self._row_to_run(rows[0], steps)

    def list_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status: RunStatus | None = None,
        name: str | None = None,
        tag: str | None = None,
        parent_run_id: str | None = None,
        include_steps: bool = False,
    ) -> list[RunRecord]:
        """List recorded runs ordered newest-first with optional filters.

        Args:
            limit: Maximum number of runs to return.
            offset: Pagination offset.
            status: Optional filter by :class:`RunStatus`.
            name: Optional exact filter by run name.
            tag: Optional filter requiring the tag to appear in ``run.tags``.
            parent_run_id: Optional filter by parent run ID.
            include_steps: When True, populate ``steps`` on every returned run.

        Returns:
            List of matching :class:`RunRecord` objects ordered by ``started_at DESC``.
        """
        if limit < 0 or offset < 0:
            raise TraceStoreError("limit and offset must be non-negative integers.")

        clauses: list[str] = []
        params: list[Any] = []

        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if name is not None:
            clauses.append("name = ?")
            params.append(name)
        if parent_run_id is not None:
            clauses.append("parent_run_id = ?")
            params.append(parent_run_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM runs {where_sql} ORDER BY started_at DESC LIMIT ? OFFSET ?"

        with self._lock:
            self._ensure_open()
            try:
                if tag is not None:
                    # Filter in Python after SQL filters to preserve exact JSON tag matching.
                    rows = self._conn.execute(
                        f"SELECT * FROM runs {where_sql} ORDER BY started_at DESC",
                        params,
                    ).fetchall()
                else:
                    rows = self._conn.execute(query, [*params, limit, offset]).fetchall()
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to list runs: {exc}") from exc

            runs: list[RunRecord] = []
            for row in rows:
                run_record = self._row_to_run(row, [])
                if tag is not None and tag not in run_record.tags:
                    continue
                runs.append(run_record)

            if tag is not None:
                runs = runs[offset : offset + limit]

            if include_steps:
                return [r.model_copy(update={"steps": self.get_steps(r.run_id)}) for r in runs]
            return runs

    def get_child_runs(self, parent_run_id: str) -> list[RunRecord]:
        """Return all forked child runs descended from ``parent_run_id``."""
        return self.list_runs(parent_run_id=parent_run_id, limit=500, include_steps=False)

    def delete_run(self, run_id: str) -> bool:
        """Delete a run and cascade-delete all of its recorded steps.

        Child runs referencing this run as ``parent_run_id`` have their ``parent_run_id``
        automatically set to ``NULL`` via the foreign key constraint.

        Args:
            run_id: Identifier of the run to delete.

        Returns:
            ``True`` if a run was deleted, ``False`` if no matching run existed.
        """
        with self._lock:
            self._ensure_open()
            try:
                with self._conn:
                    cur = self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
                    return cur.rowcount > 0
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to delete run '{run_id}': {exc}") from exc

    def prune_runs(
        self,
        *,
        older_than_days: int | None = None,
        keep_last: int | None = None,
        dry_run: bool = False,
        vacuum: bool = False,
        now: datetime | None = None,
    ) -> list[RunRecord]:
        """Delete old runs (and cascade-delete their steps) by age and/or count.

        Args:
            older_than_days: Delete runs with started_at older than this many days.
            keep_last: Retain at most this many most-recent runs (ordered by started_at).
            dry_run: When True, return matching runs without deleting or vacuuming.
            vacuum: When True (and dry_run is False), run SQLite VACUUM after deletion.
            now: Optional reference timestamp (defaults to current UTC time).

        Returns:
            List of RunRecord objects that were deleted (or would be deleted in dry-run).

        Raises:
            ValueError: If neither retention option is specified or either value is negative.
            TraceStoreError: On SQLite errors.
        """
        if older_than_days is None and keep_last is None:
            raise ValueError("Must specify at least one of older_than_days or keep_last.")
        if older_than_days is not None and older_than_days < 0:
            raise ValueError("older_than_days must be >= 0.")
        if keep_last is not None and keep_last < 0:
            raise ValueError("keep_last must be >= 0.")

        if now is None:
            reference_now = datetime.now(UTC)
        elif now.tzinfo is None:
            reference_now = now.replace(tzinfo=UTC)
        else:
            reference_now = now.astimezone(UTC)

        cutoff = (
            reference_now - timedelta(days=older_than_days) if older_than_days is not None else None
        )

        with self._lock:
            self._ensure_open()
            try:
                rows = self._conn.execute(
                    "SELECT * FROM runs ORDER BY started_at DESC, run_id DESC"
                ).fetchall()
            except sqlite3.Error as exc:
                raise TraceStoreError(f"Failed to query runs for pruning: {exc}") from exc

            all_runs = [self._row_to_run(row, []) for row in rows]
            candidates: list[RunRecord] = []
            for idx, run in enumerate(all_runs):
                exceeds_keep = keep_last is not None and idx >= keep_last
                exceeds_age = cutoff is not None and run.started_at < cutoff
                if exceeds_keep or exceeds_age:
                    candidates.append(run)

            if not dry_run and candidates:
                run_ids = [r.run_id for r in candidates]
                try:
                    with self._conn:
                        for start in range(0, len(run_ids), 500):
                            chunk = run_ids[start : start + 500]
                            placeholders = ",".join("?" for _ in chunk)
                            self._conn.execute(
                                f"DELETE FROM runs WHERE run_id IN ({placeholders})",
                                chunk,
                            )
                except sqlite3.Error as exc:
                    raise TraceStoreError(f"Failed to prune runs: {exc}") from exc

            if vacuum and not dry_run:
                try:
                    self._conn.execute("VACUUM")
                except sqlite3.Error as exc:
                    raise TraceStoreError(f"Failed to vacuum trace database: {exc}") from exc

            return candidates
