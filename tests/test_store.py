"""Unit and concurrency tests for agent_pdb.store.TraceStore."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agent_pdb.models import RunRecord, RunStatus, StepKind, StepRecord, TokenUsage
from agent_pdb.store import RunNotFoundError, TraceStore, TraceStoreError


def test_store_wal_mode_pragmas_and_migrations(tmp_path: Path) -> None:
    """File-backed TraceStore enables WAL mode, foreign keys, busy_timeout, and migration v1."""
    db_path = tmp_path / "sub" / "traces.sqlite"
    with TraceStore(db_path) as store:
        assert store.db_path == db_path
        assert store.redact_secrets is True
        assert store.redactor is not None

        conn = sqlite3.connect(db_path)
        try:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(journal_mode).lower() == "wal"

            migrations = conn.execute(
                "SELECT version, description FROM schema_migrations"
            ).fetchall()
            assert len(migrations) == 1
            assert migrations[0][0] == 1
        finally:
            conn.close()

    # Re-opening is idempotent
    with TraceStore(db_path) as store2:
        assert store2.list_runs() == []


def test_store_crud_save_append_finalize_and_delete(
    tmp_path: Path,
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Full lifecycle: create_run, append_step, finalize_run, save_run, list_runs, delete_run."""
    db_path = tmp_path / "crud.sqlite"
    with TraceStore(db_path) as store:
        run = RunRecord(
            run_id="run-alpha-001",
            name="planner",
            status=RunStatus.RUNNING,
            tags=["prod", "v1"],
            metadata={"env": "test"},
        )
        created = store.create_run(run)
        assert created.run_id == "run-alpha-001"

        # Duplicate create_run fails cleanly
        with pytest.raises(TraceStoreError):
            store.create_run(run)

        step1 = make_step(
            step_index=1,
            run_id="run-alpha-001",
            kind=StepKind.LLM,
            name="gpt-4o",
            tokens=TokenUsage(prompt_tokens=100, completion_tokens=50, cost_usd=0.003),
            state_snapshot={"phase": "plan"},
        )
        step2 = make_step(
            step_index=2,
            run_id="run-alpha-001",
            kind=StepKind.TOOL,
            name="web_search",
        )
        store.append_step(step1)
        store.append_step(step2)

        # Appending to non-existent run raises RunNotFoundError
        with pytest.raises(RunNotFoundError):
            store.append_step(make_step(step_index=1, run_id="missing-run"))

        finalized = store.finalize_run(
            "run-alpha-001",
            status=RunStatus.COMPLETED,
            duration_ms=123.4,
            metadata={"env": "test", "done": True},
        )
        assert finalized.status == RunStatus.COMPLETED
        assert finalized.total_steps == 2
        assert finalized.total_tokens == 150
        assert finalized.total_cost_usd == pytest.approx(0.003)
        assert finalized.duration_ms == pytest.approx(123.4)
        assert finalized.metadata == {"env": "test", "done": True}
        assert len(finalized.steps) == 2

        with pytest.raises(RunNotFoundError):
            store.finalize_run("no-such-run", status=RunStatus.FAILED)

        # Upsert via save_run replaces steps atomically
        updated = finalized.model_copy(
            update={
                "name": "planner-v2",
                "steps": [step1],
                "total_steps": 1,
            }
        )
        store.save_run(updated)
        reloaded = store.get_run("run-alpha-001", include_steps=True)
        assert reloaded.name == "planner-v2"
        assert len(reloaded.steps) == 1
        assert reloaded.total_tokens == 150

        # Child run lineage + ON DELETE SET NULL
        child = make_run(
            run_id="run-child-001",
            name="planner-replay",
            status=RunStatus.REPLAYED,
            parent_run_id="run-alpha-001",
            fork_from_step=1,
            tags=["replay"],
        )
        store.create_run(child)
        children = store.get_child_runs("run-alpha-001")
        assert [c.run_id for c in children] == ["run-child-001"]

        assert store.delete_run("run-alpha-001") is True
        assert store.delete_run("run-alpha-001") is False
        with pytest.raises(RunNotFoundError):
            store.get_run("run-alpha-001")

        # Child survives with parent_run_id set to NULL
        orphan_child = store.get_run("run-child-001", include_steps=False)
        assert orphan_child.parent_run_id is None
        assert orphan_child.steps == []


def test_store_prefix_search_and_list_filters(tmp_path: Path) -> None:
    """find_run_by_prefix resolves exact/unique prefixes and rejects empty/ambiguous ones."""
    with TraceStore(":memory:") as store:
        base_time = datetime(2026, 2, 1, 10, 0, 0, tzinfo=UTC)
        store.create_run(
            RunRecord(
                run_id="abcd1111",
                name="agent-a",
                status=RunStatus.COMPLETED,
                started_at=base_time,
                tags=["ci", "fast"],
            )
        )
        store.create_run(
            RunRecord(
                run_id="abcd2222",
                name="agent-b",
                status=RunStatus.FAILED,
                started_at=base_time + timedelta(seconds=10),
                tags=["ci"],
            )
        )
        store.create_run(
            RunRecord(
                run_id="ffff9999",
                name="agent-a",
                status=RunStatus.COMPLETED,
                started_at=base_time + timedelta(seconds=20),
                tags=["nightly"],
            )
        )

        assert store.find_run_by_prefix("abcd1111").run_id == "abcd1111"
        assert store.find_run_by_prefix("ffff").run_id == "ffff9999"

        with pytest.raises(TraceStoreError, match="empty"):
            store.find_run_by_prefix("   ")
        with pytest.raises(RunNotFoundError):
            store.find_run_by_prefix("zzzz")
        with pytest.raises(TraceStoreError, match="Ambiguous"):
            store.find_run_by_prefix("abcd")

        # Ordering is newest-first
        all_runs = store.list_runs()
        assert [r.run_id for r in all_runs] == ["ffff9999", "abcd2222", "abcd1111"]

        assert [r.run_id for r in store.list_runs(status=RunStatus.FAILED)] == ["abcd2222"]
        assert [r.run_id for r in store.list_runs(name="agent-a")] == ["ffff9999", "abcd1111"]
        assert [r.run_id for r in store.list_runs(tag="ci", limit=1, offset=1)] == ["abcd1111"]
        assert len(store.list_runs(include_steps=True)) == 3


def test_store_redacts_secrets_before_sqlite_write(
    tmp_path: Path,
    make_step: Callable[..., StepRecord],
) -> None:
    """Raw SQLite rows and file bytes must never contain secrets when redact_secrets=True."""
    db_path = tmp_path / "redacted.sqlite"
    secret = "sk-proj-SuperSecretOpenAIKey1234567890"
    aws_key = "AKIAIOSFODNN7EXAMPLE"

    with TraceStore(db_path, redact_secrets=True) as store:
        store.create_run(
            RunRecord(
                run_id="run-sec-1",
                name="secret-agent",
                metadata={"api_key": "raw-api-key-val", "note": f"key={secret}"},
                error=f"Boom with {aws_key}",
            )
        )
        store.append_step(
            make_step(
                step_index=1,
                run_id="run-sec-1",
                input_data={"Authorization": f"Bearer {secret}"},
                output_data={"body": f"returned {aws_key}"},
                state_snapshot={"password": "my-db-password"},
                error=f"Step failed: {secret}",
                metadata={"token": "step-token-xyz"},
            )
        )

    # Inspect raw SQLite rows directly
    conn = sqlite3.connect(db_path)
    try:
        run_row = conn.execute(
            "SELECT metadata_json, error FROM runs WHERE run_id = ?", ("run-sec-1",)
        ).fetchone()
        step_row = conn.execute(
            "SELECT input_json, output_json, state_snapshot_json, error, metadata_json "
            "FROM steps WHERE run_id = ?",
            ("run-sec-1",),
        ).fetchone()
    finally:
        conn.close()

    combined = " ".join(str(col) for col in (*run_row, *step_row))
    for leaked in (secret, aws_key, "raw-api-key-val", "my-db-password", "step-token-xyz"):
        assert leaked not in combined
    assert "[REDACTED]" in combined


def test_store_allows_unredacted_when_disabled(
    tmp_path: Path,
    make_step: Callable[..., StepRecord],
) -> None:
    """When redact_secrets=False, payloads are stored as-is (still safe-serialized)."""
    with TraceStore(":memory:", redact_secrets=False) as store:
        store.create_run(RunRecord(run_id="r-raw", name="raw", error="token=abc123"))
        store.append_step(
            make_step(step_index=1, run_id="r-raw", input_data={"api_key": "keep-me"})
        )
        loaded = store.get_run("r-raw")
        assert loaded.error == "token=abc123"
        assert loaded.steps[0].input_data == {"api_key": "keep-me"}


def test_store_concurrent_threaded_writes(
    tmp_path: Path,
    make_step: Callable[..., StepRecord],
) -> None:
    """Multiple threads writing runs and steps concurrently succeed without SQLITE_BUSY."""
    db_path = tmp_path / "concurrent.sqlite"
    errors: list[Exception] = []

    with TraceStore(db_path) as store:

        def worker(idx: int) -> None:
            try:
                rid = f"thread-run-{idx}"
                store.create_run(RunRecord(run_id=rid, name=f"worker-{idx}"))
                for step_i in range(1, 6):
                    store.append_step(
                        make_step(step_index=step_i, run_id=rid, name=f"tool-{step_i}")
                    )
                store.finalize_run(rid, status=RunStatus.COMPLETED)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        runs = store.list_runs(limit=50)
        assert len(runs) == 8
        for r in runs:
            assert r.total_steps == 5
            assert r.status == RunStatus.COMPLETED


def test_store_corrupted_db_and_closed_store_errors(tmp_path: Path) -> None:
    """Corrupted SQLite files and operations on closed stores raise TraceStoreError."""
    corrupt_path = tmp_path / "corrupt.sqlite"
    corrupt_path.write_bytes(b"not a valid sqlite database header at all!!!")
    with pytest.raises(TraceStoreError):
        TraceStore(corrupt_path)

    store = TraceStore(":memory:")
    store.close()
    # Second close is safe
    store.close()
    with pytest.raises(TraceStoreError, match="closed"):
        store.list_runs()


def test_store_large_500kb_payload_and_unicode_emoji(
    tmp_path: Path,
    make_step: Callable[..., StepRecord],
) -> None:
    """Large 500KB+ outputs and unicode/emoji strings round-trip losslessly."""
    db_path = tmp_path / "large.sqlite"
    big_text = "🚀 日本語テスト café " * 30_000  # > 500 KB UTF-8
    assert len(big_text.encode("utf-8")) > 500_000

    with TraceStore(db_path) as store:
        store.create_run(RunRecord(run_id="run-big", name="emoji-agent 🐛"))
        store.append_step(
            make_step(
                step_index=1,
                run_id="run-big",
                input_data={"prompt": "مرحبا 👩‍💻"},
                output_data={"blob": big_text},
            )
        )
        loaded = store.get_run("run-big")
        assert loaded.name == "emoji-agent 🐛"
        assert loaded.steps[0].input_data == {"prompt": "مرحبا 👩‍💻"}
        assert loaded.steps[0].output_data == {"blob": big_text}


def test_store_regression_name_tags_redaction_like_escaping_corrupt_row_and_init_race(
    tmp_path: Path,
    make_step: Callable[..., StepRecord],
) -> None:
    """Regression: run/step name & tags redaction, LIKE escaping, corrupt row, init race."""
    # HIGH-03: run.name, run.tags, and step.name are redacted before SQLite write
    db_sec = tmp_path / "sec_meta.sqlite"
    secret = "sk-ant-api03-NameTagSecret1234567890abcdef"
    with TraceStore(db_sec, redact_secrets=True) as store:
        store.create_run(
            RunRecord(
                run_id="run-meta-sec",
                name=f"agent-{secret}",
                tags=[f"tag-{secret}"],
            )
        )
        store.append_step(make_step(step_index=1, run_id="run-meta-sec", name=f"tool-{secret}"))

    conn = sqlite3.connect(db_sec)
    try:
        raw_run = conn.execute(
            "SELECT name, tags_json FROM runs WHERE run_id = ?", ("run-meta-sec",)
        ).fetchone()
        raw_step = conn.execute(
            "SELECT name FROM steps WHERE run_id = ?", ("run-meta-sec",)
        ).fetchone()
    finally:
        conn.close()
    assert secret not in " ".join(str(x) for x in (*raw_run, *raw_step))

    # MEDIUM-02: LIKE wildcards (% and _) in find_run_by_prefix are escaped literally
    with TraceStore(":memory:") as store:
        store.create_run(RunRecord(run_id="run_alpha_1", name="a"))
        store.create_run(RunRecord(run_id="runXalphaX2", name="b"))
        with pytest.raises(RunNotFoundError):
            store.find_run_by_prefix("%")
        assert store.find_run_by_prefix("run_alpha").run_id == "run_alpha_1"

    # MEDIUM-04: Corrupted row values raise TraceStoreError (not raw ValueError)
    db_corrupt_row = tmp_path / "corrupt_row.sqlite"
    with TraceStore(db_corrupt_row) as store:
        store.create_run(RunRecord(run_id="r-bad-ts", name="bad"))
    conn = sqlite3.connect(db_corrupt_row)
    try:
        conn.execute("UPDATE runs SET started_at = 'not-a-timestamp' WHERE run_id = 'r-bad-ts'")
        conn.commit()
    finally:
        conn.close()
    with TraceStore(db_corrupt_row) as store, pytest.raises(TraceStoreError):
        store.get_run("r-bad-ts")

    # HIGH-06: Simultaneous TraceStore initialization on a brand-new DB has no lock race
    race_db = tmp_path / "race_init.sqlite"
    race_errors: list[Exception] = []
    barrier = threading.Barrier(6)

    def init_worker() -> None:
        try:
            barrier.wait()
            with TraceStore(race_db) as s:
                s.list_runs()
        except Exception as exc:
            race_errors.append(exc)

    threads = [threading.Thread(target=init_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert race_errors == []


def test_prune_runs_older_than_days_cascades_steps(tmp_path: Path) -> None:
    """prune_runs(older_than_days=...) deletes old runs and cascades to steps."""
    db_path = tmp_path / "prune_age.sqlite"
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
    with TraceStore(db_path) as store:
        old_run = RunRecord(
            run_id="run-old-001",
            name="old-agent",
            status=RunStatus.COMPLETED,
            started_at=now - timedelta(days=20),
            steps=[
                StepRecord(
                    step_index=1,
                    run_id="run-old-001",
                    kind=StepKind.TOOL,
                    name="lookup",
                )
            ],
        )
        fresh_run = RunRecord(
            run_id="run-fresh-001",
            name="fresh-agent",
            status=RunStatus.COMPLETED,
            started_at=now - timedelta(days=2),
            steps=[
                StepRecord(
                    step_index=1,
                    run_id="run-fresh-001",
                    kind=StepKind.TOOL,
                    name="lookup",
                )
            ],
        )
        store.save_run(old_run)
        store.save_run(fresh_run)

        dry = store.prune_runs(older_than_days=14, dry_run=True, now=now)
        assert [r.run_id for r in dry] == ["run-old-001"]
        assert len(store.list_runs()) == 2
        assert len(store.get_steps("run-old-001")) == 1

        deleted = store.prune_runs(older_than_days=14, vacuum=True, now=now)
        assert [r.run_id for r in deleted] == ["run-old-001"]
        assert [r.run_id for r in store.list_runs()] == ["run-fresh-001"]
        assert store.get_steps("run-old-001") == []
        assert len(store.get_steps("run-fresh-001")) == 1


def test_prune_runs_keep_last_combined_and_edge_cases(tmp_path: Path) -> None:
    """prune_runs supports keep_last, combined criteria, empty DB, and input validation."""
    db_path = tmp_path / "prune_keep.sqlite"
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
    with TraceStore(db_path) as store:
        assert store.prune_runs(keep_last=5, now=now) == []

        with pytest.raises(ValueError, match="at least one"):
            store.prune_runs()
        with pytest.raises(ValueError, match="older_than_days"):
            store.prune_runs(older_than_days=-1)
        with pytest.raises(ValueError, match="keep_last"):
            store.prune_runs(keep_last=-1)

        for idx, days_ago in enumerate((30, 10, 5, 1), start=1):
            store.save_run(
                RunRecord(
                    run_id=f"run-00{idx}",
                    name=f"agent-{idx}",
                    status=RunStatus.COMPLETED,
                    started_at=now - timedelta(days=days_ago),
                )
            )

        deleted = store.prune_runs(older_than_days=20, keep_last=2, now=now)
        assert {r.run_id for r in deleted} == {"run-001", "run-002"}
        assert [r.run_id for r in store.list_runs()] == ["run-004", "run-003"]

        cleared = store.prune_runs(keep_last=0, now=now)
        assert len(cleared) == 2
        assert store.list_runs() == []
