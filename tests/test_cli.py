"""End-to-end Typer CliRunner tests for all agent-pdb CLI commands."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_pdb import __version__
from agent_pdb.cli import app
from agent_pdb.models import RunRecord, RunStatus, StepKind, StepRecord, TokenUsage
from agent_pdb.store import TraceStore

runner = CliRunner()


def _seed_db(db_path: Path) -> tuple[str, str]:
    """Populate a SQLite database with two runs and return (run_a_id, run_b_id)."""
    with TraceStore(db_path) as store:
        run_a = RunRecord(
            run_id="aaaa11112222",
            name="support-agent",
            status=RunStatus.COMPLETED,
            duration_ms=120.0,
            total_steps=2,
            total_tokens=60,
            total_cost_usd=0.001,
            tags=["ci"],
            steps=[
                StepRecord(
                    step_index=1,
                    run_id="aaaa11112222",
                    kind=StepKind.TOOL,
                    name="search_docs",
                    duration_ms=20.0,
                    input_data={"query": "refund"},
                    output_data={"hits": 2},
                    state_snapshot={"step": 1},
                    metadata={"source": "kb"},
                ),
                StepRecord(
                    step_index=2,
                    run_id="aaaa11112222",
                    kind=StepKind.LLM,
                    name="mock-llm",
                    duration_ms=100.0,
                    input_data={"prompt": "answer"},
                    output_data={"answer": "ok"},
                    tokens=TokenUsage(prompt_tokens=40, completion_tokens=20, cost_usd=0.001),
                ),
            ],
        )
        run_b = RunRecord(
            run_id="bbbb33334444",
            name="support-agent",
            status=RunStatus.FAILED,
            duration_ms=250.0,
            parent_run_id="aaaa11112222",
            fork_from_step=2,
            total_steps=2,
            total_tokens=90,
            total_cost_usd=0.002,
            error="RuntimeError: bad reply",
            steps=[
                StepRecord(
                    step_index=1,
                    run_id="bbbb33334444",
                    kind=StepKind.TOOL,
                    name="search_docs",
                    duration_ms=20.0,
                    input_data={"query": "refund"},
                    output_data={"hits": 2},
                    state_snapshot={"step": 1},
                    replayed=True,
                ),
                StepRecord(
                    step_index=2,
                    run_id="bbbb33334444",
                    kind=StepKind.LLM,
                    name="mock-llm",
                    duration_ms=230.0,
                    input_data={"prompt": "answer"},
                    output_data={"answer": "wrong"},
                    error="bad reply",
                    error_type="RuntimeError",
                    tokens=TokenUsage(prompt_tokens=60, completion_tokens=30, cost_usd=0.002),
                ),
            ],
        )
        store.create_run(run_a)
        store.create_run(run_b)
    return run_a.run_id, run_b.run_id


def test_cli_version_and_init(tmp_path: Path) -> None:
    """--version prints version; init scaffolds .agent-pdb.toml and sample_agent.py."""
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert __version__ in res_ver.output

    target_dir = tmp_path / "proj"
    res_init = runner.invoke(app, ["init", "--dir", str(target_dir)])
    assert res_init.exit_code == 0
    assert (target_dir / ".agent-pdb.toml").is_file()
    assert (target_dir / "sample_agent.py").is_file()

    # Second init without --force skips existing files
    res_skip = runner.invoke(app, ["init", "--dir", str(target_dir)])
    assert res_skip.exit_code == 0
    assert "Skipped" in res_skip.output

    # With --force overwrites
    res_force = runner.invoke(app, ["init", "--dir", str(target_dir), "--force"])
    assert res_force.exit_code == 0
    assert "Created" in res_force.output


def test_cli_list_inspect_diff_and_errors(tmp_path: Path) -> None:
    """list, inspect (--full), diff, and missing-ID / empty-DB error paths work."""
    empty_db = tmp_path / "empty.sqlite"
    res_empty = runner.invoke(app, ["--db", str(empty_db), "list"])
    assert res_empty.exit_code == 0
    assert "No recorded runs found." in res_empty.output

    db_path = tmp_path / "traces.sqlite"
    run_a, run_b = _seed_db(db_path)

    res_list = runner.invoke(app, ["--db", str(db_path), "list"])
    assert res_list.exit_code == 0
    assert "aaaa11112222" in res_list.output
    assert "bbbb33334444" in res_list.output

    res_inspect = runner.invoke(app, ["--db", str(db_path), "inspect", run_a[:6], "--full"])
    assert res_inspect.exit_code == 0
    assert "support-agent" in res_inspect.output
    assert "search_docs" in res_inspect.output

    res_inspect_b = runner.invoke(app, ["--db", str(db_path), "inspect", run_b[:6], "--full"])
    assert res_inspect_b.exit_code == 0
    assert "bad reply" in res_inspect_b.output

    res_missing = runner.invoke(app, ["--db", str(db_path), "inspect", "zzzz9999"])
    assert res_missing.exit_code == 1

    res_diff = runner.invoke(app, ["--db", str(db_path), "diff", run_a[:6], run_b[:6]])
    assert res_diff.exit_code == 0
    assert "First diverging step: #2" in res_diff.output

    res_diff_err = runner.invoke(app, ["--db", str(db_path), "diff", run_a[:6], "nope"])
    assert res_diff_err.exit_code == 1


def test_cli_step_command(tmp_path: Path) -> None:
    """step launches InteractiveStepper and exits cleanly on 'q'."""
    db_path = tmp_path / "step.sqlite"
    run_a, _ = _seed_db(db_path)

    res = runner.invoke(app, ["--db", str(db_path), "step", run_a[:6]], input="n\nq\n")
    assert res.exit_code == 0
    assert "Debugging run" in res.output

    res_missing = runner.invoke(app, ["--db", str(db_path), "step", "missing"])
    assert res_missing.exit_code == 1


def test_cli_replay_dry_run_script_override_and_errors(tmp_path: Path) -> None:
    """replay supports --dry-run, --script, --override-output, and validates bounds/args."""
    db_path = tmp_path / "replay.sqlite"
    script_file = tmp_path / "my_agent.py"
    script_file.write_text(
        """
from agent_pdb import AgentSession, trace_llm, trace_tool

@trace_tool(name="step_one")
def step_one() -> dict[str, int]:
    return {"x": 10}

@trace_llm(name="step_two")
def step_two(prev: dict[str, int]) -> dict[str, int]:
    return {"total": prev["x"] + 5}

def run_agent() -> dict[str, int]:
    a = step_one()
    return step_two(a)

def record(db_path: str) -> str:
    with AgentSession(name="cli-replay-agent", db_path=db_path) as s:
        run_agent()
    return s.run_id
""",
        encoding="utf-8",
    )

    # Record parent run using the script
    import importlib.util

    spec = importlib.util.spec_from_file_location("_test_cli_agent", script_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parent_id: str = mod.record(str(db_path))

    # 1. Dry run
    res_dry = runner.invoke(
        app,
        [
            "--db",
            str(db_path),
            "replay",
            parent_id[:8],
            "--from-step",
            "2",
            "--override-output",
            '1={"x": 100}',
            "--dry-run",
        ],
    )
    assert res_dry.exit_code == 0
    assert "MOCKED (override)" in res_dry.output
    assert "LIVE" in res_dry.output

    # 2. Missing --target/--script without --dry-run
    res_no_target = runner.invoke(
        app,
        ["--db", str(db_path), "replay", parent_id[:8], "--from-step", "2"],
    )
    assert res_no_target.exit_code == 1

    # Invalid --override-output formats
    assert (
        runner.invoke(
            app,
            ["--db", str(db_path), "replay", parent_id[:8], "--override-output", "no-equals"],
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            app,
            ["--db", str(db_path), "replay", parent_id[:8], "--override-output", "0=123"],
        ).exit_code
        != 0
    )

    # 3. Out-of-range --from-step
    res_oob = runner.invoke(
        app,
        ["--db", str(db_path), "replay", parent_id[:8], "--from-step", "99", "--dry-run"],
    )
    assert res_oob.exit_code == 1

    # 4. Real --script replay with --override-output
    res_live = runner.invoke(
        app,
        [
            "--db",
            str(db_path),
            "replay",
            parent_id[:8],
            "--from-step",
            "2",
            "--script",
            f"{script_file}:run_agent",
            "--override-output",
            '1={"x": 100}',
        ],
    )
    assert res_live.exit_code == 0
    assert "Replay Complete" in res_live.output

    with TraceStore(db_path) as store:
        children = store.get_child_runs(parent_id)
        assert len(children) == 1
        child = store.get_run(children[0].run_id)
        assert child.steps[0].replayed is True
        assert child.steps[1].output_data == {"total": 105}


def test_cli_export_all_formats(tmp_path: Path) -> None:
    """export writes json, html, and junit to file or stdout."""
    db_path = tmp_path / "export.sqlite"
    run_a, _ = _seed_db(db_path)

    # Stdout JSON
    res_json = runner.invoke(app, ["--db", str(db_path), "export", run_a[:6], "--format", "json"])
    assert res_json.exit_code == 0
    assert json.loads(res_json.output)["run_id"] == run_a

    # File HTML
    html_out = tmp_path / "out" / "report.html"
    res_html = runner.invoke(
        app,
        ["--db", str(db_path), "export", run_a[:6], "--format", "html", "--output", str(html_out)],
    )
    assert res_html.exit_code == 0
    assert html_out.is_file()
    assert "<!DOCTYPE html>" in html_out.read_text(encoding="utf-8")

    # File JUnit
    junit_out = tmp_path / "out" / "report.xml"
    res_junit = runner.invoke(
        app,
        [
            "--db",
            str(db_path),
            "export",
            run_a[:6],
            "--format",
            "junit",
            "--output",
            str(junit_out),
        ],
    )
    assert res_junit.exit_code == 0
    ET.fromstring(junit_out.read_text(encoding="utf-8"))


def test_cli_check_pass_fail_junit_markdown_and_targets(tmp_path: Path) -> None:
    """check supports run ID, SQLite DB, JSON file, dir, contract overrides, junit & markdown."""
    db_path = tmp_path / "check.sqlite"
    run_a, run_b = _seed_db(db_path)

    junit_file = tmp_path / "check.xml"
    md_file = tmp_path / "summary.md"

    # Passing single run check with overrides + junit + markdown summary
    res_pass = runner.invoke(
        app,
        [
            "--db",
            str(db_path),
            "check",
            run_a[:6],
            "--max-steps",
            "5",
            "--max-duration-ms",
            "500",
            "--max-tokens",
            "100",
            "--max-cost-usd",
            "0.05",
            "--required-tool",
            "search_docs",
            "--forbidden-tool",
            "drop_db",
            "--junit",
            str(junit_file),
            "--markdown-summary",
            str(md_file),
        ],
    )
    assert res_pass.exit_code == 0
    assert junit_file.is_file()
    assert md_file.is_file()
    assert "(PASS)" in md_file.read_text(encoding="utf-8")

    # Failing run check exits 1
    res_fail = runner.invoke(
        app,
        ["--db", str(db_path), "check", run_b[:6], "--max-steps", "1"],
    )
    assert res_fail.exit_code == 1

    # Check exported JSON file & directory of JSON files
    json_dir = tmp_path / "traces_json"
    json_dir.mkdir()
    json_file = json_dir / "run_a.json"
    res_exp = runner.invoke(
        app,
        ["--db", str(db_path), "export", run_a, "--format", "json", "--output", str(json_file)],
    )
    assert res_exp.exit_code == 0

    assert runner.invoke(app, ["check", str(json_file), "--max-steps", "5"]).exit_code == 0
    assert runner.invoke(app, ["check", str(json_dir), "--max-steps", "5"]).exit_code == 0
    # Checking whole SQLite DB fails because run_b has status=failed
    assert runner.invoke(app, ["check", str(db_path)]).exit_code == 1


def test_cli_ui_command_invokes_serve_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ui command passes host, port, and no_browser cleanly to serve_ui."""
    db_path = tmp_path / "ui.sqlite"
    called: dict[str, Any] = {}

    def fake_serve_ui(
        store: Any,
        *,
        host: str,
        port: int,
        open_browser: bool,
        redactor: Any,
    ) -> None:
        called["host"] = host
        called["port"] = port
        called["open_browser"] = open_browser

    monkeypatch.setattr("agent_pdb.cli.serve_ui", fake_serve_ui)
    res = runner.invoke(
        app,
        ["--db", str(db_path), "ui", "--host", "127.0.0.1", "--port", "9090", "--no-browser"],
    )
    assert res.exit_code == 0
    assert called == {"host": "127.0.0.1", "port": 9090, "open_browser": False}


def test_cli_regression_rich_markup_secret_redaction_dry_run_bounds_and_oserror(
    tmp_path: Path,
) -> None:
    """Regression: Rich markup safety, terminal redaction, dry-run override bounds, OSError."""
    db_path = tmp_path / "unredacted.sqlite"
    secret = "sk-proj-CliLeakRegressionSecret12345678"
    markup_str = "[/bold][/red][cyan]evil[/cyan]"

    # Create an UNREDACTED DB to prove CLI commands always re-redact before printing
    with TraceStore(db_path, redact_secrets=False) as store:
        r1 = RunRecord(
            run_id="mark1111aaaa",
            name=f"run {markup_str} {secret}",
            status=RunStatus.FAILED,
            total_steps=1,
            tags=[markup_str, f"tag-{secret}"],
            error=f"Err {markup_str} {secret}",
            steps=[
                StepRecord(
                    step_index=1,
                    run_id="mark1111aaaa",
                    kind=StepKind.TOOL,
                    name=f"tool {markup_str} {secret}",
                    input_data={"prompt": markup_str, "api_key": "raw-cli-secret"},
                    output_data={"out": f"{markup_str} {secret}"},
                    state_snapshot={"note": markup_str},
                    error=f"step {markup_str} {secret}",
                    error_type="ValueError",
                    metadata={"k": markup_str},
                )
            ],
        )
        r2 = RunRecord(
            run_id="mark2222bbbb",
            name="clean-run",
            status=RunStatus.COMPLETED,
            total_steps=1,
            steps=[
                StepRecord(
                    step_index=1,
                    run_id="mark2222bbbb",
                    kind=StepKind.TOOL,
                    name="clean_tool",
                    input_data={"prompt": "ok"},
                    output_data={"out": "ok"},
                )
            ],
        )
        store.create_run(r1)
        store.create_run(r2)

    # All commands must succeed (no MarkupError) AND never leak raw secrets
    for args in (
        ["--db", str(db_path), "list"],
        ["--db", str(db_path), "inspect", "mark1111", "--full"],
        ["--db", str(db_path), "diff", "mark1111", "mark2222"],
        ["--db", str(db_path), "replay", "mark1111", "--from-step", "1", "--dry-run"],
    ):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, f"Command {args} failed: {res.output}"
        assert secret not in res.output
        assert "raw-cli-secret" not in res.output

    # `check` exits 1 (failed run) but must NOT crash with MarkupError or leak secrets
    res_check = runner.invoke(app, ["--db", str(db_path), "check", "mark1111"])
    assert res_check.exit_code == 1
    assert "MarkupError" not in res_check.output
    assert secret not in res_check.output

    # External unredacted JSON trace file checked via `check` also redacts terminal output
    ext_json = tmp_path / "external_unredacted.json"
    ext_json.write_text(r1.model_dump_json(), encoding="utf-8")
    res_ext = runner.invoke(app, ["check", str(ext_json)])
    assert res_ext.exit_code == 1
    assert secret not in res_ext.output

    # Out-of-range --override-output in replay --dry-run must exit 1
    res_dry_oob = runner.invoke(
        app,
        [
            "--db",
            str(db_path),
            "replay",
            "mark1111",
            "--from-step",
            "1",
            "--override-output",
            "99=123",
            "--dry-run",
        ],
    )
    assert res_dry_oob.exit_code == 1

    # OSError when --output points to an existing directory exits 1 cleanly
    out_dir = tmp_path / "is_a_dir"
    out_dir.mkdir()
    res_oserr = runner.invoke(
        app,
        ["--db", str(db_path), "export", "mark2222", "--format", "json", "--output", str(out_dir)],
    )
    assert res_oserr.exit_code == 1


def test_cli_prune_dry_run_delete_vacuum_and_validation(tmp_path: Path) -> None:
    """agent-pdb prune validates flags and handles dry-run, retention, vacuum, and empty DB."""
    from datetime import UTC, datetime, timedelta

    db_path = tmp_path / "prune_cli.sqlite"

    missing = runner.invoke(app, ["--db", str(db_path), "prune"])
    assert missing.exit_code == 2

    empty = runner.invoke(app, ["--db", str(db_path), "prune", "--keep-last", "5"])
    assert empty.exit_code == 0
    assert "No runs matched" in empty.output

    now = datetime.now(UTC)
    with TraceStore(db_path) as store:
        store.save_run(
            RunRecord(
                run_id="old111111111",
                name="old-agent",
                status=RunStatus.COMPLETED,
                started_at=now - timedelta(days=30),
                steps=[
                    StepRecord(
                        step_index=1,
                        run_id="old111111111",
                        kind=StepKind.TOOL,
                        name="step1",
                    )
                ],
            )
        )
        store.save_run(
            RunRecord(
                run_id="mid222222222",
                name="mid-agent",
                status=RunStatus.COMPLETED,
                started_at=now - timedelta(days=5),
            )
        )
        store.save_run(
            RunRecord(
                run_id="new333333333",
                name="new-agent",
                status=RunStatus.COMPLETED,
                started_at=now - timedelta(hours=1),
            )
        )

    dry = runner.invoke(
        app, ["--db", str(db_path), "prune", "--older-than-days", "14", "--dry-run"]
    )
    assert dry.exit_code == 0
    assert "old111111111" in dry.output
    assert "Dry run: would delete 1 run(s)." in dry.output
    with TraceStore(db_path) as store:
        assert len(store.list_runs()) == 3

    by_age = runner.invoke(
        app, ["--db", str(db_path), "prune", "--older-than-days", "14", "--vacuum"]
    )
    assert by_age.exit_code == 0
    assert "Deleted 1 run(s). Vacuumed database." in by_age.output
    with TraceStore(db_path) as store:
        assert [r.run_id for r in store.list_runs()] == ["new333333333", "mid222222222"]
        assert store.get_steps("old111111111") == []

    by_keep = runner.invoke(app, ["--db", str(db_path), "prune", "--keep-last", "1"])
    assert by_keep.exit_code == 0
    assert "Deleted 1 run(s)." in by_keep.output
    with TraceStore(db_path) as store:
        assert [r.run_id for r in store.list_runs()] == ["new333333333"]
