"""Typer + Rich command-line interface for agent-pdb."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent_pdb import __version__
from agent_pdb.checker import ContractLoadError, check_runs, load_contract
from agent_pdb.config import CONFIG_FILENAME, ConfigError, load_config, resolve_db_path
from agent_pdb.diff import diff_runs
from agent_pdb.models import (
    AgentPdbConfig,
    CheckContract,
    RunRecord,
    RunStatus,
    StepKind,
)
from agent_pdb.redactor import Redactor
from agent_pdb.replay import ReplayEngine, ReplayError
from agent_pdb.reporting.exporters import (
    export_html,
    export_json,
    export_junit,
    format_markdown_summary,
)
from agent_pdb.stepper import InteractiveStepper
from agent_pdb.store import RunNotFoundError, TraceStore, TraceStoreError
from agent_pdb.web.server import is_loopback_host, serve_ui

app = typer.Typer(
    name="agent-pdb",
    help="pdb for AI agents — record, inspect, diff, check, and time-travel replay agent runs.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

_console = Console()
_err_console = Console(stderr=True)

_STATUS_STYLES: dict[RunStatus, str] = {
    RunStatus.COMPLETED: "bold green",
    RunStatus.FAILED: "bold red",
    RunStatus.REPLAYED: "bold magenta",
    RunStatus.RUNNING: "bold yellow",
}

_KIND_STYLES: dict[StepKind, str] = {
    StepKind.LLM: "cyan",
    StepKind.TOOL: "green",
    StepKind.STATE: "blue",
    StepKind.ERROR: "bold red",
    StepKind.AGENT: "yellow",
}

_DEFAULT_CONFIG_TOML = """# agent-pdb configuration
[agent_pdb]
trace_dir = ".agent_pdb"
db_name = "traces.sqlite"
redact_secrets = true
custom_redaction_patterns = []
default_host = "127.0.0.1"
default_port = 8765

# Optional default CI regression contract for `agent-pdb check`
[check]
max_steps = 25
max_duration_ms = 60000.0
max_tokens = 20000
max_cost_usd = 0.50
required_tools = []
forbidden_tools = []
allowed_statuses = ["completed", "replayed"]
"""

_SAMPLE_AGENT_PY = '''"""Sample agent demonstrating agent-pdb recording and replay."""

from __future__ import annotations

from agent_pdb import AgentSession, trace_llm, trace_tool


@trace_tool(name="search_docs")
def search_docs(query: str) -> list[str]:
    """Simulate a local documentation lookup tool."""
    return [f"doc://guide/{query.replace(' ', '_')}", "doc://faq/debugging"]


@trace_llm(name="mock-planner")
def plan_answer(query: str, docs: list[str]) -> dict[str, object]:
    """Simulate an LLM planning call with token usage metadata."""
    return {
        "answer": f"Found {len(docs)} reference(s) for '{query}'.",
        "sources": docs,
        "usage": {
            "prompt_tokens": 42,
            "completion_tokens": 18,
            "total_tokens": 60,
            "cost_usd": 0.00012,
        },
    }


def run_sample_agent(query: str = "time-travel replay") -> dict[str, object]:
    """Execute a small two-step agent workflow."""
    docs = search_docs(query)
    return plan_answer(query, docs)


def main() -> None:
    """Record a sample run into .agent_pdb/traces.sqlite."""
    with AgentSession(name="sample-agent", tags=["demo"]) as session:
        result = run_sample_agent()
        session.snapshot({"phase": "done", "answer": result["answer"]})
    print(f"Recorded run: {session.run_id}")


if __name__ == "__main__":
    main()
'''


class ExportFormat(StrEnum):
    """Supported export output formats."""

    JSON = "json"
    HTML = "html"
    JUNIT = "junit"


@dataclass
class _CliState:
    """Shared CLI options resolved in the root Typer callback."""

    db_path: Path | None = None
    trace_dir: Path | None = None
    config_path: Path | None = None
    redact_patterns: tuple[str, ...] = ()


def _version_callback(value: bool) -> None:
    """Print version and exit when ``--version`` is passed."""
    if value:
        _console.print(f"agent-pdb {__version__}")
        raise typer.Exit(0)


@app.callback()
def main_callback(
    ctx: typer.Context,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Explicit path to the SQLite trace database."),
    ] = None,
    trace_dir: Annotated[
        Path | None,
        typer.Option("--trace-dir", help="Directory containing traces.sqlite."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            help="Path to a TOML config file (.agent-pdb.toml, agent-pdb.toml, or pyproject.toml).",
        ),
    ] = None,
    redact_pattern: Annotated[
        list[str] | None,
        typer.Option(
            "--redact-pattern",
            help="Additional regex pattern to redact from traces (repeatable).",
        ),
    ] = None,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the agent-pdb version and exit.",
        ),
    ] = False,
) -> None:
    """Configure shared storage and configuration options for all subcommands."""
    _ = version
    ctx.obj = _CliState(
        db_path=db,
        trace_dir=trace_dir,
        config_path=config,
        redact_patterns=tuple(redact_pattern or ()),
    )


def _get_state(ctx: typer.Context) -> _CliState:
    """Extract the shared CLI state from a Typer context."""
    obj = ctx.obj
    if isinstance(obj, _CliState):
        return obj
    return _CliState()


def _load_runtime_config(state: _CliState) -> AgentPdbConfig:
    """Load AgentPdbConfig, applying CLI overrides if specified."""
    try:
        cfg = load_config(state.config_path)
    except ConfigError as exc:
        _err_console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        raise typer.Exit(1) from exc

    if state.trace_dir is not None:
        cfg = cfg.model_copy(update={"trace_dir": str(state.trace_dir)})
    if state.redact_patterns:
        merged = [*cfg.extra_redaction_patterns, *state.redact_patterns]
        try:
            cfg = AgentPdbConfig.model_validate(
                {**cfg.model_dump(), "extra_redaction_patterns": merged}
            )
        except ValidationError as exc:
            _err_console.print(f"[bold red]Configuration error:[/bold red] {exc}")
            raise typer.Exit(1) from exc
    return cfg


def _open_store(state: _CliState) -> tuple[TraceStore, AgentPdbConfig, Redactor]:
    """Resolve the database path, open a TraceStore, and construct a Redactor."""
    cfg = _load_runtime_config(state)
    db_path = state.db_path.resolve() if state.db_path is not None else resolve_db_path(cfg)
    redactor = Redactor.from_config(cfg)
    try:
        store = TraceStore(
            db_path,
            redact_secrets=cfg.redact_secrets,
            redactor=redactor,
        )
    except TraceStoreError as exc:
        _err_console.print(f"[bold red]Database error:[/bold red] {exc}")
        raise typer.Exit(1) from exc
    return store, cfg, redactor


def _parse_override_specs(raw_overrides: list[str]) -> dict[int, Any]:
    """Parse repeatable ``STEP=JSON`` CLI override options into ``{step_index: value}``."""
    parsed: dict[int, Any] = {}
    for spec in raw_overrides:
        if "=" not in spec:
            raise typer.BadParameter(
                f"Invalid --override-output '{spec}'. "
                "Expected format: STEP=JSON (e.g. 3='{\"ok\": true}')."
            )
        step_str, value_str = spec.split("=", 1)
        try:
            step_index = int(step_str.strip())
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid step index '{step_str}' in --override-output '{spec}'."
            ) from exc
        if step_index < 1:
            raise typer.BadParameter(f"Override step index must be >= 1, got {step_index}.")
        try:
            parsed[step_index] = json.loads(value_str)
        except json.JSONDecodeError:
            # Allow plain unquoted strings as a convenience if not valid JSON.
            parsed[step_index] = value_str
    return parsed


def _load_target_callable(target: str | None, script: str | None) -> Callable[..., Any]:
    """Load an agent callable from ``module:func`` or ``path/to/file.py:func``."""
    if target is not None and script is not None:
        raise typer.BadParameter("Specify either --target or --script, not both.")

    if target is not None:
        if ":" not in target:
            raise typer.BadParameter(
                f"Invalid --target '{target}'. Expected format: 'module.path:function_name'."
            )
        module_name, func_name = target.rsplit(":", 1)
        cwd_str = str(Path.cwd().resolve())
        if cwd_str not in sys.path:
            sys.path.insert(0, cwd_str)
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise typer.BadParameter(f"Failed to import module '{module_name}': {exc}") from exc
        fn: Any = getattr(module, func_name, None)
        if not callable(fn):
            raise typer.BadParameter(
                f"Attribute '{func_name}' in module '{module_name}' is missing or not callable."
            )
        typed_fn: Callable[..., Any] = fn
        return typed_fn

    if script is not None:
        if ":" not in script:
            raise typer.BadParameter(
                f"Invalid --script '{script}'. Expected format: 'path/to/script.py:function_name'."
            )
        script_path_str, func_name = script.rsplit(":", 1)
        script_path = Path(script_path_str).resolve()
        if not script_path.is_file():
            raise typer.BadParameter(f"Script file not found: {script_path}")
        spec = importlib.util.spec_from_file_location("_agent_pdb_replay_target", script_path)
        if spec is None or spec.loader is None:
            raise typer.BadParameter(f"Unable to load Python module from '{script_path}'.")
        module = importlib.util.module_from_spec(spec)
        parent_dir = str(script_path.parent)
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise typer.BadParameter(f"Failed to load script '{script_path}': {exc}") from exc
        fn = getattr(module, func_name, None)
        if not callable(fn):
            raise typer.BadParameter(
                f"Function '{func_name}' not found or not callable in '{script_path}'."
            )
        script_fn: Callable[..., Any] = fn
        return script_fn

    raise typer.BadParameter("Either --target or --script is required.")


@app.command("init")
def init_cmd(
    directory: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Directory in which to scaffold starter files."),
    ] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing files if present."),
    ] = False,
) -> None:
    """Scaffold ``.agent-pdb.toml`` and a runnable ``sample_agent.py``."""
    target_dir = directory.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    config_file = target_dir / CONFIG_FILENAME
    sample_file = target_dir / "sample_agent.py"

    files_to_create = [
        (config_file, _DEFAULT_CONFIG_TOML),
        (sample_file, _SAMPLE_AGENT_PY),
    ]

    for file_path, content in files_to_create:
        if file_path.exists() and not force:
            _console.print(f"[yellow]Skipped[/yellow] {file_path} (already exists; use --force)")
            continue
        file_path.write_text(content, encoding="utf-8")
        _console.print(f"[green]Created[/green] {file_path}")

    _console.print(
        "\nNext steps:\n"
        "  1. Run [bold]python sample_agent.py[/bold] to record your first trace\n"
        "  2. Run [bold]agent-pdb list[/bold] to view recorded runs\n"
        "  3. Run [bold]agent-pdb ui[/bold] to open the offline Web UI"
    )


@app.command("list")
def list_cmd(
    ctx: typer.Context,
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", min=1, max=500, help="Maximum number of runs to show."),
    ] = 25,
    status: Annotated[
        RunStatus | None,
        typer.Option("--status", help="Filter runs by status."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Filter runs by exact agent name."),
    ] = None,
    tag: Annotated[
        str | None,
        typer.Option("--tag", help="Filter runs containing a specific tag."),
    ] = None,
) -> None:
    """List recorded agent runs in a Rich table."""
    state = _get_state(ctx)
    store, _, redactor = _open_store(state)
    with store:
        runs = store.list_runs(limit=limit, status=status, name=name, tag=tag)

    if not runs:
        _console.print("No recorded runs found.")
        return

    table = Table(title=f"Recorded Agent Runs ({len(runs)})")
    table.add_column("Run ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("Status")
    table.add_column("Steps", justify="right")
    table.add_column("Duration", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Lineage")

    for run in runs:
        safe_run = redactor.redact_run(run)
        status_style = _STATUS_STYLES.get(safe_run.status, "white")
        lineage = "-"
        if safe_run.parent_run_id:
            fork_step = (
                f" @ #{safe_run.fork_from_step}" if safe_run.fork_from_step is not None else ""
            )
            lineage = f"fork of {safe_run.parent_run_id[:8]}{fork_step}"
        table.add_row(
            Text(safe_run.run_id[:12]),
            Text(safe_run.name),
            Text(safe_run.status.value, style=status_style),
            str(safe_run.total_steps),
            f"{safe_run.duration_ms:.1f} ms",
            f"{safe_run.total_tokens:,}",
            f"${safe_run.total_cost_usd:.5f}",
            Text(lineage),
        )

    _console.print(table)


@app.command("inspect")
def inspect_cmd(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Argument(help="Full run ID or unique prefix.")],
    full: Annotated[
        bool,
        typer.Option("--full", help="Show full JSON payloads for every step."),
    ] = False,
) -> None:
    """Inspect a recorded run's timeline, tool calls, state snapshots, and errors."""
    state = _get_state(ctx)
    store, _, redactor = _open_store(state)
    with store:
        try:
            run = store.find_run_by_prefix(run_id, include_steps=True)
        except (RunNotFoundError, TraceStoreError) as exc:
            _err_console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    safe_run = redactor.redact_run(run)
    header_lines = [
        f"[bold]Run ID:[/bold]    {escape_markup(safe_run.run_id)}",
        f"[bold]Name:[/bold]      {escape_markup(safe_run.name)}",
        f"[bold]Status:[/bold]    {escape_markup(safe_run.status.value)}",
        f"[bold]Started:[/bold]   {escape_markup(safe_run.started_at.isoformat())}",
        f"[bold]Duration:[/bold]  {safe_run.duration_ms:.2f} ms",
        f"[bold]Steps:[/bold]     {len(safe_run.steps)}",
        f"[bold]Tokens:[/bold]    {safe_run.total_tokens:,} (${safe_run.total_cost_usd:.5f})",
    ]
    if safe_run.parent_run_id:
        header_lines.append(
            f"[bold]Forked:[/bold]    parent={escape_markup(safe_run.parent_run_id)} "
            f"(from step #{safe_run.fork_from_step})"
        )
    if safe_run.tags:
        header_lines.append(f"[bold]Tags:[/bold]      {escape_markup(', '.join(safe_run.tags))}")
    if safe_run.error:
        header_lines.append(f"[bold red]Error:[/bold red]     {escape_markup(safe_run.error)}")

    _console.print(Panel("\n".join(header_lines), title="Run Summary", border_style="cyan"))

    if not safe_run.steps:
        _console.print("No steps recorded in this run.")
        return

    table = Table(title="Execution Timeline")
    table.add_column("#", justify="right", style="bold")
    table.add_column("Kind")
    table.add_column("Name")
    table.add_column("Duration", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Flags")
    table.add_column("Summary")

    for step in safe_run.steps:
        flags: list[str] = []
        if step.replayed:
            flags.append("replayed")
        if step.error:
            flags.append("error")
        if step.state_snapshot is not None:
            flags.append("state")

        tok_str = str(step.tokens.total_tokens) if step.tokens else "-"
        if step.error:
            summary = f"ERROR: {step.error}"
        elif step.output_data is not None:
            raw = json.dumps(step.output_data, ensure_ascii=False)
            summary = raw if len(raw) <= 72 else raw[:69] + "..."
        else:
            summary = "-"

        table.add_row(
            str(step.step_index),
            Text(step.kind.value, style=_KIND_STYLES.get(step.kind, "white")),
            Text(step.name),
            f"{step.duration_ms:.1f} ms",
            tok_str,
            ", ".join(flags) if flags else "-",
            Text(summary),
        )

    _console.print(table)

    if full:
        for step in safe_run.steps:
            body_parts: list[str] = []
            if step.input_data is not None:
                in_json = escape_markup(json.dumps(step.input_data, indent=2, ensure_ascii=False))
                body_parts.append(f"[bold]Input:[/bold]\n{in_json}")
            if step.output_data is not None:
                out_json = escape_markup(json.dumps(step.output_data, indent=2, ensure_ascii=False))
                body_parts.append(f"[bold]Output:[/bold]\n{out_json}")
            if step.state_snapshot is not None:
                state_json = escape_markup(
                    json.dumps(step.state_snapshot, indent=2, ensure_ascii=False)
                )
                body_parts.append(f"[bold]State:[/bold]\n{state_json}")
            if step.error is not None:
                body_parts.append(f"[bold red]Error:[/bold red] {escape_markup(step.error)}")
            if step.metadata:
                meta_json = escape_markup(json.dumps(step.metadata, indent=2, ensure_ascii=False))
                body_parts.append(f"[bold]Metadata:[/bold]\n{meta_json}")
            _console.print(
                Panel(
                    "\n\n".join(body_parts) if body_parts else "(no payload)",
                    title=Text(f"Step #{step.step_index} [{step.kind.value}] {step.name}"),
                    border_style="blue",
                )
            )


@app.command("step")
def step_cmd(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Argument(help="Full run ID or unique prefix.")],
) -> None:
    """Launch the interactive pdb-style terminal debugger for a run."""
    state = _get_state(ctx)
    store, _, redactor = _open_store(state)
    with store:
        try:
            run = store.find_run_by_prefix(run_id, include_steps=True)
        except (RunNotFoundError, TraceStoreError) as exc:
            _err_console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    stepper = InteractiveStepper(run, console=_console, redactor=redactor)
    stepper.run()


@app.command("replay")
def replay_cmd(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Argument(help="Parent run ID or unique prefix to replay.")],
    from_step: Annotated[
        int,
        typer.Option(
            "--from-step",
            "-s",
            min=1,
            help="1-based step index to resume live execution.",
        ),
    ] = 1,
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Agent callable as 'module.path:function'."),
    ] = None,
    script: Annotated[
        str | None,
        typer.Option("--script", help="Agent callable as 'path/to/script.py:function'."),
    ] = None,
    override_output: Annotated[
        list[str] | None,
        typer.Option(
            "--override-output",
            "-o",
            help="Override recorded step output as STEP=JSON (repeatable).",
        ),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Optional custom name for the forked child run."),
    ] = None,
    no_strict: Annotated[
        bool,
        typer.Option("--no-strict", help="Disable strict step kind/name validation during replay."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Inspect the replay plan without executing the agent."),
    ] = False,
) -> None:
    """Time-travel replay a recorded run from step N with zero side effects on steps 1..N-1."""
    state = _get_state(ctx)
    overrides = _parse_override_specs(override_output or [])
    store, _, redactor = _open_store(state)

    with store:
        try:
            parent_run = store.find_run_by_prefix(run_id, include_steps=True)
        except (RunNotFoundError, TraceStoreError) as exc:
            _err_console.print(f"[bold red]Error:[/bold red] {escape_markup(str(exc))}")
            raise typer.Exit(1) from exc

        total_steps = len(parent_run.steps)
        if total_steps == 0:
            _err_console.print(
                f"[bold red]Error:[/bold red] Run '{escape_markup(parent_run.run_id)}' "
                "has no steps to replay."
            )
            raise typer.Exit(1)
        if from_step > total_steps:
            _err_console.print(
                f"[bold red]Error:[/bold red] --from-step {from_step} exceeds total steps "
                f"({total_steps}) in run '{escape_markup(parent_run.run_id)}'."
            )
            raise typer.Exit(1)

        for override_step in overrides:
            if override_step < 1 or override_step > total_steps:
                _err_console.print(
                    f"[bold red]Error:[/bold red] --override-output step {override_step} "
                    f"is out of range for run '{escape_markup(parent_run.run_id)}' "
                    f"(valid range: 1..{total_steps})."
                )
                raise typer.Exit(1)

        if dry_run:
            safe_parent = redactor.redact_run(parent_run)
            plan_table = Table(
                title=Text(f"Replay Plan (Dry Run): {safe_parent.name} ({safe_parent.run_id[:12]})")
            )
            plan_table.add_column("#", justify="right", style="bold")
            plan_table.add_column("Kind")
            plan_table.add_column("Name")
            plan_table.add_column("Mode")
            for step in safe_parent.steps:
                if step.step_index < from_step:
                    mode = (
                        "MOCKED (override)" if step.step_index in overrides else "MOCKED (cached)"
                    )
                elif step.step_index in overrides:
                    mode = "OVERRIDDEN"
                else:
                    mode = "LIVE"
                plan_table.add_row(
                    str(step.step_index),
                    step.kind.value,
                    Text(step.name),
                    mode,
                )
            _console.print(plan_table)
            return

        if target is None and script is None:
            _err_console.print(
                "[bold yellow]No agent callable specified.[/bold yellow] "
                "Provide [bold]--target module:func[/bold] or [bold]--script path.py:func[/bold] "
                "to execute a live time-travel replay, or pass [bold]--dry-run[/bold] to preview "
                "the replay plan."
            )
            raise typer.Exit(1)

        agent_fn = _load_target_callable(target, script)
        engine = ReplayEngine(store)
        try:
            if inspect.iscoroutinefunction(agent_fn):
                child_run = asyncio.run(
                    engine.areplay(
                        parent_run.run_id,
                        agent_fn,
                        from_step=from_step,
                        overrides=overrides or None,
                        name=name,
                        strict_match=not no_strict,
                        raise_on_error=False,
                    )
                )
            else:
                child_run = engine.replay(
                    parent_run.run_id,
                    agent_fn,
                    from_step=from_step,
                    overrides=overrides or None,
                    name=name,
                    strict_match=not no_strict,
                    raise_on_error=False,
                )
        except ReplayError as exc:
            _err_console.print(f"[bold red]Replay failed:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    safe_child = redactor.redact_run(child_run)
    replayed_count = sum(1 for s in safe_child.steps if s.replayed)
    live_count = len(safe_child.steps) - replayed_count
    summary_lines = [
        f"[bold]New Run ID:[/bold]     {escape_markup(safe_child.run_id)}",
        f"[bold]Parent Run ID:[/bold]  {escape_markup(str(safe_child.parent_run_id))}",
        f"[bold]Fork Step:[/bold]      #{safe_child.fork_from_step}",
        f"[bold]Status:[/bold]         {escape_markup(safe_child.status.value)}",
        f"[bold]Steps:[/bold]          {len(safe_child.steps)} "
        f"({replayed_count} mocked, {live_count} live)",
        f"[bold]Duration:[/bold]       {safe_child.duration_ms:.2f} ms",
    ]
    if safe_child.error:
        summary_lines.append(
            f"[bold red]Error:[/bold red]          {escape_markup(safe_child.error)}"
        )
    summary_lines.append(
        f"\nDiff with parent: "
        f"[bold]agent-pdb diff {escape_markup(parent_run.run_id[:10])} "
        f"{escape_markup(safe_child.run_id[:10])}[/bold]"
    )
    _console.print(Panel("\n".join(summary_lines), title="Replay Complete", border_style="magenta"))

    if safe_child.status == RunStatus.FAILED:
        raise typer.Exit(1)


@app.command("diff")
def diff_cmd(
    ctx: typer.Context,
    run_a_id: Annotated[str, typer.Argument(help="Baseline run ID or unique prefix.")],
    run_b_id: Annotated[str, typer.Argument(help="Comparison run ID or unique prefix.")],
) -> None:
    """Compare two runs, highlighting the first diverging step and resource deltas."""
    state = _get_state(ctx)
    store, _, redactor = _open_store(state)
    with store:
        try:
            run_a = store.find_run_by_prefix(run_a_id, include_steps=True)
            run_b = store.find_run_by_prefix(run_b_id, include_steps=True)
        except (RunNotFoundError, TraceStoreError) as exc:
            _err_console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    safe_a = redactor.redact_run(run_a)
    safe_b = redactor.redact_run(run_b)
    result = diff_runs(safe_a, safe_b)

    verdict = (
        "[bold green]Runs are identical across all steps.[/bold green]"
        if result.identical
        else f"[bold red]First diverging step: #{result.first_diverging_step}[/bold red]"
    )
    summary = (
        f"[bold]Run A:[/bold] {escape_markup(result.run_a_id)} ({escape_markup(safe_a.name)})\n"
        f"[bold]Run B:[/bold] {escape_markup(result.run_b_id)} ({escape_markup(safe_b.name)})\n"
        f"{verdict}\n"
        f"[bold]Deltas (B - A):[/bold] "
        f"tokens={result.token_delta:+d}, "
        f"cost=${result.cost_delta_usd:+.5f}, "
        f"duration={result.duration_delta_ms:+.1f} ms"
    )
    _console.print(Panel(summary, title="Run Diff", border_style="yellow"))

    step_table = Table(title="Step Comparison")
    step_table.add_column("#", justify="right", style="bold")
    step_table.add_column("Status")
    step_table.add_column("Run A")
    step_table.add_column("Run B")
    step_table.add_column("Changed Fields")

    diff_styles = {
        "unchanged": "dim",
        "modified": "bold yellow",
        "added": "bold green",
        "removed": "bold red",
    }

    for sd in result.step_diffs:
        marker = " *" if sd.step_index == result.first_diverging_step else ""
        a_desc = f"[{sd.step_a_kind.value}] {sd.step_a_name}" if sd.step_a_kind else "-"
        b_desc = f"[{sd.step_b_kind.value}] {sd.step_b_name}" if sd.step_b_kind else "-"
        fields = ", ".join(c.field for c in sd.changes) if sd.changes else "-"
        step_table.add_row(
            f"{sd.step_index}{marker}",
            Text(sd.status, style=diff_styles.get(sd.status, "white")),
            Text(a_desc),
            Text(b_desc),
            Text(fields),
        )
    _console.print(step_table)

    for sd in result.step_diffs:
        if not sd.changes:
            continue
        detail = Table(title=f"Step #{sd.step_index} Field Changes", show_lines=True)
        detail.add_column("Field", style="bold")
        detail.add_column("Run A (Before)", style="red")
        detail.add_column("Run B (After)", style="green")
        for change in sd.changes:
            detail.add_row(
                Text(change.field),
                Text(json.dumps(change.before, indent=2, ensure_ascii=False)),
                Text(json.dumps(change.after, indent=2, ensure_ascii=False)),
            )
        _console.print(detail)


@app.command("ui")
def ui_cmd(
    ctx: typer.Context,
    port: Annotated[
        int | None,
        typer.Option("--port", "-p", min=0, max=65535, help="Port to bind the local Web UI."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option("--host", help="Host interface to bind (default: 127.0.0.1)."),
    ] = None,
    no_browser: Annotated[
        bool,
        typer.Option("--no-browser", help="Do not automatically open the browser."),
    ] = False,
) -> None:
    """Launch the offline local Web UI for inspecting and diffing traces."""
    state = _get_state(ctx)
    store, cfg, redactor = _open_store(state)
    bind_host = host if host is not None else cfg.default_host
    bind_port = port if port is not None else cfg.default_port

    if not is_loopback_host(bind_host):
        _err_console.print(
            f"[bold yellow]Warning:[/bold yellow] Binding to non-loopback host '{bind_host}' "
            "exposes local traces to the network."
        )

    _console.print(
        f"Starting offline agent-pdb Web UI at "
        f"[bold cyan]http://{bind_host}:{bind_port}/[/bold cyan] "
        "(Ctrl-C to stop)"
    )
    with store:
        serve_ui(
            store,
            host=bind_host,
            port=bind_port,
            open_browser=not no_browser,
            redactor=redactor,
        )


@app.command("export")
def export_cmd(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Argument(help="Run ID or unique prefix to export.")],
    fmt: Annotated[
        ExportFormat,
        typer.Option("--format", "-f", help="Export format: json, html, or junit."),
    ] = ExportFormat.JSON,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output file path (prints to stdout if omitted)."),
    ] = None,
) -> None:
    """Export a redacted, portable report for a recorded run."""
    state = _get_state(ctx)
    store, _, redactor = _open_store(state)
    with store:
        try:
            run = store.find_run_by_prefix(run_id, include_steps=True)
        except (RunNotFoundError, TraceStoreError) as exc:
            _err_console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    if fmt == ExportFormat.JSON:
        rendered = export_json(run, redactor=redactor)
    elif fmt == ExportFormat.HTML:
        rendered = export_html(run, redactor=redactor)
    else:
        rendered = export_junit(run, redactor=redactor)

    if output is not None:
        out_path = output.resolve()
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            _err_console.print(
                f"[bold red]Write error:[/bold red] Failed to write export to "
                f"'{escape_markup(str(out_path))}': {escape_markup(str(exc))}"
            )
            raise typer.Exit(1) from exc
        _console.print(
            f"[green]Exported[/green] {fmt.value} report to {escape_markup(str(out_path))}"
        )
    else:
        sys.stdout.write(rendered)
        if not rendered.endswith("\n"):
            sys.stdout.write("\n")


def _load_runs_from_json_file(path: Path) -> list[RunRecord]:
    """Parse one or more RunRecords from an exported JSON trace file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TraceStoreError(f"Failed to read JSON trace '{path}': {exc}") from exc

    try:
        if isinstance(raw, list):
            return [RunRecord.model_validate(item) for item in raw]
        return [RunRecord.model_validate(raw)]
    except ValidationError as exc:
        raise TraceStoreError(f"Invalid trace schema in '{path}': {exc}") from exc


def _resolve_runs_for_check(target: str, state: _CliState) -> tuple[list[RunRecord], Redactor]:
    """Load runs for ``agent-pdb check`` from a JSON file, directory, SQLite DB, or run ID."""
    cfg = _load_runtime_config(state)
    redactor = Redactor.from_config(cfg)
    candidate = Path(target)

    if candidate.is_file():
        if candidate.suffix.lower() == ".json":
            return _load_runs_from_json_file(candidate), redactor
        with TraceStore(candidate, redact_secrets=cfg.redact_secrets, redactor=redactor) as store:
            return store.list_runs(limit=500, include_steps=True), redactor

    if candidate.is_dir():
        json_files = sorted(candidate.glob("*.json"))
        if json_files:
            loaded: list[RunRecord] = []
            for jf in json_files:
                loaded.extend(_load_runs_from_json_file(jf))
            return loaded, redactor
        sqlite_candidate = candidate / cfg.db_name
        if sqlite_candidate.is_file():
            with TraceStore(
                sqlite_candidate,
                redact_secrets=cfg.redact_secrets,
                redactor=redactor,
            ) as store:
                return store.list_runs(limit=500, include_steps=True), redactor
        raise TraceStoreError(
            f"No JSON trace files or '{cfg.db_name}' found in directory '{candidate}'."
        )

    store, _, redactor = _open_store(state)
    with store:
        run = store.find_run_by_prefix(target, include_steps=True)
        return [run], redactor


@app.command("check")
def check_cmd(
    ctx: typer.Context,
    target: Annotated[
        str,
        typer.Argument(
            help="Run ID/prefix, SQLite DB file, JSON trace file, or directory of traces."
        ),
    ],
    contract: Annotated[
        Path | None,
        typer.Option("--contract", "-c", help="Path to a TOML/JSON CheckContract file."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", min=0, help="Maximum allowed steps per run."),
    ] = None,
    max_duration_ms: Annotated[
        float | None,
        typer.Option("--max-duration-ms", min=0.0, help="Maximum allowed duration in ms."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", min=0, help="Maximum allowed total tokens."),
    ] = None,
    max_cost_usd: Annotated[
        float | None,
        typer.Option("--max-cost-usd", min=0.0, help="Maximum allowed USD cost."),
    ] = None,
    required_tool: Annotated[
        list[str] | None,
        typer.Option("--required-tool", help="Tool name that must be called (repeatable)."),
    ] = None,
    forbidden_tool: Annotated[
        list[str] | None,
        typer.Option("--forbidden-tool", help="Tool name that must not be called (repeatable)."),
    ] = None,
    junit: Annotated[
        Path | None,
        typer.Option("--junit", help="Write JUnit XML check results to this path."),
    ] = None,
    markdown_summary: Annotated[
        Path | None,
        typer.Option(
            "--markdown-summary",
            help="Write a GitHub-flavored Markdown summary table to this path.",
        ),
    ] = None,
) -> None:
    """Validate recorded runs against a behavioral/budget CheckContract (exits 1 on violation)."""
    state = _get_state(ctx)

    try:
        loaded_contract = load_contract(contract)
    except ContractLoadError as exc:
        _err_console.print(f"[bold red]Contract error:[/bold red] {exc}")
        raise typer.Exit(1) from exc

    updates: dict[str, Any] = {}
    if max_steps is not None:
        updates["max_steps"] = max_steps
    if max_duration_ms is not None:
        updates["max_duration_ms"] = max_duration_ms
    if max_tokens is not None:
        updates["max_tokens"] = max_tokens
    if max_cost_usd is not None:
        updates["max_cost_usd"] = max_cost_usd
    if required_tool:
        merged_req = list(dict.fromkeys([*loaded_contract.required_tools, *required_tool]))
        updates["required_tools"] = merged_req
    if forbidden_tool:
        merged_forb = list(dict.fromkeys([*loaded_contract.forbidden_tools, *forbidden_tool]))
        updates["forbidden_tools"] = merged_forb

    effective_contract: CheckContract = (
        loaded_contract.model_copy(update=updates) if updates else loaded_contract
    )

    try:
        runs, redactor = _resolve_runs_for_check(target, state)
    except (RunNotFoundError, TraceStoreError) as exc:
        _err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from exc

    if not runs:
        _err_console.print(f"[bold yellow]No runs found for target '{target}'.[/bold yellow]")
        raise typer.Exit(1)

    results = check_runs(runs, effective_contract)
    runs_by_id = {r.run_id: r for r in runs}

    table = Table(title=f"Contract Check Results ({len(results)} run(s))")
    table.add_column("Run ID", style="cyan", no_wrap=True)
    table.add_column("Name")
    table.add_column("Result")
    table.add_column("Violations")

    for res in results:
        run = runs_by_id.get(res.run_id)
        safe_name = redactor.redact_text(run.name) if run is not None else "-"
        verdict = Text("PASS", style="bold green") if res.passed else Text("FAIL", style="bold red")
        violations_str = (
            redactor.redact_text("; ".join(f"[{v.rule}] {v.message}" for v in res.violations))
            if res.violations
            else "-"
        )
        table.add_row(
            Text(res.run_id[:12]),
            Text(safe_name),
            verdict,
            Text(violations_str),
        )
    _console.print(table)

    if junit is not None:
        junit_path = junit.resolve()
        try:
            junit_path.parent.mkdir(parents=True, exist_ok=True)
            junit_path.write_text(export_junit(results, redactor=redactor), encoding="utf-8")
        except OSError as exc:
            _err_console.print(
                f"[bold red]Write error:[/bold red] Failed to write JUnit XML to "
                f"'{escape_markup(str(junit_path))}': {escape_markup(str(exc))}"
            )
            raise typer.Exit(1) from exc
        _console.print(f"[green]Wrote JUnit XML[/green] to {escape_markup(str(junit_path))}")

    if markdown_summary is not None:
        md_path = markdown_summary.resolve()
        md_content = format_markdown_summary(results, runs_by_id=runs_by_id, redactor=redactor)
        try:
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md_content, encoding="utf-8")
        except OSError as exc:
            _err_console.print(
                f"[bold red]Write error:[/bold red] Failed to write Markdown summary to "
                f"'{escape_markup(str(md_path))}': {escape_markup(str(exc))}"
            )
            raise typer.Exit(1) from exc
        _console.print(f"[green]Wrote Markdown summary[/green] to {escape_markup(str(md_path))}")

    if any(not r.passed for r in results):
        raise typer.Exit(1)


@app.command()
def prune(
    ctx: typer.Context,
    older_than_days: Annotated[
        int | None,
        typer.Option("--older-than-days", min=0, help="Delete runs older than N days."),
    ] = None,
    keep_last: Annotated[
        int | None,
        typer.Option("--keep-last", min=0, help="Keep only the N most recent runs."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show runs that would be deleted without modifying the DB."),
    ] = False,
    vacuum: Annotated[
        bool,
        typer.Option("--vacuum", help="Run SQLite VACUUM after deletion to reclaim disk space."),
    ] = False,
) -> None:
    """Prune old recorded runs from the local SQLite trace database."""
    if older_than_days is None and keep_last is None:
        _err_console.print(
            "[bold red]Error:[/bold red] Specify at least one of --older-than-days or --keep-last."
        )
        raise typer.Exit(2)

    state = _get_state(ctx)
    store, _cfg, redactor = _open_store(state)
    with store:
        try:
            pruned = store.prune_runs(
                older_than_days=older_than_days,
                keep_last=keep_last,
                dry_run=dry_run,
                vacuum=vacuum,
            )
        except (ValueError, TraceStoreError) as exc:
            _err_console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    if not pruned:
        suffix = " Vacuumed database." if (vacuum and not dry_run) else ""
        _console.print(f"[dim]No runs matched prune criteria.{suffix}[/dim]")
        return

    title = (
        f"Dry Run: {len(pruned)} run(s) would be deleted"
        if dry_run
        else f"Pruned {len(pruned)} run(s)"
    )
    table = Table(title=title)
    table.add_column("Run ID", style="cyan", no_wrap=True)
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("Started At", style="dim")
    table.add_column("Steps", justify="right")

    for run in pruned:
        status_style = _STATUS_STYLES.get(run.status, "white")
        table.add_row(
            Text(run.run_id[:12]),
            Text(redactor.redact_text(run.name)),
            Text(run.status.value, style=status_style),
            Text(run.started_at.strftime("%Y-%m-%d %H:%M:%S UTC")),
            Text(str(run.total_steps)),
        )

    _console.print(table)
    if dry_run:
        _console.print(f"[yellow]Dry run: would delete {len(pruned)} run(s).[/yellow]")
    else:
        vac_note = " Vacuumed database." if vacuum else ""
        _console.print(f"[green]Deleted {len(pruned)} run(s).{vac_note}[/green]")
