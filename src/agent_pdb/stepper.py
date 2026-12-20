"""Interactive pdb-style terminal debugger for stepping through recorded agent runs."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TextIO

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent_pdb.models import RunRecord, StepKind, StepRecord
from agent_pdb.redactor import Redactor

_KIND_STYLES: dict[StepKind, str] = {
    StepKind.LLM: "bold cyan",
    StepKind.TOOL: "bold green",
    StepKind.STATE: "bold blue",
    StepKind.ERROR: "bold red",
    StepKind.AGENT: "bold yellow",
}


def _pretty_json(value: Any) -> str:
    """Format a JSON-safe value as indented text."""
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)


def _strict_equal(a: Any, b: Any) -> bool:
    """Recursively compare JSON-safe values while distinguishing bool from int."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_strict_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _diff_state_dicts(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    prefix: str = "",
) -> list[tuple[str, Any, Any]]:
    """Compute a list of ``(key_path, before_val, after_val)`` changes between two state dicts."""
    left = before if before is not None else {}
    right = after if after is not None else {}
    changes: list[tuple[str, Any, Any]] = []
    all_keys = sorted(set(left.keys()) | set(right.keys()), key=str)

    for key in all_keys:
        path = f"{prefix}.{key}" if prefix else str(key)
        in_left = key in left
        in_right = key in right
        if in_left and in_right:
            lv = left[key]
            rv = right[key]
            if isinstance(lv, dict) and isinstance(rv, dict):
                changes.extend(_diff_state_dicts(lv, rv, prefix=path))
            elif not _strict_equal(lv, rv):
                changes.append((path, lv, rv))
        elif in_left:
            changes.append((path, left[key], None))
        else:
            changes.append((path, None, right[key]))
    return changes


_TOKENS_BP_RE = re.compile(r"^tokens\s*>\s*(\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class Breakpoint:
    """Conditional breakpoint evaluated against recorded steps in :class:`InteractiveStepper`."""

    bp_id: int
    kind: Literal["error", "tool", "tokens"]
    label: str
    tool_name: str | None = None
    token_threshold: int | None = None

    def matches(self, step: StepRecord) -> bool:
        """Return ``True`` when ``step`` satisfies this breakpoint condition."""
        if self.kind == "error":
            return (
                step.kind == StepKind.ERROR
                or step.error is not None
                or step.error_type is not None
                or step.metadata.get("status") == "error"
            )
        if self.kind == "tool":
            return step.kind == StepKind.TOOL and step.name == self.tool_name
        return (
            self.token_threshold is not None
            and step.tokens is not None
            and step.tokens.total_tokens > self.token_threshold
        )


def _parse_breakpoint_spec(spec: str, bp_id: int) -> Breakpoint | None:
    """Parse a conditional breakpoint specification string, or return ``None`` if invalid."""
    cleaned = spec.strip()
    if not cleaned:
        return None
    if cleaned.lower() == "error":
        return Breakpoint(bp_id=bp_id, kind="error", label="error")

    tokens_match = _TOKENS_BP_RE.match(cleaned)
    if tokens_match is not None:
        threshold = int(tokens_match.group(1))
        return Breakpoint(
            bp_id=bp_id,
            kind="tokens",
            label=f"tokens>{threshold}",
            token_threshold=threshold,
        )

    parts = cleaned.split(maxsplit=1)
    if parts[0].lower() == "tool" and len(parts) == 2:
        tool_name = parts[1].strip()
        if tool_name:
            return Breakpoint(
                bp_id=bp_id,
                kind="tool",
                label=f"tool {tool_name}",
                tool_name=tool_name,
            )

    return None


class InteractiveStepper:
    """Interactive ``pdb``-style terminal debugger for a recorded :class:`RunRecord`.

    Supports injectable ``input_stream``, ``output_stream``, and ``console`` so both
    interactive TTY sessions and deterministic scripted tests work cleanly.
    """

    def __init__(
        self,
        run: RunRecord,
        *,
        console: Console | None = None,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
        on_fork: Callable[[RunRecord, int], Any] | None = None,
        redactor: Redactor | None = None,
    ) -> None:
        """Initialize the interactive stepper for ``run``.

        Args:
            run: The :class:`RunRecord` to step through.
            console: Optional Rich :class:`Console` to render output.
            input_stream: Optional readable text stream for commands (defaults to ``sys.stdin``).
            output_stream: Optional writable text stream used when ``console`` is omitted.
            on_fork: Optional callback ``(run, step_index) -> Any`` invoked on the ``f`` command.
            redactor: Optional :class:`Redactor` applied before displaying trace data.
        """
        active_redactor = redactor if redactor is not None else Redactor()
        self._run = active_redactor.redact_run(run)
        self._steps: list[StepRecord] = sorted(self._run.steps, key=lambda s: s.step_index)
        self._cursor: int = 0
        self._breakpoints: list[Breakpoint] = []
        self._next_bp_id: int = 1
        self._input_stream: TextIO = input_stream if input_stream is not None else sys.stdin
        self._on_fork = on_fork
        if console is not None:
            self._console = console
        elif output_stream is not None:
            self._console = Console(file=output_stream, force_terminal=False, width=100)
        else:
            self._console = Console()

    @property
    def run_record(self) -> RunRecord:
        """Return the redacted :class:`RunRecord` being inspected."""
        return self._run

    @property
    def current_step(self) -> StepRecord | None:
        """Return the currently selected :class:`StepRecord`, or ``None`` if empty."""
        if not self._steps:
            return None
        return self._steps[self._cursor]

    @property
    def current_index(self) -> int:
        """Return the 0-based cursor position into the sorted steps list."""
        return self._cursor

    @property
    def breakpoints(self) -> tuple[Breakpoint, ...]:
        """Return active conditional breakpoints as an immutable tuple."""
        return tuple(self._breakpoints)

    def _read_command(self) -> str | None:
        """Read a single command line from the input stream, returning None on EOF/interrupt."""
        step_num = self._steps[self._cursor].step_index
        total = len(self._steps)
        prompt = f"(agent-pdb {step_num}/{total}) "
        try:
            if self._input_stream is sys.stdin:
                return input(prompt)
            self._console.print(prompt, end="", markup=False)
            line = self._input_stream.readline()
            if line == "":
                return None
            return line.rstrip("\r\n")
        except (EOFError, KeyboardInterrupt):
            self._console.print("\nExiting stepper.")
            return None

    def _render_step_summary(self) -> None:
        """Print a compact summary panel for the currently focused step."""
        step = self.current_step
        if step is None:
            return

        kind_style = _KIND_STYLES.get(step.kind, "bold white")
        header = Text()
        header.append(f"Step {step.step_index}/{len(self._steps)}  ", style="bold")
        header.append(f"[{step.kind.value}]", style=kind_style)
        header.append(f" {step.name}", style="bold white")
        if step.replayed:
            header.append("  (replayed)", style="magenta")
        if step.error:
            header.append("  [ERROR]", style="bold red")

        details: list[str] = [f"Duration: {step.duration_ms:.2f} ms"]
        if step.tokens is not None:
            details.append(
                f"Tokens: {step.tokens.total_tokens} "
                f"(prompt={step.tokens.prompt_tokens}, completion={step.tokens.completion_tokens}) "
                f"Cost: ${step.tokens.cost_usd:.5f}"
            )
        if step.error is not None:
            err_prefix = f"{step.error_type}: " if step.error_type else ""
            details.append(f"Error: {err_prefix}{step.error}")
        if step.input_data is not None:
            preview = _pretty_json(step.input_data)
            if len(preview) > 200:
                preview = preview[:197] + "..."
            details.append(f"Input: {preview}")
        if step.output_data is not None:
            preview = _pretty_json(step.output_data)
            if len(preview) > 200:
                preview = preview[:197] + "..."
            details.append(f"Output: {preview}")

        self._console.print(Panel(Text("\n".join(details)), title=header, border_style="cyan"))

    def _render_inspect(self) -> None:
        """Display full input, output, state snapshot, error, tokens, and metadata."""
        step = self.current_step
        if step is None:
            return

        sections: list[str] = [
            f"Run ID:      {step.run_id}",
            f"Step Index:  {step.step_index}",
            f"Kind:        {step.kind.value}",
            f"Name:        {step.name}",
            f"Started At:  {step.started_at.isoformat()}",
            f"Duration:    {step.duration_ms:.2f} ms",
            f"Replayed:    {step.replayed}",
        ]
        if step.tokens is not None:
            sections.append(
                f"Tokens:      prompt={step.tokens.prompt_tokens}, "
                f"completion={step.tokens.completion_tokens}, "
                f"total={step.tokens.total_tokens}, "
                f"cost=${step.tokens.cost_usd:.6f}"
            )
        if step.error is not None or step.error_type is not None:
            sections.append(f"Error Type:  {step.error_type or 'Exception'}")
            sections.append(f"Error:       {step.error or ''}")

        sections.append("\n--- Input ---")
        sections.append(_pretty_json(step.input_data))
        sections.append("\n--- Output ---")
        sections.append(_pretty_json(step.output_data))
        sections.append("\n--- State Snapshot ---")
        sections.append(_pretty_json(step.state_snapshot))
        sections.append("\n--- Metadata ---")
        sections.append(_pretty_json(step.metadata))

        self._console.print(
            Panel(
                Text("\n".join(sections)),
                title=Text(f"Inspect Step #{step.step_index}: {step.name}"),
                border_style="green",
            )
        )

    def _render_state_diff(self) -> None:
        """Display the state_snapshot diff between the previous step and the current step."""
        step = self.current_step
        if step is None:
            return
        if self._cursor == 0:
            self._console.print("At step #1 — no previous step to diff state against.")
            if step.state_snapshot is not None:
                self._console.print(
                    Panel(
                        Text(_pretty_json(step.state_snapshot)),
                        title="Initial State Snapshot",
                        border_style="blue",
                    )
                )
            return

        prev_step = self._steps[self._cursor - 1]
        if prev_step.state_snapshot is None and step.state_snapshot is None:
            self._console.print(
                f"No state snapshots recorded at step #{prev_step.step_index} "
                f"or step #{step.step_index}."
            )
            return

        changes = _diff_state_dicts(prev_step.state_snapshot, step.state_snapshot)
        if not changes:
            self._console.print(
                f"State unchanged between step #{prev_step.step_index} and step #{step.step_index}."
            )
            return

        table = Table(
            title=f"State Diff (Step #{prev_step.step_index} -> Step #{step.step_index})",
            show_lines=True,
        )
        table.add_column("Field", style="bold")
        table.add_column("Before", style="red")
        table.add_column("After", style="green")
        for path, before_val, after_val in changes:
            table.add_row(
                Text(path),
                Text(_pretty_json(before_val)),
                Text(_pretty_json(after_val)),
            )
        self._console.print(table)

    def _render_step_list(self) -> None:
        """Print all steps in the run with a ``>`` pointer on the current step."""
        table = Table(title=Text(f"Steps in {self._run.name} ({self._run.run_id[:12]})"))
        table.add_column("", width=2, justify="center")
        table.add_column("#", justify="right", style="bold")
        table.add_column("Kind")
        table.add_column("Name")
        table.add_column("Duration", justify="right")
        table.add_column("Flags")

        for idx, step in enumerate(self._steps):
            pointer = ">" if idx == self._cursor else " "
            flags: list[str] = []
            if step.replayed:
                flags.append("replayed")
            if step.error:
                flags.append("error")
            kind_style = _KIND_STYLES.get(step.kind, "white")
            table.add_row(
                pointer,
                str(step.step_index),
                Text(step.kind.value, style=kind_style),
                Text(step.name),
                f"{step.duration_ms:.1f} ms",
                ", ".join(flags) if flags else "-",
            )
        self._console.print(table)

    def _render_help(self) -> None:
        """Print the available interactive debugger commands."""
        table = Table(title="agent-pdb Stepper Commands")
        table.add_column("Command", style="bold cyan")
        table.add_column("Description")
        table.add_row("n / next", "Advance to the next step")
        table.add_row("p / prev / back", "Move back to the previous step")
        table.add_row("g <n> / goto <n>", "Jump to 1-based step number <n>")
        table.add_row("b / break", "List active conditional breakpoints")
        table.add_row("b error", "Break on any error step")
        table.add_row("b tool <name>", "Break on tool step matching <name>")
        table.add_row("b tokens><N>", "Break on step with total tokens > <N>")
        table.add_row("c / continue", "Continue to the next matching breakpoint")
        table.add_row("clear [id]", "Remove all breakpoints (or one by id)")
        table.add_row("i / inspect", "Inspect full input, output, state, error, and metadata")
        table.add_row("d / diff", "Show state diff from the previous step")
        table.add_row("l / list", "List all steps with current pointer '>'")
        table.add_row("f / fork", "Fork & time-travel replay from the current step")
        table.add_row("h / ? / help", "Show this help message")
        table.add_row("q / quit", "Exit the stepper")
        self._console.print(table)

    def _handle_fork(self) -> None:
        """Invoke the optional fork callback or display the CLI replay command."""
        step = self.current_step
        if step is None:
            return
        if self._on_fork is not None:
            result = self._on_fork(self._run, step.step_index)
            self._console.print(
                f"Fork triggered from step #{step.step_index}: {result}",
                markup=False,
            )
            return

        cmd = (
            f"agent-pdb replay {self._run.run_id} "
            f"--from-step {step.step_index} --target <module:func>"
        )
        self._console.print(
            Panel(
                Text(f"To time-travel replay from step #{step.step_index}, run:\n\n  {cmd}"),
                title="Fork & Replay",
                border_style="magenta",
            )
        )

    def _render_breakpoints(self) -> None:
        """Display all active conditional breakpoints."""
        if not self._breakpoints:
            self._console.print("No active breakpoints.")
            return
        table = Table(title="Active Breakpoints")
        table.add_column("ID", justify="right", style="bold")
        table.add_column("Condition", style="cyan")
        for bp in self._breakpoints:
            table.add_row(str(bp.bp_id), Text(bp.label))
        self._console.print(table)

    def _handle_breakpoint(self, arg: str) -> None:
        """List active breakpoints or add a new conditional breakpoint."""
        if not arg:
            self._render_breakpoints()
            return
        bp = _parse_breakpoint_spec(arg, self._next_bp_id)
        if bp is None:
            self._console.print(
                f"Invalid breakpoint: '{arg}'. "
                "Examples: 'b error', 'b tool <name>', 'b tokens><N>'.",
                markup=False,
            )
            return
        for existing in self._breakpoints:
            if existing.label == bp.label:
                self._console.print(
                    f"Breakpoint #{existing.bp_id} already set: {existing.label}",
                    markup=False,
                )
                return
        self._breakpoints.append(bp)
        self._next_bp_id += 1
        self._console.print(f"Breakpoint #{bp.bp_id} set: {bp.label}", markup=False)

    def _handle_continue(self) -> None:
        """Advance to the next step matching any active breakpoint."""
        if not self._breakpoints:
            self._console.print(
                "No active breakpoints set. Use 'b error', 'b tool <name>', or 'b tokens><N>'."
            )
            return
        for idx in range(self._cursor + 1, len(self._steps)):
            step = self._steps[idx]
            matched = [bp for bp in self._breakpoints if bp.matches(step)]
            if matched:
                self._cursor = idx
                hit_desc = ", ".join(f"#{bp.bp_id} ({bp.label})" for bp in matched)
                self._console.print(
                    f"Hit breakpoint {hit_desc} at step #{step.step_index}.",
                    markup=False,
                )
                self._render_step_summary()
                return
        self._console.print("No matching step found before end of run.")

    def _handle_clear(self, arg: str) -> None:
        """Remove all breakpoints or a single breakpoint by numeric ID."""
        if not arg:
            if not self._breakpoints:
                self._console.print("No active breakpoints to clear.")
                return
            count = len(self._breakpoints)
            self._breakpoints.clear()
            self._console.print(f"Cleared {count} breakpoint(s).")
            return
        try:
            target_id = int(arg)
        except ValueError:
            self._console.print(
                f"Invalid breakpoint id: '{arg}'. Enter a breakpoint number or 'clear' for all.",
                markup=False,
            )
            return
        for idx, bp in enumerate(self._breakpoints):
            if bp.bp_id == target_id:
                removed = self._breakpoints.pop(idx)
                self._console.print(
                    f"Cleared breakpoint #{removed.bp_id} ({removed.label}).",
                    markup=False,
                )
                return
        self._console.print(f"Breakpoint #{target_id} not found.")

    def handle_command(self, raw_cmd: str) -> bool:
        """Process a single debugger command.

        Args:
            raw_cmd: Command text entered by the user.

        Returns:
            ``True`` to continue stepping, or ``False`` to quit.
        """
        stripped = raw_cmd.strip()
        if not stripped:
            return True

        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("q", "quit", "exit"):
            return False

        if cmd in ("h", "?", "help"):
            self._render_help()
            return True

        if cmd in ("n", "next"):
            if self._cursor + 1 >= len(self._steps):
                self._console.print("Already at the last step.")
            else:
                self._cursor += 1
                self._render_step_summary()
            return True

        if cmd in ("back", "p", "prev"):
            if self._cursor == 0:
                self._console.print("Already at the first step.")
            else:
                self._cursor -= 1
                self._render_step_summary()
            return True

        if cmd in ("b", "break"):
            self._handle_breakpoint(arg)
            return True

        if cmd in ("c", "continue", "cont"):
            self._handle_continue()
            return True

        if cmd == "clear":
            self._handle_clear(arg)
            return True

        if cmd in ("g", "goto"):
            if not arg:
                self._console.print("Usage: g <step_number> (1-based)")
                return True
            try:
                target_step = int(arg)
            except ValueError:
                self._console.print(
                    f"Invalid step number: '{arg}'. Enter a positive integer.",
                    markup=False,
                )
                return True

            for idx, step in enumerate(self._steps):
                if step.step_index == target_step:
                    self._cursor = idx
                    self._render_step_summary()
                    return True

            min_step = self._steps[0].step_index
            max_step = self._steps[-1].step_index
            self._console.print(
                f"Step #{target_step} not found. Valid step range: {min_step}..{max_step}."
            )
            return True

        if cmd in ("i", "inspect"):
            self._render_inspect()
            return True

        if cmd in ("d", "diff"):
            self._render_state_diff()
            return True

        if cmd in ("l", "list"):
            self._render_step_list()
            return True

        if cmd in ("f", "fork"):
            self._handle_fork()
            return True

        self._console.print(
            f"Unknown command: '{stripped}'. Type 'h' or '?' for help.",
            markup=False,
        )
        return True

    def run(self) -> None:
        """Start the interactive stepping loop until the user quits or EOF is reached."""
        if not self._steps:
            self._console.print(
                f"Run '{self._run.name}' ({self._run.run_id}) has no recorded steps.",
                markup=False,
            )
            return

        self._console.print(
            f"Debugging run '{self._run.name}' ({self._run.run_id}) "
            f"[{len(self._steps)} steps]. Type 'h' for help, 'q' to quit.",
            markup=False,
        )
        self._render_step_summary()

        while True:
            raw_cmd = self._read_command()
            if raw_cmd is None:
                break
            if not self.handle_command(raw_cmd):
                break
