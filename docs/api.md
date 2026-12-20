# API Reference

All public symbols are exported from the top-level `agent_pdb` package.

## Recording & Sessions

### `AgentSession`

Context manager (sync `with` and async `async with`) that isolates trace recording per execution context via `contextvars`.

```python
from agent_pdb import AgentSession

with AgentSession(
    name="my-agent",
    store=None,  # Optional TraceStore (auto-resolved from .agent-pdb.toml if omitted)
    db_path=None,  # Optional explicit SQLite path
    tags=["prod"],
    metadata={"env": "local"},
    redact_secrets=None,  # Defaults to config.redact_secrets (True)
) as session:
    session.snapshot({"phase": "start"})
    print(session.run_id)
```

Key methods & properties:

- `session.run_id` (`str`): Unique identifier for the active run.
- `session.snapshot(state: dict[str, Any], *, name: str = "state_snapshot") -> StepRecord`: Record a state snapshot step.
- `session.record_step(...) -> StepRecord`: Manually record a custom step.
- `get_current_session() -> AgentSession | None`: Retrieve the active session in the current context.

### Decorators

- `@trace_agent(name=..., store=..., db_path=..., tags=..., metadata=..., redact_secrets=...)`: Wraps a sync or async agent entrypoint in an `AgentSession` (or reuses the active session during replay).
- `@trace_llm(name=..., model=..., token_extractor=...)`: Records a sync or async LLM call (`StepKind.LLM`), extracting token usage and cost automatically.
- `@trace_tool(name=...)`: Records a sync or async tool invocation (`StepKind.TOOL`).

### Provider Client Wrappers

- `wrap_openai_client(client, *, name="openai.chat.completions.create")`
- `wrap_anthropic_client(client, *, name="anthropic.messages.create")`
- `wrap_gemini_client(client, *, name="gemini.generate_content")`
- `ollama_chat(chat_fn, *, name="ollama.chat")`

## Storage & Configuration

- `TraceStore(db_path, *, redact_secrets=True, redactor=None)`: Thread-safe SQLite WAL trace store with `create_run`, `save_run`, `append_step`, `finalize_run`, `get_run`, `list_runs`, `delete_run`, `find_run_by_prefix`, `get_steps`, `get_child_runs`.
- `load_config(path=None) -> AgentPdbConfig`: Load `.agent-pdb.toml`.
- `resolve_db_path(config: AgentPdbConfig) -> Path`: Resolve the SQLite database path.
- `Redactor(custom_patterns=None)`: Non-mutating recursive secret scrubber (`redact_text`, `redact_value`, `redact_step`, `redact_run`).

## Time-Travel Replay

- `ReplayEngine(store)`:
  - `engine.replay(parent_run_id, agent_fn, *, from_step=1, args=(), kwargs=None, overrides=None, name=None, tags=None, strict_match=True, raise_on_error=True) -> RunRecord`
  - `await engine.areplay(...) -> RunRecord`
  - `engine.session(parent_run_id, *, from_step=1, overrides=None, ...) -> AgentSession`
- `ReplayError`: Raised when `parent_run_id` is missing, `from_step` is out of range, or strict prefix matching diverges.
- `ReplayedStepError`: Raised during replay when a mocked step originally raised an error.

## Diffing & Contract Checking

- `diff_runs(run_a: RunRecord, run_b: RunRecord) -> RunDiff`: Computes `identical`, `first_diverging_step`, `step_diffs`, `token_delta`, `cost_delta_usd`, and `duration_delta_ms`.
- `check_run(run: RunRecord, contract: CheckContract) -> CheckResult`
- `check_runs(runs: Sequence[RunRecord], contract: CheckContract) -> list[CheckResult]`
- `load_contract(path: Path | None = None) -> CheckContract`

## Exporters (`agent_pdb.reporting.exporters`)

- `export_json(run: RunRecord, redactor: Redactor | None = None) -> str`
- `export_html(run: RunRecord, redactor: Redactor | None = None) -> str`
- `export_junit(runs_or_results, redactor: Redactor | None = None) -> str`
- `format_markdown_summary(results, *, runs_by_id=None, redactor=None) -> str`

## Data Models (`agent_pdb.models`)

All models are strict Pydantic v2 models: `RunRecord`, `StepRecord`, `StepKind`, `RunStatus`, `TokenUsage`, `RunDiff`, `StepDiff`, `FieldChange`, `CheckContract`, `CheckResult`, `CheckViolation`, `AgentPdbConfig`, plus `safe_serialize()`.
