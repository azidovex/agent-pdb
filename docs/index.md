# agent-pdb

**pdb for AI agents.** Record, inspect, diff, and time-travel replay any agent run — 100% local-first, zero cloud lock-in, and zero required LLM SDKs.

<p align="center">
  <img src="assets/logo.svg" alt="agent-pdb logo" width="140">
</p>

## Why agent-pdb?

Debugging multi-step AI agents is painfully slow and expensive when every fix forces you to re-run upstream LLM calls and side-effecting tools from scratch.

`agent-pdb` records every tool call, LLM call, state snapshot, and exception into a local SQLite WAL database with automatic secret redaction. When step 4 fails, you can:

- **Inspect** the full execution timeline in your terminal or offline Web UI.
- **Step through** execution interactively with a `pdb`-style debugger (`n`, `b`, `g`, `i`, `d`, `l`, `f`).
- **Time-travel replay** from step `N` — mocking steps `1..N-1` with **zero side effects and zero API calls**, and resuming live execution at step `N`.
- **Diff** any two runs to pinpoint the exact first diverging step, field changes, and token/cost/latency deltas.
- **Gate CI** with behavioral and budget contracts (`max_steps`, `max_duration_ms`, `max_tokens`, `max_cost_usd`, `required_tools`, `forbidden_tools`).

## Key Features

| Capability | Details |
| --- | --- |
| **Local-first SQLite WAL** | Zero telemetry, zero external servers, single portable `.agent_pdb/traces.sqlite` file |
| **Deterministic Replay** | Mock steps `1..N-1` from recorded traces or inject `--override-output STEP=JSON` |
| **Interactive Stepper & Web UI** | Rich terminal `pdb` debugger + 100% offline `127.0.0.1` Web UI |
| **Defense-in-Depth Security** | Automatic secret redaction at storage, export, and UI boundaries |
| **Provider-Agnostic** | Decorators (`@trace_agent`, `@trace_llm`, `@trace_tool`) + zero-dep wrappers for OpenAI, Anthropic, Gemini, and Ollama |
| **CI Regression Action** | Drop-in GitHub Action with JUnit XML and PR Markdown summaries |

## Next Steps

- Follow the [Quickstart](quickstart.md) to record, replay, and diff your first agent in 2 minutes.
- Explore the [Recording Guide](guide/recording.md) and [Time-Travel Replay Guide](guide/replay.md).
- Check real measured performance in [Benchmarks](benchmarks.md).
