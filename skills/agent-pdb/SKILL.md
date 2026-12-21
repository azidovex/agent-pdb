---
name: agent-pdb
description: >-
  Local-first debugger ("pdb for AI agents") to record, inspect, step through,
  diff, time-travel replay, and CI-gate multi-step Python AI agent runs using a
  local SQLite WAL trace store with automatic secret redaction. Use when
  debugging multi-step agent failures, tool/LLM loops, non-deterministic
  regressions, or token/cost/latency budget violations.
license: MIT
metadata:
  author: azidovex
  repository: https://github.com/azidovex/agent-pdb
  version: "0.1.0"
---

# agent-pdb

**pdb for AI agents.** Record, inspect, diff, and time-travel replay any multi-step Python agent run locally with zero cloud accounts, zero telemetry, and zero required LLM SDKs.

## When to Use This Skill

Activate `agent-pdb` whenever the user is:

- Debugging a failing or looping multi-step AI agent in Python.
- Iterating on a bug at step `N` without re-running expensive upstream LLM calls or side-effecting tools (`1..N-1`).
- Comparing two agent runs to pinpoint the exact first diverging step, payload change, or token/cost/latency delta.
- Inspecting agent traces in the terminal or an offline local Web UI.
- Enforcing behavioral or budget contracts (`max_steps`, `max_duration_ms`, `max_tokens`, `max_cost_usd`, `required_tools`, `forbidden_tools`) in CI.

## Zero-Setup Install

Requires Python 3.11+:

```bash
uv tool install agent-pdb
# or: pip install agent-pdb
# or inside a uv project: uv add agent-pdb
```

Scaffold a starter `.agent-pdb.toml` and `sample_agent.py` if needed:

```bash
agent-pdb init
```

## Core Workflows

### 1. Record an Agent Run

Wrap agent entrypoints, tools, and LLM calls with decorators (sync or `async def`), or use `AgentSession` explicitly:

```python
from agent_pdb import AgentSession, get_current_session, trace_agent, trace_llm, trace_tool


@trace_tool(name="lookup_order")
def lookup_order(order_id: str) -> dict[str, object]:
    return {"order_id": order_id, "subtotal_usd": 120.0}


@trace_llm(name="plan_reply", model="gpt-4o-mini")
def plan_reply(order: dict[str, object]) -> dict[str, object]:
    return {"reply": f"Order {order['order_id']} ready."}


@trace_agent(name="support-agent", tags=["debug"])
def run_agent(order_id: str = "ORD-1") -> dict[str, object]:
    order = lookup_order(order_id)
    result = plan_reply(order)
    session = get_current_session()
    if session is not None:
        session.snapshot({"order_id": order_id, "done": True})
    return result
```

Zero-dependency, idempotent client wrappers are also available: `wrap_openai_client`, `wrap_anthropic_client`, `wrap_gemini_client`, and `ollama_chat`.

### 2. List & Inspect Recorded Traces

All subcommands accept global `--db PATH`, `--trace-dir DIR`, or `--config PATH` before the subcommand name. Run IDs accept unique prefixes.

```bash
agent-pdb list [--limit 25] [--status completed|failed|replayed|running] [--name NAME] [--tag TAG]
agent-pdb inspect <run-id> [--full]
agent-pdb step <run-id>
```

Interactive stepper (`agent-pdb step`) commands: `n` (next), `b`/`p` (back), `g <n>` (jump), `i` (inspect payloads), `d` (state diff vs previous step), `l` (list steps), `f` (show replay fork command), `h`/`?` (help), `q` (quit).

### 3. Time-Travel Replay from Step N

Mock steps `1..N-1` from SQLite with **zero real tool execution and zero LLM API calls**, then resume live execution at step `N`:

```bash
# Preview mocked vs live steps without executing the agent
agent-pdb replay <run-id> --from-step 3 --dry-run

# Replay from step 3 using a script or importable module
agent-pdb replay <run-id> --from-step 3 --script path/to/agent.py:run_fixed_agent
agent-pdb replay <run-id> --from-step 3 --target my_pkg.agent:run_agent

# Inject a JSON output override at any step (repeatable)
agent-pdb replay <run-id> --from-step 3 \
  --script path/to/agent.py:run_fixed_agent \
  --override-output '1={"order_id":"ORD-1","subtotal_usd":99.0}'
```

Pass `--no-strict` to disable strict step kind/name prefix matching during replay.

### 4. Diff Two Runs

Highlight the exact first diverging step, field-level before/after diffs, and token/cost/latency deltas:

```bash
agent-pdb diff <run-a> <run-b>
```

### 5. Offline Web UI & Redacted Exports

```bash
# Offline Web UI bound strictly to 127.0.0.1 (zero external CDNs)
agent-pdb ui --port 8765 [--no-browser]

# Export redacted portable reports (prints to stdout if --output is omitted)
agent-pdb export <run-id> --format json --output trace.json
agent-pdb export <run-id> --format html --output trace.html
agent-pdb export <run-id> --format junit --output trace-junit.xml
```

### 6. CI Regression & Budget Gate

Validate a run ID, SQLite DB, JSON trace file, or directory of JSON traces against a contract (exits `0` on pass, `1` on violation):

```bash
agent-pdb check .agent_pdb/traces.sqlite \
  --max-steps 10 \
  --max-duration-ms 15000 \
  --max-tokens 5000 \
  --max-cost-usd 0.05 \
  --required-tool lookup_order \
  --forbidden-tool delete_production_db \
  --junit agent-pdb-junit.xml \
  --markdown-summary agent-pdb-summary.md
```

Or pass `--contract path/to/contract.toml` (or `[check]` in `.agent-pdb.toml`).

## Security & Privacy Guarantees

- **100% local-first**: All traces live in local SQLite WAL storage (`.agent_pdb/traces.sqlite`) with zero cloud upload, zero telemetry, and zero paid API dependencies.
- **Three-boundary secret redaction**: `Redactor` automatically scrubs API keys (OpenAI, Anthropic, GitHub, AWS, Google, Slack, Stripe), Bearer/Basic headers, JWTs, PEM blocks, credential URLs, and sensitive key-value pairs before SQLite persistence, before exports, and before CLI/Web UI display.
- **Localhost-only Web UI**: `agent-pdb ui` binds to `127.0.0.1` by default, loads zero external CDN assets, and renders trace text safely via `textContent` with `Content-Security-Policy` and `X-Content-Type-Options: nosniff`.
