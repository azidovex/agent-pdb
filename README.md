<p align="center">
  <img src="assets/logo.svg" alt="agent-pdb logo" width="140">
</p>

<h1 align="center">agent-pdb</h1>

<p align="center">
  <strong>pdb for AI agents. Record, inspect, diff, and time-travel replay any agent run.</strong>
</p>

<p align="center">
  <a href="https://github.com/azidovex/agent-pdb/actions/workflows/ci.yml"><img src="https://github.com/azidovex/agent-pdb/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/azidovex/agent-pdb"><img src="https://img.shields.io/badge/coverage-92%25-brightgreen" alt="Coverage"></a>
  <a href="https://pypi.org/project/agent-pdb/"><img src="https://img.shields.io/pypi/v/agent-pdb?label=pypi" alt="PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
  <a href="https://github.com/azidovex/agent-pdb/stargazers"><img src="https://img.shields.io/github/stars/azidovex/agent-pdb?style=social" alt="GitHub Stars"></a>
</p>

<p align="center">
  <a href="#30-second-quickstart">Quickstart</a> ·
  <a href="#core-workflows">Core Workflows</a> ·
  <a href="#how-it-compares">Comparison</a> ·
  <a href="#ci-regression-gate">CI Gate</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://azidovex.github.io/agent-pdb">Docs</a>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="agent-pdb time-travel replay demo" width="880">
</p>

---

## Why agent-pdb?

Debugging a multi-step AI agent with `print()` logs or cloud dashboards is slow, noisy, and expensive:

- **Every code tweak re-runs everything from step 1** — burning LLM tokens, waiting seconds on upstream calls, and re-triggering side-effecting tools.
- **Non-determinism hides root causes** — when run B behaves differently from run A, you need the exact step and field where they diverged.
- **Cloud observability requires accounts, API keys, and shipping prompts off your machine** — even when you just want `pdb` locally.

**`agent-pdb`** brings the classic debugger workflow to AI agents:

- **100% local-first**: Records every tool call, LLM call, state snapshot, and exception into a single SQLite WAL file (`.agent_pdb/traces.sqlite`). Zero cloud accounts, zero telemetry, zero LLM SDK dependencies.
- **True time-travel replay**: Fork any recorded run at step `N`. Steps `1..N-1` return their recorded outputs (or custom `--override-output` values) with **zero real tool execution and zero LLM API calls**; live execution resumes at step `N`.
- **Pinpoint diffs & CI gates**: Diff any two runs to find the exact first diverging step, or enforce step/latency/token/cost/tool contracts in GitHub Actions.
- **Safe by default**: Automatic three-boundary secret redaction before persistence, export, and display, plus a strictly `127.0.0.1` offline Web UI.

---

## 30-Second Quickstart

Try the full record → inspect → time-travel replay → diff loop locally with **zero API keys**:

```bash
git clone https://github.com/azidovex/agent-pdb.git
cd agent-pdb
uv sync --extra dev

# 1. Record a failing run (deliberate refund-calculation bug at step 3)
uv run python examples/support_agent.py

# 2. Inspect the failure timeline (or copy the short Run ID printed above)
uv run agent-pdb list
RUN_ID=$(uv run python -c "from agent_pdb import TraceStore; s = TraceStore('.agent_pdb/traces.sqlite'); print(s.list_runs(limit=1)[0].run_id); s.close()")
uv run agent-pdb inspect "$RUN_ID"

# 3. Time-travel replay from step 3 with the fix (steps 1-2 mocked with 0 side effects!)
uv run agent-pdb replay "$RUN_ID" --from-step 3 \
  --script examples/support_agent.py:run_fixed_agent

# 4. Diff the failed parent run against the replayed fix
REPLAY_ID=$(uv run python -c "from agent_pdb import TraceStore; s = TraceStore('.agent_pdb/traces.sqlite'); print(s.list_runs(limit=1)[0].run_id); s.close()")
uv run agent-pdb diff "$RUN_ID" "$REPLAY_ID"
```

Or install into your own Python 3.11+ project:

```bash
uv add agent-pdb          # or: pip install agent-pdb
agent-pdb init            # scaffolds .agent-pdb.toml + sample_agent.py
python sample_agent.py
agent-pdb ui              # opens offline Web UI at http://127.0.0.1:8765/
```

### Use as an Agent Skill

Install the vendor-neutral [Agent Skill](skills/agent-pdb/SKILL.md) for Claude Code, Codex, Cursor, Antigravity, or Agensi.io:

```bash
npx skills add azidovex/agent-pdb
```

---

## Core Workflows

### 1. Record Any Python Agent (Sync or Async)

Instrument functions with `@trace_agent`, `@trace_tool`, and `@trace_llm`, or use `AgentSession` directly. Zero vendor SDKs required (built-in idempotent wrappers also exist for OpenAI, Anthropic, Gemini, and Ollama via `wrap_openai_client`, `wrap_anthropic_client`, `wrap_gemini_client`, and `ollama_chat`).

```python
from typing import Any

from agent_pdb import get_current_session, trace_agent, trace_llm, trace_tool


@trace_tool(name="lookup_order")
def lookup_order(order_id: str) -> dict[str, Any]:
    return {"order_id": order_id, "subtotal_usd": 120.0, "promo_discount_usd": 20.0}


@trace_llm(name="draft_reply", model="mock-gpt-4o-mini")
def draft_reply(order: dict[str, Any]) -> dict[str, Any]:
    refund = float(order["subtotal_usd"]) - float(order["promo_discount_usd"])
    return {
        "reply": f"Approved ${refund:.2f} refund for {order['order_id']}.",
        "usage": {
            "prompt_tokens": 110,
            "completion_tokens": 32,
            "total_tokens": 142,
            "cost_usd": 0.00019,
        },
    }


@trace_agent(name="refund-agent", tags=["support"])
def run_refund_agent(order_id: str = "ORD-8821") -> dict[str, Any]:
    order = lookup_order(order_id)
    result = draft_reply(order)
    session = get_current_session()
    if session is not None:
        session.snapshot({"order_id": order_id, "status": "approved"})
    return result


# @trace_agent automatically opens an AgentSession (or use `with AgentSession(...)` for session.run_id)
output = run_refund_agent("ORD-8821")
print(output["reply"])
```

### 2. Time-Travel Replay & Output Overrides

Resume live execution from step `N` while mocking steps `1..N-1` from SQLite:

```bash
# Preview which steps will be mocked vs executed live
agent-pdb replay <run-id> --from-step 3 --dry-run

# Replay from step 3 with fixed code (steps 1..2 never execute their bodies)
agent-pdb replay <run-id> --from-step 3 \
  --script examples/support_agent.py:run_fixed_agent

# Test a "what-if" scenario by overriding a recorded step's output with JSON
OVERRIDE='{"order_id":"ORD-8821","customer_tier":"gold","item":"Keyboard",'
OVERRIDE+='"subtotal_usd":120.0,"promo_discount_usd":0.0,"days_since_purchase":5}'
agent-pdb replay <run-id> --from-step 3 \
  --script examples/support_agent.py:run_fixed_agent \
  --override-output "1=$OVERRIDE"
```

### 3. Interactive `pdb`-Style Terminal Stepper

Step forward, backward, jump to any step, inspect payloads, and diff state snapshots right in your terminal:

```bash
agent-pdb step <run-id>
```

Commands inside the stepper: `n` (next), `b`/`p` (back), `g <n>` (jump to step), `i` (inspect full input/output/state/error), `d` (state diff vs previous step), `l` (list all steps), `f` (fork/replay command), `h`/`?` (help), `q` (quit).

### 4. Side-by-Side Run Diffing

Pinpoint the exact first diverging step, field-level payload changes, and token/cost/latency deltas:

```bash
agent-pdb diff <run-a> <run-b>
```

### 5. Offline Local Web UI & Portable Exports

Explore runs visually with zero external CDN requests, bound strictly to `127.0.0.1`:

```bash
agent-pdb ui --port 8765
```

Export redacted portable reports in JSON, self-contained HTML, or JUnit XML:

```bash
agent-pdb export <run-id> --format html --output trace-report.html
agent-pdb export <run-id> --format json --output trace.json
agent-pdb export <run-id> --format junit --output trace-junit.xml
```

### 6. Automatic Secret Redaction

`Redactor` runs by default before SQLite persistence, before exports, and before CLI/Web UI rendering. It scrubs OpenAI (`sk-...`), Anthropic (`sk-ant-...`), GitHub (`ghp_...`/`github_pat_...`), AWS (`AKIA...`), Google (`AIza...`), Slack/Stripe tokens, `Bearer` headers, JWTs, PEM blocks, credential URLs, and generic `password`/`secret`/`token`/`api_key` pairs (including JSON-in-string and dict keys), plus custom regexes:

```python
from agent_pdb import Redactor

redactor = Redactor(custom_patterns=[r"CORP_SECRET_[A-Z0-9]{8}"])
safe = redactor.redact_value(
    {"auth": "Bearer sk-proj-example1234567890", "note": "CORP_SECRET_ABCD1234"}
)
print(safe)
```

---

## Architecture

```mermaid
flowchart LR
  A["Python Agent (@trace_agent / @trace_llm / @trace_tool)"] --> B["AgentSession (contextvars)"]
  B --> C["Redactor (Secrets Scrubbed)"]
  C --> D[("SQLite WAL TraceStore (.agent_pdb/traces.sqlite)")]
  D --> E["ReplayEngine (Mock 1..N-1, Live N+)"]
  D --> F["DiffEngine (First Diverging Step)"]
  D --> G["InteractiveStepper (pdb TUI)"]
  D --> H["Offline Web UI (127.0.0.1)"]
  D --> I["CI CheckContract Gate & Exporters"]
```

---

## How It Compares

| Feature | `agent-pdb` | LangSmith | Langfuse | Arize Phoenix |
| --- | :---: | :---: | :---: | :---: |
| **100% Local-first (single SQLite file)** | ✅ | ❌ (Cloud/self-hosted stack) | ⚠️ (Docker/Postgres stack) | ⚠️ (Local server/OTel) |
| **Zero cloud account & zero telemetry** | ✅ | ❌ | ⚠️ (Self-host) | ✅ |
| **Zero-side-effect step-N time-travel replay** | ✅ | ❌ | ❌ | ❌ |
| **Step output override injection (`--override-output`)** | ✅ | ❌ | ❌ | ❌ |
| **Interactive `pdb`-style terminal stepper** | ✅ | ❌ | ❌ | ❌ |
| **Pre-persistence default secret redaction** | ✅ | ⚠️ (Manual config) | ⚠️ (Manual config) | ⚠️ (Manual config) |
| **Offline single-command Web UI (`127.0.0.1`)** | ✅ | ❌ | ❌ | ✅ |
| **Built-in CI budget/tool contract GitHub Action** | ✅ | ⚠️ (Custom evals) | ⚠️ (Custom evals) | ⚠️ (Custom evals) |
| **Zero LLM framework / SDK lock-in** | ✅ | ⚠️ (LangChain-centric) | ✅ | ✅ |

> **When to use cloud observability instead:** Choose LangSmith, Langfuse, or Arize Phoenix when you need multi-user cloud dashboards, production fleet monitoring, hosted prompt management, or large-scale evaluation datasets. Choose `agent-pdb` when you want a fast, zero-account local debugger, zero-side-effect step-`N` time-travel replay, and a deterministic CI regression gate.

---

## CI Regression Gate

Enforce step limits, latency ceilings, token/cost budgets, and required/forbidden tool invariants on every pull request using the built-in composite GitHub Action (`action.yml`):

```yaml
name: Agent Regression Gate

on:
  pull_request:

permissions:
  contents: read
  pull-requests: write

jobs:
  agent-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: astral-sh/setup-uv@v5

      - name: Record evaluation runs
        run: uv run python examples/support_agent.py --fixed

      - name: Enforce agent-pdb contract
        uses: azidovex/agent-pdb@v0.1.0
        with:
          trace-path: ".agent_pdb/traces.sqlite"
          max-steps: "10"
          max-duration-ms: "15000"
          max-tokens: "2000"
          max-cost-usd: "0.05"
          required-tools: "lookup_order,calculate_refund"
          forbidden-tools: "delete_production_db"
          junit-path: "agent-pdb-junit.xml"
          markdown-summary-path: "agent-pdb-summary.md"
          write-step-summary: "true"
          comment-pr: "true"
```

---

## Benchmarks

Measured locally with `uv run python benchmarks/bench.py` on **Python 3.12.16**, **Linux 7.0.0-48-generic (x86_64)**, SQLite WAL mode with `TraceStore(..., redact_secrets=True)` enabled:

| Benchmark | Measured Result |
| --- | --- |
| **Per-step recording overhead** (500 steps, `@trace_tool` + SQLite WAL + Redactor) | **0.560 ms / step** (`559.99 µs` net vs `0.27 µs` baseline) |
| **SQLite `TraceStore` write throughput** (1,000 steps, WAL + Redactor) | **1,868.9 steps / sec** (`535.06 ms` total) |
| **Time-travel replay speedup** (6-step workflow, replay from step 6 @ 50 ms/step) | **4.67× faster** (`313.9 ms` live → `67.3 ms` replay) |
| **Time-travel replay speedup** (6-step workflow, replay from step 6 @ 100 ms/step) | **5.68× faster** (`609.5 ms` live → `107.3 ms` replay) |

Reproduce on your own hardware:

```bash
uv run python benchmarks/bench.py
```

---

## Roadmap

- [x] SQLite WAL `TraceStore` with migrations, `contextvars` sessions, and three-boundary secret redaction
- [x] Deterministic step-`N` `ReplayEngine` (sync + async) with `--override-output` injection
- [x] Interactive `pdb`-style terminal stepper, side-by-side `diff`, and offline `127.0.0.1` Web UI
- [x] `CheckContract` CI regression gate, JUnit/HTML/JSON exporters, and composite GitHub Action
- [ ] Streaming LLM token-chunk recording & replay support
- [ ] Native LangGraph / CrewAI / PydanticAI one-line callback adapters
- [ ] Interactive breakpoint conditions in `agent-pdb step` (e.g., break on tool error or token threshold)

---

## Contributing, Security & License

- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) for `uv` dev setup, `ruff`, `mypy --strict`, and `pytest` instructions.
- **Security**: See [SECURITY.md](SECURITY.md) for our local security model and private vulnerability disclosure via GitHub Security Advisories.
- **License**: Released under the [MIT License](LICENSE) © 2026 `azidovex`.

## Star History

<a href="https://star-history.com/#azidovex/agent-pdb&Date">
  <img src="https://api.star-history.com/svg?repos=azidovex/agent-pdb&type=Date" alt="Star History Chart" width="600">
</a>
