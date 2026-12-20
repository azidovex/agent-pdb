# `agent-pdb` — Architecture & Design

> **pdb for AI agents.** Record, inspect, diff, and time-travel replay any agent run.

`agent-pdb` is a local-first, zero-infrastructure debugger for Python AI agents. It captures every LLM call, tool invocation, state transition, and error into a single SQLite trace store (`.agent_pdb/traces.sqlite`), then lets developers step through runs interactively, diff two executions to pinpoint the first diverging step, enforce CI budget/tool contracts, and time-travel replay from any step `N` without re-executing earlier side-effecting tools or LLM calls.

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Instrumentation["1. Instrumentation (Python SDK)"]
        A["Agent Code<br/>@record_tool / @record_llm / Session"] --> B["safe_serialize()"]
    end

    subgraph Sanitization["2. Secret Redaction"]
        B --> C["Redactor<br/>(Pre-persistence scrub)"]
    end

    subgraph Storage["3. Local Persistence"]
        C --> D[("SQLite TraceStore<br/>.agent_pdb/traces.sqlite<br/>WAL + Migrations")]
    end

    subgraph Engines["4. Analysis & Execution Engines"]
        D --> E["ReplayEngine<br/>(Time-travel 1..N-1 mocked,<br/>live from N)"]
        D --> F["DiffEngine<br/>(First diverging step,<br/>field + cost deltas)"]
        D --> G["Checker<br/>(Budgets, tools, status)"]
    end

    subgraph Interfaces["5. Developer Interfaces"]
        D --> H["CLI (Typer + Rich)<br/>list / inspect / diff / check / replay"]
        D --> I["Interactive Stepper<br/>(pdb-style next/prev/jump/state)"]
        D --> J["Offline Web UI<br/>(127.0.0.1 stdlib HTTP,<br/>embedded HTML/CSS/JS)"]
        D --> K["Exporters<br/>(JSON / Self-contained HTML / JUnit XML)"]
    end

    E -->|"Forked child run<br/>(parent_run_id, fork_from_step)"| C
    F --> H
    G --> H
    G --> K
    J -.->|"Redactor (API response boundary)"| J
    K -.->|"Redactor (Pre-export boundary)"| K
```

### Package Layout (`src/agent_pdb/`)

| Module | Responsibility |
| --- | --- |
| `models.py` | Strict Pydantic v2 data models (`RunRecord`, `StepRecord`, `TokenUsage`, `RunDiff`, `CheckContract`, `AgentPdbConfig`) and `safe_serialize()`. |
| `redaction.py` | Recursive secret redaction engine (built-in API key/token/JWT/PEM/credential patterns + user-supplied regexes). |
| `store.py` | `TraceStore` over Python stdlib `sqlite3` with WAL mode, `busy_timeout`, foreign keys, schema migrations, and typed CRUD/query methods. |
| `recorder.py` | Context manager (`AgentSession` / `record_run`) and decorators (`@record_tool`, `@record_llm`, `@record_step`) for capturing runs cleanly. |
| `replay.py` | `ReplayEngine` for deterministic time-travel replay from step `N`, output overrides (`--override-output`), and forked child run creation. |
| `diff.py` | `DiffEngine` for step-by-step comparison, `first_diverging_step` detection, and token/cost/duration deltas. |
| `checker.py` | `Checker` for evaluating `CheckContract` rules (step/token/cost/duration budgets, required/forbidden tools, allowed statuses). |
| `stepper.py` | Interactive terminal debugger (`n`/`p`/`g`/`s`/`i`/`o`/`q`) inspired by Python's `pdb`. |
| `exporters.py` | Redacted JSON, self-contained HTML report (zero external CDNs), and CI-friendly JUnit XML exporters. |
| `web.py` | Localhost-only (`127.0.0.1`) stdlib HTTP server serving a zero-build, embedded HTML/CSS/JS trace explorer and JSON API. |
| `cli.py` | Typer + Rich CLI entrypoint (`agent-pdb`). |

---

## 2. SQLite Trace Schema

All traces live in a single local SQLite database (default `.agent_pdb/traces.sqlite`). On every connection open, `TraceStore` executes:

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;
```

- **WAL mode** enables concurrent readers (e.g., Web UI or `agent-pdb inspect`) while an agent process is actively recording steps.
- **`busy_timeout = 5000`** avoids transient `SQLITE_BUSY` failures under concurrent CLI/agent access.
- **`foreign_keys = ON`** enforces referential integrity between `steps` and `runs`, and between forked child runs and their parent runs.

### Schema DDL (Migration v1)

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     INTEGER PRIMARY KEY,
    applied_at  TEXT    NOT NULL,
    description TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT    PRIMARY KEY,
    name            TEXT    NOT NULL,
    status          TEXT    NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'replayed')),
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
);

CREATE TABLE IF NOT EXISTS steps (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    step_index          INTEGER NOT NULL CHECK (step_index >= 1),
    kind                TEXT    NOT NULL CHECK (kind IN ('llm', 'tool', 'state', 'error', 'agent')),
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
);
```

### Indexes

```sql
CREATE INDEX IF NOT EXISTS idx_runs_started_at    ON runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_status        ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_parent_run_id ON runs(parent_run_id);
CREATE INDEX IF NOT EXISTS idx_steps_run_step     ON steps(run_id, step_index ASC);
CREATE INDEX IF NOT EXISTS idx_steps_kind_name    ON steps(kind, name);
```

### Lineage & Migrations

- **Forked run lineage**: Every time-travel replay sets `parent_run_id` to the source `run_id` and `fork_from_step` to `N` (1-based). `ON DELETE SET NULL` ensures deleting a parent run never orphans or corrupts child traces.
- **Forward-only migrations**: `schema_migrations` tracks applied integer versions. `TraceStore` applies pending migrations inside an exclusive transaction on initialization, making upgrades idempotent and safe.

---

## 3. Deterministic Time-Travel Replay Design

Debugging a 15-step agent that failed at step 12 should not require paying for 11 LLM calls or re-running side-effecting tools (sending emails, mutating databases, charging cards) just to test a fix at step 12.

### How `ReplayEngine` Works

```mermaid
sequenceDiagram
    participant User as Developer / CLI
    participant Engine as ReplayEngine
    participant Store as SQLite TraceStore
    participant Agent as Agent Function

    User->>Engine: replay(parent_run_id, from_step=N, override_output=...)
    Engine->>Store: load_run(parent_run_id)
    Engine->>Store: create_run(child_run_id, parent_run_id, fork_from_step=N)
    Engine->>Agent: Execute agent under active ReplayContext

    loop Steps 1 .. N-1
        Agent->>Engine: invoke @record_tool / @record_llm (step k < N)
        Note over Engine: Real tool / LLM function is NOT called
        Engine->>Store: record step k (replayed=True, output from parent or override)
        Engine-->>Agent: Return recorded output (or raise recorded error)
    end

    Note over Engine: Cursor reaches step N — switch to LIVE mode

    loop Steps N .. end
        Agent->>Engine: invoke @record_tool / @record_llm (step k >= N)
        Engine->>Agent: Execute REAL function (or inject override at step N)
        Engine->>Store: record step k (replayed=False, fresh output & tokens)
        Engine-->>Agent: Return live output
    end

    Engine->>Store: finalize_run(child_run_id, status=REPLAYED or FAILED)
    Engine-->>User: Return child RunRecord
```

### Key Mechanics

1. **Zero Side Effects for Steps `1..N-1`**:
   - When the agent runs inside a `ReplayEngine` context, the active session holds a `ReplayContext` backed by the parent run's recorded `steps`.
   - For any instrumented call (`@record_tool`, `@record_llm`, or explicit `session.step(...)`) while `current_step_index < fork_from_step`:
     - `ReplayEngine` looks up the parent step at `current_step_index` (validating step name/kind consistency so silent divergence is surfaced immediately).
     - The underlying Python function is **never invoked**—no network calls, no filesystem mutations, no LLM token spend.
     - The recorded `output_data` (or an injected override) is returned directly to the caller, and a corresponding `StepRecord(replayed=True)` is written to the child run so the child trace is completely self-contained and diffable against the parent.
2. **Output Overrides (`--override-output`)**:
   - Users can supply overrides keyed by 1-based step index (e.g., `--override-output 4='{"status": "ok"}'` or a dict `{step_index: value}` in Python).
   - If an override targets a step `k < N`, the overridden value is returned in place of the parent's recorded output during the mocked prefix (enabling "what-if" counterfactual testing of downstream steps).
   - If an override targets step `N` itself, the overridden value replaces step `N`'s execution and live execution continues from `N+1`.
3. **Resuming Live Execution from Step `N`**:
   - Once the step counter reaches `fork_from_step`, `ReplayContext` transitions from mocked replay to live recording.
   - All subsequent tool calls, LLM calls, state snapshots, and errors execute normally and are persisted with `replayed=False`.
   - The child run is linked via `parent_run_id` and `fork_from_step`, allowing `agent-pdb diff <parent_id> <child_id>` to immediately show the exact divergence starting at step `N`.

---

## 4. Secret Redaction Pipeline

Agent traces routinely contain API keys, bearer tokens, database URLs, and credentials inside prompts, headers, or tool outputs. `agent-pdb` treats secret redaction as a **defense-in-depth pipeline** enforced at three independent boundaries:

1. **Pre-persistence (before SQLite write)**: Every `StepRecord` (`input_data`, `output_data`, `state_snapshot`, `error`, `metadata`) and `RunRecord` (`metadata`, `error`) is recursively scrubbed by `Redactor` after `safe_serialize()` and before insertion into SQLite (enabled by default via `AgentPdbConfig.redact_secrets = True`).
2. **Pre-export (before JSON / HTML / JUnit output)**: Exporters run `Redactor` again on the serialized payload so that even traces recorded with `redact_secrets=False` (or imported from older databases) cannot leak secrets when shared in CI artifacts or bug reports.
3. **Web UI API responses**: The local Web UI server passes serialized run/step payloads through `Redactor` before emitting HTTP JSON responses.

### Redaction Rules

- **Built-in patterns** (replaced with `[REDACTED:<KIND>]` or `[REDACTED]`):
  - OpenAI / Anthropic / Google / AWS / GitHub / Slack / Stripe keys (e.g., `sk-...`, `sk-ant-...`, `AIza...`, `AKIA...`, `ghp_...`, `xoxb-...`)
  - `Authorization: Bearer <token>` and `Basic <base64>` headers
  - JWT tokens (`eyJ...`)
  - Private key PEM blocks (`-----BEGIN ... PRIVATE KEY-----`)
  - Connection strings with embedded credentials (`postgres://user:pass@host`, `redis://:pass@host`)
  - Sensitive dictionary keys (`api_key`, `apikey`, `secret`, `password`, `passwd`, `token`, `authorization`, `private_key`, `access_key`, `client_secret`) whose values are masked regardless of format.
- **Custom patterns**: Users can append arbitrary regex patterns via `AgentPdbConfig.custom_redaction_patterns` or CLI flags.

---

## 5. Security Model

`agent-pdb` is designed to be safe to run on developer laptops and CI runners handling sensitive prompts and tool outputs:

| Threat Surface | Mitigation |
| --- | --- |
| **Network exposure of traces** | The offline Web UI binds exclusively to `127.0.0.1` by default (`AgentPdbConfig.default_host = "127.0.0.1"`). Non-loopback binding requires an explicit user flag and emits a clear warning. |
| **XSS in Web UI & HTML exports** | All untrusted trace content rendered in HTML reports is escaped via `html.escape(..., quote=True)`. In the embedded Web UI, DOM rendering uses `textContent` / safe DOM builders—never `innerHTML` with raw trace strings—and JSON embedded inside `<script>` tags escapes `</` sequences (`<\/`). |
| **Path traversal** | Export paths, trace directory resolution, and Web UI route parameters are normalized with `Path.resolve()` and validated against allowed roots/identifiers (strict run ID validation, no arbitrary filesystem reads via HTTP). |
| **External CDN / telemetry leakage** | Zero external CDNs, zero Google Fonts, zero analytics, zero phone-home calls. The Web UI and HTML export are 100% self-contained and work offline in air-gapped environments. |
| **Crash / DoS via hostile Python objects** | `safe_serialize(value, max_depth=12)` defensively handles circular references (`"<circular reference>"`), deeply nested graphs (`"<max depth exceeded>"`), non-finite floats (`NaN`/`Inf`), raw `bytes`/`bytearray`/`memoryview` (bounded base64 encoding capped at 64 KiB inline), `set`/`frozenset` (deterministically sorted lists), `datetime`/`UUID`/`Path`/`Decimal`/`Enum`, Pydantic models, dataclasses, exceptions, and custom objects whose `__repr__` raises. |
| **SQL injection** | All SQLite queries use parameterized `?` placeholders; dynamic SQL string interpolation is prohibited. |

---

## 6. Key Design Tradeoffs & Rejected Alternatives

### 1. SQLite vs. JSONL Files vs. PostgreSQL
- **Chosen: Single local SQLite database (WAL mode)**
  - Zero setup, ships in Python's stdlib (`sqlite3`), supports atomic transactions, indexed queries (`run_id`, `status`, `parent_run_id`, `kind`), and concurrent read/write access via WAL.
- **Rejected: Directory of JSONL files**
  - Fast to append, but slow to filter/search across hundreds of runs, lacks foreign-key lineage (`parent_run_id`), and is prone to partial-line corruption on process crashes.
- **Rejected: PostgreSQL / external server**
  - Violates the "pdb for AI agents" local-first ethos; developers should not need Docker or a cloud account just to debug a local agent script.

### 2. Zero-Build Embedded Web UI vs. React / Vite SPA
- **Chosen: Embedded HTML/CSS/JS served by Python stdlib `http.server`**
  - Zero Node/npm dependency, zero build step, tiny wheel size, 100% offline, and trivial to audit for XSS.
- **Rejected: React / Vite / Tailwind frontend**
  - Adds heavy build tooling, npm supply-chain risk, and complicates packaging/contributions for a Python CLI debugger.

### 3. Explicit Decorators & Context Managers vs. Framework Monkey-Patching
- **Chosen: Explicit `@record_tool`, `@record_llm`, and `AgentSession` context manager**
  - Framework-agnostic (works with plain Python, OpenAI SDK, Anthropic SDK, LangGraph, CrewAI, PydanticAI, etc.), predictable, statically typed (`mypy --strict`), and never breaks when upstream libraries refactor internal private methods.
- **Rejected: Global monkey-patching of HTTP clients or agent frameworks**
  - Fragile across library versions, hides control flow during time-travel replay, and makes deterministic step-index alignment unreliable.

### 4. Strict Pydantic v2 Models vs. Untyped Dicts
- **Chosen: Strict Pydantic v2 `BaseModel`s (`extra="forbid"`)**
  - Guarantees schema integrity across recorder, store, diff, replay, checker, and exporters, provides clean JSON serialization, and pairs naturally with `mypy --strict`.
- **Rejected: Raw `dict[str, Any]` payloads everywhere**
  - Encourages subtle key-name drift between storage, diffing, and UI layers.
