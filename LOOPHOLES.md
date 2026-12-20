# `agent-pdb` Adversarial Audit Report (M1–M3 Gate)

> **Auditor**: `loophole-auditor`  
> **Scope**: `DESIGN.md` and `src/agent_pdb/` (`__init__.py`, `models.py`, `config.py`, `redactor.py`, `store.py`, `recorder.py`, `replay.py`, `diff.py`, `checker.py`)  
> **Note**: M4 (CLI, interactive stepper, exporters, offline Web UI) is still in progress and will be audited in the next gate.

---

## Executive Summary & Scorecard

| Dimension | Score | Notes |
| --- | --- | --- |
| **Correctness** | 80 / 100 | Strong Pydantic v2 models, `safe_serialize`, and `Checker` boundaries; issues in `DiffEngine` container bool/int equality, `ReplayEngine` future overrides, SQLite new-DB migration race, and double-wrapped clients. |
| **Security** | 74 / 100 | Parameterized SQL and core API key/JWT/PEM/DB-URL redaction work well; HTTP/HTTPS URL credentials, JSON-encoded secrets inside strings, dict keys, `run.name`, `run.tags`, and `step.name` currently leak into SQLite. |
| **Replay Determinism** | 82 / 100 | Flat sync/async replay strictly prevents side effects for steps `1..N-1`; nested `@trace_tool` calls desynchronize step indices and `overrides` for `step > N` are silently ignored. |
| **Performance** | 88 / 100 | WAL mode, indexes, 500KB+ unicode payloads, and 10-thread writes on an initialized DB pass cleanly; `list_runs(tag=..., include_steps=True)` loads steps before pagination. |
| **Developer Experience** | 86 / 100 | `uv run ruff check src` and `uv run mypy --strict src` pass with 0 issues; clean duck-typed LLM wrappers; top-level TOML config silently ignores typos. |
| **Documentation** | 80 / 100 | Thorough docstrings throughout `src/agent_pdb/`; `DESIGN.md` has naming drift (`redaction.py`, `@record_tool`/`@record_llm` vs `redactor.py`, `@trace_tool`/`@trace_llm`). |
| **Overall Score** | **82 / 100** | **0 CRITICAL, 6 HIGH, 6 MEDIUM, 4 LOW** |

### Static Analysis Verification
- `uv run ruff check src` → **PASS** (`All checks passed!`)
- `uv run mypy --strict src` → **PASS** (`Success: no issues found in 9 source files`)

### Verified Passing Controls
- **Core secret patterns**: OpenAI (`sk-proj-...`, `sk-...`), Anthropic (`sk-ant-...`), GitHub (`ghp_...`, `github_pat_...`), AWS (`AKIA...`, inline `aws_secret_access_key=...`), Google (`AIza...`), `Bearer`, `Basic`, JWT, PEM private keys, and DB connection strings (`postgres://...`) are scrubbed from nested dicts/lists/tuples/exception messages before SQLite persistence.
- **Flat time-travel replay**: Verified with a file-writing side-effect spy that `from_step=3` executes **only** steps 3–4 (steps 1–2 never invoke the tool body), `from_step=1` executes all steps, `from_step=0/-1/999` raise `ReplayError`, async `areplay()` isolates steps `1..N-1`, and `@trace_agent` reuses the active replay session.
- **SQLite baseline**: WAL mode (`journal_mode=wal`), `foreign_keys=1`, `busy_timeout=5000`, 10-thread concurrent writes on an initialized DB (0 errors), corrupted file detection (`TraceStoreError`), circular references, `NaN`/`Inf`, `bytes`, `set`, custom objects with raising `__repr__`, and >500KB unicode/emoji outputs all work cleanly.
- **Checker boundaries**: Exact boundary values (`== max_steps`, `== max_duration_ms`, `== max_tokens`, `== max_cost_usd`) pass; strictly exceeding values fail with structured `CheckViolation`s.

---

## Findings

### HIGH

#### [HIGH-01] HTTP/HTTPS/FTP/SMTP URL credentials leak unredacted into SQLite
- **Severity**: `HIGH`
- **Category**: `security`
- **Evidence**: `src/agent_pdb/redactor.py:90-97`
  `_BUILTIN_TEXT_RULES` only matches database/broker schemes (`postgres|mysql|mariadb|mongodb|redis|rediss|amqp|amqps://`), missing `http://`, `https://`, `ftp://`, `ftps://`, `sftp://`, `smtp://`, `ws://`, `wss://`.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  import tempfile; from pathlib import Path
  from agent_pdb import TraceStore, AgentSession, StepKind
  with tempfile.TemporaryDirectory() as td:
      db = Path(td) / "t.sqlite"
      with TraceStore(db, redact_secrets=True) as st:
          with AgentSession(store=st) as s:
              s.record_step(kind=StepKind.TOOL, name="fetch", output_data="https://user:HttP_S3cr3t_99@api.example.com/v1")
      assert b"HttP_S3cr3t_99" not in db.read_bytes(), "LEAKED into SQLite!"
  '
  ```
  *Observed*: `AssertionError: LEAKED into SQLite!`
- **Suggested Fix**: Broaden the URL credential regex in `src/agent_pdb/redactor.py:93-95` to match any URI scheme containing `user:pass@`:
  ```python
  r"\b([a-zA-Z][a-zA-Z0-9+.-]*://)([^:\s/@]*:[^@\s/]+)(@)"
  ```

#### [HIGH-02] JSON-encoded secrets inside string payloads leak unredacted into SQLite
- **Severity**: `HIGH`
- **Category**: `security`
- **Evidence**: `src/agent_pdb/redactor.py:143-150`
  The generic `key=value` / `key: value` rule expects `\b(?:api_?key|password|...)\s*[:=]\s*`. When a tool returns a raw JSON string (e.g. HTTP response body or CLI stdout) such as `'{"api_key": "json_secret_value_12345", "password": "json_pw_999"}'`, the closing quote `"` sits between the key name and `:`, so the regex never matches.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import Redactor
  s = "{\"api_key\": \"json_secret_value_12345\", \"password\": \"json_pw_999\"}"
  out = Redactor().redact_text(s)
  assert "json_secret_value_12345" not in out and "json_pw_999" not in out, f"LEAKED: {out}"
  '
  ```
  *Observed*: `AssertionError: LEAKED: {"api_key": "json_secret_value_12345", "password": "json_pw_999"}`
- **Suggested Fix**: Allow optional closing quotes between the sensitive key name and `[:=]` in `src/agent_pdb/redactor.py:145-147` (e.g. `["']?\s*[:=]\s*`).

#### [HIGH-03] Secrets in dict keys, `run.name`, `run.tags`, and `step.name` bypass redaction and persist to SQLite
- **Severity**: `HIGH`
- **Category**: `security`
- **Evidence**: `src/agent_pdb/redactor.py:220-226,274-298`; `src/agent_pdb/store.py:291-317`
  `Redactor._redact_impl` copies mapping keys untouched (`redacted_dict[k] = ...`). Neither `Redactor.redact_run`/`redact_step` nor `TraceStore._prepare_run_for_storage`/`_prepare_step_for_storage` scrubs `run.name`, `run.tags`, or `step.name`.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  import tempfile; from pathlib import Path
  from agent_pdb import TraceStore, AgentSession, StepKind
  with tempfile.TemporaryDirectory() as td:
      db = Path(td) / "t.sqlite"
      with TraceStore(db, redact_secrets=True) as st:
          with AgentSession(name="run-AKIAIOSFODNN7EXAMPLE", tags=["AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"], store=st) as s:
              s.record_step(kind=StepKind.TOOL, name="t", output_data={"ghp_1234567890abcdefghijklmnopqrstuvwxyz": "v"})
      raw = db.read_bytes()
      for needle in (b"AKIAIOSFODNN7EXAMPLE", b"AIzaSyDaGmWKa4JsXZ", b"ghp_1234567890"):
          assert needle not in raw, f"LEAKED {needle!r} into SQLite!"
  '
  ```
  *Observed*: All three secrets survive verbatim in the raw `.sqlite` file.
- **Suggested Fix**:
  1. In `Redactor._redact_impl`, redact string keys via `clean_k = self.redact_text(k) if isinstance(k, str) else k`.
  2. Scrub `step.name`, `run.name`, and `run.tags` in `Redactor.redact_step`/`redact_run` and `TraceStore._prepare_step_for_storage`/`_prepare_run_for_storage`.

#### [HIGH-04] Nested `@trace_tool` / `@trace_llm` calls desynchronize step indices and return wrong mocked outputs during replay
- **Severity**: `HIGH`
- **Category**: `determinism`
- **Evidence**: `src/agent_pdb/recorder.py:475-520`; `src/agent_pdb/replay.py:57-113`
  When `outer_tool` (step 1) calls `inner_tool` (step 2) and the agent subsequently calls `inner_tool` again (step 3), replaying with `from_step=3` mocks `outer_tool` at step 1 without executing its body. Because `inner_tool` (step 2) is skipped, the next call (`inner_tool`, originally step 3) is assigned `step_index=2 < 3`, matches parent step 2's name/kind, and is **silently mocked with step 2's stale output** instead of executing live.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import TraceStore, AgentSession, ReplayEngine, trace_tool
  calls = []
  @trace_tool
  def inner(x): calls.append(("inner", x)); return x + 1
  @trace_tool
  def outer(x): calls.append(("outer", x)); return inner(x) * 2
  def agent(): a = outer(5); return inner(a)
  st = TraceStore(":memory:")
  with AgentSession(store=st) as s: agent()
  calls.clear()
  child = ReplayEngine(st).replay(s.run_id, agent, from_step=3)
  assert calls == [("inner", 12)], f"Expected live call inner(12), got calls={calls}, steps={[(x.step_index, x.name, x.replayed, x.output_data) for x in child.steps]}"
  '
  ```
  *Observed*: `AssertionError: Expected live call inner(12), got calls=[], steps=[(1, 'outer', True, 12), (2, 'inner', True, 6)]`
- **Suggested Fix**: Track active parent step depth / child step count in `AgentSession` (storing e.g. `nested_step_count` in step metadata). When `ReplayContext` mocks a step that originally spanned `k` nested child steps, advance `session._step_counter` by `k` so subsequent sibling steps remain aligned with the parent trace.

#### [HIGH-05] `ReplayEngine` validates and accepts `overrides` for `step_index > fork_from_step`, then silently ignores them
- **Severity**: `HIGH`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/replay.py:57-61,155-161`
  `_load_and_validate()` allows any override in `1..total_steps`, but `ReplayContext.should_mock()` only returns `True` for `step_index < fork_from_step` or `step_index == fork_from_step and step_index in self._overrides`. Passing `from_step=2, overrides={4: ...}` succeeds without error while silently executing the real step 4 and discarding the override.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import TraceStore, AgentSession, ReplayEngine, trace_tool
  @trace_tool
  def t(n): return n
  def agent(): return [t(1), t(2), t(3), t(4)]
  st = TraceStore(":memory:")
  with AgentSession(store=st) as s: agent()
  child = ReplayEngine(st).replay(s.run_id, agent, from_step=2, overrides={4: 999})
  assert child.steps[3].output_data == 999, f"Override silently ignored! Got {child.steps[3].output_data}"
  '
  ```
  *Observed*: `AssertionError: Override silently ignored! Got 4`
- **Suggested Fix**: Either check `step_index in self._overrides` in `ReplayContext.should_mock()` (if future-step overrides are supported), or reject `step_idx > from_step` with a clear `ReplayError` in `_load_and_validate()`.

#### [HIGH-06] Simultaneous `TraceStore` initialization on a brand-new SQLite file races and fails with `database is locked`
- **Severity**: `HIGH`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/store.py:230-275`
  `PRAGMA journal_mode = WAL;` executes **before** `PRAGMA busy_timeout = 5000;`, and `_run_migrations()` uses `self._conn.executescript(_MIGRATION_V1_SQL)` without an explicit `BEGIN IMMEDIATE`/`BEGIN EXCLUSIVE` transaction (contrary to `DESIGN.md:141`). Opening multiple `TraceStore` instances concurrently against a new database file reproducibly raises `TraceStoreError: ... database is locked`.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  import tempfile, threading; from pathlib import Path
  from agent_pdb import TraceStore, RunRecord
  with tempfile.TemporaryDirectory() as td:
      db = Path(td) / "race.sqlite"
      errs = []
      def work(i):
          try:
              with TraceStore(db) as st: st.create_run(RunRecord(run_id=f"r-{i}", name="r"))
          except Exception as e: errs.append((i, str(e)))
      ts = [threading.Thread(target=work, args=(i,)) for i in range(10)]
      for t in ts: t.start()
      for t in ts: t.join()
      assert not errs, f"Migration race errors: {errs}"
  '
  ```
  *Observed*: `AssertionError: Migration race errors: [(1, "Failed to initialize trace database '.../race.sqlite': database is locked")]`
- **Suggested Fix**:
  1. Execute `PRAGMA busy_timeout = 5000;` **before** `PRAGMA journal_mode = WAL;`.
  2. Replace `executescript()` in `_run_migrations()` with individual DDL statements inside an explicit `BEGIN IMMEDIATE` transaction (with a short bounded retry loop on transient `SQLITE_BUSY` during initial WAL switch).

---

### MEDIUM

#### [MEDIUM-01] `DiffEngine` fails to distinguish `bool` vs `int` inside `dict` and `list` containers
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/diff.py:10-20`
  `_values_equal(before, after)` checks `type(a) is type(b)` and then `bool(a == b)`. For `{"flag": True}` vs `{"flag": 1}` or `[True]` vs `[1]`, both operands have the same container type and Python evaluates `True == 1` as `True`, causing `_diff_values` to short-circuit and report `identical=True`.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import RunRecord, StepRecord, StepKind, diff_runs
  ra = RunRecord(run_id="a", name="a", steps=[StepRecord(step_index=1, run_id="a", kind=StepKind.TOOL, name="t", output_data={"flag": True})])
  rb = RunRecord(run_id="b", name="b", steps=[StepRecord(step_index=1, run_id="b", kind=StepKind.TOOL, name="t", output_data={"flag": 1})])
  d = diff_runs(ra, rb)
  assert not d.identical, "Falsely reported True == 1 as identical!"
  '
  ```
  *Observed*: `AssertionError: Falsely reported True == 1 as identical!`
- **Suggested Fix**: Handle `dict` and `list` recursion *before* calling `_values_equal()` in `_diff_values()`, or implement `_values_equal()` recursively for containers.

#### [MEDIUM-02] `TraceStore.find_run_by_prefix()` does not escape SQLite `LIKE` wildcards (`%`, `_`)
- **Severity**: `MEDIUM`
- **Category**: `security`
- **Evidence**: `src/agent_pdb/store.py:777-780`
  `WHERE run_id LIKE ?` with `f"{cleaned}%"` treats `_` and `%` in user-supplied prefixes as wildcards. A prefix like `run_a` matches `runXalpha`, and `%` matches all runs.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import TraceStore, RunRecord
  st = TraceStore(":memory:")
  st.create_run(RunRecord(run_id="run_alpha", name="a"))
  st.create_run(RunRecord(run_id="runXalpha", name="b"))
  found = st.find_run_by_prefix("run_a")
  print(found.run_id)
  '
  ```
  *Observed*: `TraceStoreError: Ambiguous run prefix 'run_a' matches multiple runs: runXalpha, run_alpha`
- **Suggested Fix**: Escape `\`, `%`, and `_` in `cleaned` and execute `WHERE run_id LIKE ? ESCAPE '\'`.

#### [MEDIUM-03] `Redactor` crashes when custom `replacement` contains backslashes
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/redactor.py:177,200,202`
  `pattern.sub(repl, result)` and `custom.sub(self._replacement, result)` interpret backslash sequences in `replacement` as regex backreferences.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import Redactor
  Redactor(replacement=r"[REDACTED\1]").redact_text("Authorization: Bearer abc123")
  '
  ```
  *Observed*: `re.error: invalid group reference 1 at position 10`
- **Suggested Fix**: Escape backslashes in `replacement` (`replacement.replace("\\", r"\\")`) when building substitution templates, or pass a callable `lambda m: ...` to `pattern.sub()`.

#### [MEDIUM-04] Corrupted SQLite row fields (`started_at`, `status`, `kind`) leak raw `ValueError` instead of `TraceStoreError`
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/store.py:353-410,705-747,851-860`
  `_row_to_run()` and `_row_to_step()` call `_parse_iso()`, `RunStatus()`, `StepKind()`, and Pydantic model validation without catching `(ValueError, ValidationError)`, violating `get_run`'s documented `Raises: TraceStoreError` contract.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import TraceStore, TraceStoreError, RunRecord
  st = TraceStore(":memory:")
  st.create_run(RunRecord(run_id="r1", name="x"))
  st._conn.execute("UPDATE runs SET started_at = \"NOT-A-DATE\" WHERE run_id = \"r1\"")
  st._conn.commit()
  try:
      st.get_run("r1")
  except TraceStoreError:
      print("OK")
  '
  ```
  *Observed*: Uncaught `ValueError: Invalid isoformat string: 'NOT-A-DATE'`
- **Suggested Fix**: Wrap row-to-model conversion in `try ... except (ValueError, ValidationError) as exc: raise TraceStoreError(f"Corrupted database row: {exc}") from exc`.

#### [MEDIUM-05] Client wrappers double-record steps if called twice on the same client
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/recorder.py:859-915`
  `wrap_openai_client`, `wrap_anthropic_client`, and `wrap_gemini_client` are not idempotent: calling them twice wraps the already-wrapped method a second time, recording 2 duplicate steps per LLM call (which also corrupts replay alignment).
- **Reproducible Command**:
  ```bash
  uv run python -c '
  from agent_pdb import TraceStore, AgentSession, wrap_openai_client
  class C:
      class _Chat:
          class _Comp:
              def create(self, **kw): return {"choices": []}
          def __init__(self): self.completions = self._Comp()
      def __init__(self): self.chat = self._Chat()
  c = C(); wrap_openai_client(c); wrap_openai_client(c)
  st = TraceStore(":memory:")
  with AgentSession(store=st) as s: c.chat.completions.create(model="gpt-4o")
  assert len(st.get_run(s.run_id).steps) == 1, f"Recorded {len(st.get_run(s.run_id).steps)} steps!"
  '
  ```
  *Observed*: `AssertionError: Recorded 2 steps!`
- **Suggested Fix**: Mark wrapped callables with a sentinel attribute (e.g. `_agent_pdb_traced = True`) and skip re-wrapping if already present.

#### [MEDIUM-06] `DiffEngine` emits ambiguous `FieldChange(before=None, after=None)` for removed/added `None`-valued keys
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/diff.py:31-34`
  Comparing `{"k": None}` against `{}` emits `FieldChange(field="output_data.k", before=None, after=None)`, which is indistinguishable from an unchanged `None` value in downstream CLI/UI diffs.
- **Suggested Fix**: Represent absent keys explicitly (e.g. `"<missing>"` sentinel or an explicit `change_type` attribute on `FieldChange`).

---

### LOW

#### [LOW-01] `DESIGN.md` module and decorator names drift from the implemented SDK
- **Severity**: `LOW`
- **Category**: `docs-mismatch`
- **Evidence**: `DESIGN.md:14,50-53,164,187,255` vs `src/agent_pdb/__init__.py`
  `DESIGN.md` refers to `redaction.py`, `@record_tool`, `@record_llm`, `@record_step`, and `record_run`, while the actual codebase implements `redactor.py`, `config.py`, `@trace_tool`, `@trace_llm`, and `@trace_agent`.
- **Suggested Fix**: Update `DESIGN.md` to reflect the actual module and decorator names.

#### [LOW-02] `TraceStore.list_runs(tag=...)` handles negative `limit`/`offset` via Python slicing and loads steps before pagination
- **Severity**: `LOW`
- **Category**: `performance`
- **Evidence**: `src/agent_pdb/store.py:851-863`
  When `tag` is set, `self.get_steps(run_id)` is executed for every matching run before slicing `runs[offset : offset + limit]`, and `limit=-1` unexpectedly slices off the last element instead of raising or clamping.
- **Suggested Fix**: Validate `limit >= 0` and `offset >= 0`, apply tag filtering and `[offset : offset + limit]` slicing to rows first, and only fetch steps for the returned page.

#### [LOW-03] `TraceStore.append_step()` silently overwrites duplicate `step_index` via `INSERT OR REPLACE`
- **Severity**: `LOW`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/store.py:324,588`
  Calling `append_step()` twice with `step_index=1` silently overwrites the first step instead of raising `TraceStoreError` on `UNIQUE (run_id, step_index)`.
- **Suggested Fix**: Use `INSERT INTO steps` in `append_step()` so duplicate step indices fail fast rather than silently destroying recorded history.

#### [LOW-04] `load_config()` silently ignores unknown top-level keys in `.agent-pdb.toml`
- **Severity**: `LOW`
- **Category**: `dx`
- **Evidence**: `src/agent_pdb/config.py:51-52`
  Top-level keys in `.agent-pdb.toml` are filtered by `key in valid_fields`, silently ignoring typos such as `redact_secret = false` (whereas `[agent_pdb]` tables properly raise `ConfigError`).
- **Suggested Fix**: Strip only known sibling section tables (`check`, `contract`) and validate all remaining top-level keys strictly against `AgentPdbConfig`.


---

# M4 Adversarial Audit (UI, CLI, Reporting, Stepper, GitHub Action)

> **Scope**: `src/agent_pdb/reporting/exporters.py`, `src/agent_pdb/stepper.py`, `src/agent_pdb/web/server.py`, `src/agent_pdb/web/template.py`, `src/agent_pdb/cli.py`, `action.yml`  
> **Summary**: **0 CRITICAL, 2 HIGH, 3 MEDIUM, 2 LOW**

### Static Analysis & Verified Passing Controls (M4)
- `uv run ruff check src` → **PASS** (0 issues across all 16 source files)
- `uv run mypy --strict src` → **PASS** (0 issues across all 16 source files)
- **HTML export XSS**: Tested `<script>alert(1)</script>`, `</script><img src=x onerror=alert(1)>`, `" onmouseover="alert(1)`, and `'><svg/onload=alert(1)>` in `run.name`, `run.tags`, `run.error`, `run.metadata`, `step.name`, `step.input_data`, `step.output_data`, `step.state_snapshot`, `step.error`, `step.error_type`, and `step.metadata` — **zero raw HTML/script injection**, **zero external CDN URLs**.
- **Web UI template & server**: `innerHTML` count = `0`, external URL count = `0`; `127.0.0.1` default bind; `X-Content-Type-Options: nosniff` and `Content-Security-Policy` present on all responses; 404 returned for `/../etc/passwd`, `/%2e%2e/etc/passwd`, `/%252e%252e/etc/passwd`, `/api/runs/..%2f..%2fetc%2fpasswd`, and `/unknown/route`; API boundary redaction scrubs all tested secrets on `/api/runs`, `/api/runs/<id>`, and `/api/diff` even against an unredacted SQLite DB.
- **JUnit XML**: Parses cleanly with `xml.etree.ElementTree.fromstring()` and strips illegal XML 1.0 control characters.
- **`action.yml`**: All `${{ inputs.* }}` are passed through `env:` variables (no direct shell-expression injection).

---

### M4 Findings

#### [M4-HIGH-01] Unescaped Rich markup in CLI and `InteractiveStepper` crashes on any trace containing `[/...]` tags
- **Severity**: `HIGH`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/cli.py:399-408,433-520,610-627,670-685,715-767,1003-1015`; `src/agent_pdb/stepper.py:174,211-217,258-260,280-287`
  Untrusted trace fields (`run.name`, `step.name`, `input_data`, `output_data`, `error`, `tags`) are interpolated directly into Rich `Panel(...)` and `Table.add_row(...)` strings without `rich.markup.escape()`. Any trace containing a closing bracket tag like `[/bold]` or `[/cyan]` crashes `agent-pdb list`, `inspect`, `inspect --full`, `diff`, `check`, `replay --dry-run`, and `InteractiveStepper` with an unhandled `rich.errors.MarkupError`.
- **Reproducible Command**:
  ```bash
  uv run python -c '
  import tempfile; from pathlib import Path
  from typer.testing import CliRunner
  from agent_pdb import TraceStore, RunRecord, StepRecord, StepKind
  from agent_pdb.cli import app
  with tempfile.TemporaryDirectory() as td:
      db = Path(td) / "t.sqlite"
      with TraceStore(db) as st:
          st.create_run(RunRecord(run_id="r1", name="agent [/bold] test", steps=[
              StepRecord(step_index=1, run_id="r1", kind=StepKind.TOOL, name="t", output_data="[/red]")
          ]))
      res = CliRunner().invoke(app, ["--db", str(db), "inspect", "r1", "--full"])
      assert res.exit_code == 0, f"CRASHED: {res.exception!r}"
  '
  ```
  *Observed*: `AssertionError: CRASHED: MarkupError("closing tag '[/bold]' at position 84 doesn't match any open tag")`
- **Suggested Fix**: Escape all user/trace strings with `rich.markup.escape(...)` (or wrap them in `rich.text.Text(value)` / pass `markup=False`) before passing to Rich `Panel`, `Table.add_row`, or `Console.print`.

#### [M4-HIGH-02] CLI `list`, `diff`, `check`, and `replay --dry-run` print unredacted secrets from unredacted DBs or imported JSON traces
- **Severity**: `HIGH`
- **Category**: `security`
- **Evidence**: `src/agent_pdb/cli.py:375-410,609-628,708-724,994-1015`
  When inspecting a database recorded with `redact_secrets=False` or an imported JSON file:
  - `list_cmd` (`cli.py:375-410`) never invokes `redactor` on `run.name`.
  - `diff_cmd` (`cli.py:716-717`) renders `run_a.name` and `run_b.name` from the unredacted records instead of the redacted copies.
  - `replay_cmd --dry-run` (`cli.py:611,626`) prints unredacted `parent_run.name` and `step.name`.
  - `check_cmd` (`cli.py:1007-1013`) prints unredacted `run.name` and `violations_str` to stdout (even though `--junit` and `--markdown-summary` redact them).
- **Reproducible Command**:
  ```bash
  uv run python -c '
  import tempfile; from pathlib import Path
  from typer.testing import CliRunner
  from agent_pdb import TraceStore, RunRecord
  from agent_pdb.cli import app
  sec = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
  with tempfile.TemporaryDirectory() as td:
      db = Path(td) / "t.sqlite"
      with TraceStore(db, redact_secrets=False) as st:
          st.create_run(RunRecord(run_id="r1", name=f"agent {sec}"))
      res = CliRunner().invoke(app, ["--db", str(db), "list"], env={"COLUMNS": "300"})
      assert sec not in res.output, f"SECRET LEAKED in CLI list:\n{res.output}"
  '
  ```
  *Observed*: `AssertionError: SECRET LEAKED in CLI list` (same for `diff`, `check`, and `replay --dry-run`).
- **Suggested Fix**: Apply `redactor.redact_run()` / `redactor.redact_text()` to all run/step fields and violation messages before printing in `list_cmd`, `diff_cmd`, `replay_cmd`, and `check_cmd`.

#### [M4-MEDIUM-01] `replay --dry-run` does not validate `--override-output` step bounds
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/cli.py:609-628`
  `agent-pdb replay <id> --from-step 1 --override-output 99=123 --dry-run` exits `0` and silently ignores out-of-range override step `99`, whereas non-dry-run replay fails with `ReplayError`.
- **Suggested Fix**: Validate all keys in `overrides` against `1..total_steps` (and `<= from_step` if disallowed) before the `if dry_run:` block.

#### [M4-MEDIUM-02] `InteractiveStepper._diff_state_dicts()` fails to distinguish `bool` vs `int` inside nested dicts
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/stepper.py:50-55`
  `if type(lv) is type(rv) and lv == rv: continue` treats `{"flag": True}` and `{"flag": 1}` as equal (both `dict`, Python `True == 1`), falsely reporting `State unchanged`.
- **Suggested Fix**: Recurse into `isinstance(lv, dict) and isinstance(rv, dict)` *before* the equality short-circuit.

#### [M4-MEDIUM-03] `TraceWebServer` crashes on IPv6 loopback `::1` despite `is_loopback_host("::1")` returning `True`
- **Severity**: `MEDIUM`
- **Category**: `correctness`
- **Evidence**: `src/agent_pdb/web/server.py:37-45,70-85,244-271`
  `TraceWebServer` inherits `ThreadingHTTPServer`'s IPv4-only `address_family = socket.AF_INET`, so `create_server(store, host="::1", port=0)` raises `socket.gaierror: [Errno -9] Address family for hostname not supported`.
- **Suggested Fix**: In `TraceWebServer.__init__`, check if `server_address[0]` is an IPv6 address and set `self.address_family = socket.AF_INET6` before calling `super().__init__()`.

#### [M4-LOW-01] `agent-pdb export --output <dir>` crashes with unhandled `IsADirectoryError`
- **Severity**: `LOW`
- **Category**: `dx`
- **Evidence**: `src/agent_pdb/cli.py:843-847,1017-1028`
  Passing an existing directory to `--output`, `--junit`, or `--markdown-summary` raises an uncaught `IsADirectoryError`.
- **Suggested Fix**: Catch `OSError` on output writes, print a clear error to `_err_console`, and `raise typer.Exit(1)`.

#### [M4-LOW-02] `action.yml` uses `echo "$tool" | xargs` for whitespace trimming
- **Severity**: `LOW`
- **Category**: `security`
- **Evidence**: `action.yml:131,140`
  `xargs` parses quotes and backslashes (failing on unmatched quotes) and `echo` interprets leading `-n`/`-e` flags.
- **Suggested Fix**: Trim whitespace with pure bash parameter expansion instead of `echo ... | xargs`.


---

# M6 Hardening & Final Audit Gate (Re-Verification)

> **Auditor**: `loophole-auditor`  
> **Status**: **PASSED** — **0 CRITICAL, 0 HIGH, 0 MEDIUM, 1 LOW** open (22 of 23 findings resolved and verified via live probes & regression tests)

## Final Scorecard (Post-Remediation)

| Dimension | M1–M3 Initial | M6 Final | Verification Summary |
| --- | --- | --- | --- |
| **Correctness** | 80 / 100 | **97 / 100** | 112/112 tests pass (`91.64%` coverage), `mypy --strict src tests` (0 errors across 29 files), `ruff check .` & `ruff format --check .` (0 errors across 50 files). All M1–M4 correctness bugs fixed and regression-tested. |
| **Security** | 74 / 100 | **98 / 100** | Defense-in-depth redaction verified across SQLite raw bytes, CLI terminal output, JSON/HTML/JUnit/Markdown exports, and Web UI API. Zero stored XSS, zero `innerHTML`, zero external CDNs, strict 404 traversal defense, escaped `LIKE` wildcards, `127.0.0.1` loopback default + CSP + `nosniff`. |
| **Replay Determinism** | 82 / 100 | **96 / 100** | Flat & nested `@trace_tool`/`@trace_llm` replay verified deterministic with zero side effects on steps `1..N-1`; `overrides` honored cleanly including `step > fork_from_step`; sync & async `areplay()` verified. |
| **Performance** | 88 / 100 | **95 / 100** | WAL mode + `busy_timeout=5000` before WAL switch + atomic `BEGIN IMMEDIATE` migrations; 12-thread new-DB init race fixed; 10-thread concurrent writes & ~740KB unicode payloads verified with 0 errors; tag pagination defers `get_steps`. |
| **Developer Experience** | 86 / 100 | **96 / 100** | All 9 CLI commands, scripted `InteractiveStepper`, offline Web UI, and all 3 examples pass E2E in a clean temp directory. Rich markup injection fixed, `OSError` export paths handled cleanly, top-level TOML typos fail loudly. |
| **Documentation** | 80 / 100 | **94 / 100** | Thorough docstrings, verified `README.md` & `docs/` site (`mkdocs build --strict` clean), real measured benchmarks. Only remaining item is `LOW-01` (minor legacy naming in `DESIGN.md`). |
| **Overall Score** | **82 / 100** | **96 / 100** | **Gate Passed (>= 90/100, 0 CRITICAL, 0 HIGH)** |

## M6 Full Verification Results

- `uv run pytest -x --cov=agent_pdb --cov-report=term-missing --cov-fail-under=90` → **PASS** (`112 passed in 9.42s`, `91.64%` total coverage)
- `uv run mypy --strict src tests` → **PASS** (`Success: no issues found in 29 source files`)
- `uv run ruff check .` → **PASS** (`All checks passed!`)
- `uv run ruff format --check .` → **PASS** (`50 files already formatted`)
- **Examples E2E (clean temp dir)**: `examples/support_agent.py` (buggy + `--fixed`), `examples/research_agent.py`, `examples/ci_budget_check.py` → **ALL PASS (exit 0)**
- **All 9 CLI Commands E2E (clean temp dir)**: `init`, `list` (empty & populated), `inspect --full`, `step` (scripted stdin), `replay --from-step 2 --script ...`, `diff`, `export` (`json`, `html`, `junit`), `check` (pass & fail exit codes), `ui` (HTTP `/api/health` + `/api/runs/<id>` smoke test) → **ALL PASS**
- **Stress Test (clean temp dir)**: Non-JSON-serializable args (`set`, `bytes`, custom object with raising `__repr__`, circular ref), ~740KB unicode/emoji + `<script>` XSS payload, mid-run exception with embedded URL credential, and 10 concurrent `AgentSession` threads writing to SQLite → **PASS (0 errors, 0 leaks, 0 XSS)**

## Finding Resolution Matrix

| ID | Severity | Status | Verified In |
| --- | --- | --- | --- |
| HIGH-01 | HIGH | **RESOLVED** | M6 probe + `tests/test_redactor.py` |
| HIGH-02 | HIGH | **RESOLVED** | M6 probe + `tests/test_redactor.py` |
| HIGH-03 | HIGH | **RESOLVED** | M6 probe + `tests/test_redactor.py`, `tests/test_store.py` |
| HIGH-04 | HIGH | **RESOLVED** | M6 probe + `tests/test_replay.py` |
| HIGH-05 | HIGH | **RESOLVED** | M6 probe + `tests/test_replay.py` |
| HIGH-06 | HIGH | **RESOLVED** | M6 probe (12-thread new-DB init) + `tests/test_store.py` |
| MEDIUM-01 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_diff.py` |
| MEDIUM-02 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_store.py` |
| MEDIUM-03 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_redactor.py` |
| MEDIUM-04 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_store.py` |
| MEDIUM-05 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_recorder.py` |
| MEDIUM-06 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_diff.py` |
| LOW-01 | LOW | **OPEN (doc-only)** | Minor legacy names in `DESIGN.md` (`redaction.py`, `@record_*`); does not affect runtime or user docs (`README.md` / `docs/`). |
| LOW-02 | LOW | **RESOLVED** | `store.py` validates non-negative `limit`/`offset` & defers `get_steps` |
| LOW-03 | LOW | **RESOLVED** | M6 probe (`append_step` duplicate `step_index` raises `TraceStoreError`) |
| LOW-04 | LOW | **RESOLVED** | M6 probe (`load_config` rejects unknown top-level keys) |
| M4-HIGH-01 | HIGH | **RESOLVED** | M6 probe + `tests/test_cli.py`, `tests/test_stepper.py` |
| M4-HIGH-02 | HIGH | **RESOLVED** | M6 probe + `tests/test_cli.py` |
| M4-MEDIUM-01 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_cli.py` |
| M4-MEDIUM-02 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_stepper.py` |
| M4-MEDIUM-03 | MEDIUM | **RESOLVED** | M6 probe + `tests/test_web.py` |
| M4-LOW-01 | LOW | **RESOLVED** | M6 probe + `tests/test_cli.py` |
| M4-LOW-02 | LOW | **RESOLVED** | `action.yml` pure-bash whitespace trimming verified |
