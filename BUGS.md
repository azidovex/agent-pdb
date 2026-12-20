# `agent-pdb` Bug & Defect Ledger (M1–M6)

> **Maintainer**: `loophole-auditor`  
> **Summary**: **0 open code/security bugs** (**22 resolved & verified**, 1 minor `LOW` doc-only note in `DESIGN.md`)  
> **Test Gate**: `112 passed`, `91.64%` branch+line coverage, `mypy --strict` 0 errors, `ruff check` & `ruff format --check` 0 errors.

---

## Open Bugs

*None — 0 open CRITICAL, 0 open HIGH, 0 open MEDIUM, and 0 open code LOW bugs.*

*(Note: `LOW-01` in `LOOPHOLES.md` records minor naming drift in `DESIGN.md` — `redaction.py`/`@record_*` vs implemented `redactor.py`/`@trace_*`. User-facing documentation in `README.md` and `docs/` matches the implementation 100%.)*

---

## Resolved Bugs (M1–M6)

| Bug ID | Severity | Module | Summary | Resolution | Regression Test |
| --- | --- | --- | --- | --- | --- |
| `BUG-01` (`HIGH-01`) | HIGH | `redactor.py` | HTTP/HTTPS/FTP/SMTP URL credentials (`https://user:pass@host`) leaked into SQLite. | Broadened URI credential regex to match any `scheme://user:pass@` URI. | `tests/test_redactor.py` |
| `BUG-02` (`HIGH-02`) | HIGH | `redactor.py` | JSON-encoded secrets inside string payloads (`'{"api_key": "..."}'`) bypassed generic `key: value` regex due to closing quote before `:`. | Allowed optional quotes before `[:=]` in generic credential regex. | `tests/test_redactor.py` |
| `BUG-03` (`HIGH-03`) | HIGH | `redactor.py`, `store.py` | Secrets in dict keys, `run.name`, `run.tags`, and `step.name` persisted unredacted to SQLite. | Redacted string dict keys in `Redactor._redact_impl` and scrubbed `name`/`tags` in `redact_run`, `redact_step`, and `TraceStore` pre-persistence. | `tests/test_redactor.py`, `tests/test_store.py` |
| `BUG-04` (`HIGH-04`) | HIGH | `recorder.py`, `replay.py` | Nested `@trace_tool`/`@trace_llm` calls desynchronized step indices during replay, silently mocking sibling live steps with stale outputs. | Tracked `nested_step_count` on parent steps and advanced/replayed nested child steps during mocked replay. | `tests/test_replay.py` |
| `BUG-05` (`HIGH-05`) | HIGH | `replay.py` | `overrides` for `step_index > fork_from_step` passed validation and were silently ignored. | Updated `ReplayContext.should_mock()` to honor overrides at any validated step index. | `tests/test_replay.py` |
| `BUG-06` (`HIGH-06`) | HIGH | `store.py` | Concurrent `TraceStore` initialization on a brand-new SQLite DB raced and failed with `database is locked`. | Set `PRAGMA busy_timeout = 5000` before `PRAGMA journal_mode = WAL`, added bounded retry, and wrapped migrations in `BEGIN IMMEDIATE`. | `tests/test_store.py` |
| `BUG-07` (`M4-HIGH-01`) | HIGH | `cli.py`, `stepper.py` | Unescaped Rich markup (`[/bold]`, `[/cyan]`, `[/red]`) in trace data crashed CLI commands and `InteractiveStepper` with unhandled `MarkupError`. | Escaped all untrusted trace fields via `rich.markup.escape(...)`, `Text(...)`, or `markup=False`. | `tests/test_cli.py`, `tests/test_stepper.py` |
| `BUG-08` (`M4-HIGH-02`) | HIGH | `cli.py` | CLI `list`, `diff`, `check`, and `replay --dry-run` printed unredacted secrets when reading unredacted DBs or external JSON traces. | Applied `Redactor` before terminal rendering in all CLI commands. | `tests/test_cli.py` |
| `BUG-09` (`MEDIUM-01`) | MEDIUM | `diff.py` | `diff_runs` falsely reported `{"flag": True}` vs `{"flag": 1}` and `[True]` vs `[1]` as identical due to Python container `==` short-circuit. | Recursed into `dict`/`list` containers before scalar equality check. | `tests/test_diff.py` |
| `BUG-10` (`MEDIUM-02`) | MEDIUM | `store.py` | `find_run_by_prefix()` did not escape SQLite `LIKE` wildcards (`%`, `_`). | Escaped `\`, `%`, `_` with `ESCAPE '\'`. | `tests/test_store.py` |
| `BUG-11` (`MEDIUM-03`) | MEDIUM | `redactor.py` | Custom `Redactor(replacement=...)` containing backslashes (`\1`) crashed `re.sub`. | Escaped backslashes in built-in templates and used lambda replacement for custom regexes. | `tests/test_redactor.py` |
| `BUG-12` (`MEDIUM-04`) | MEDIUM | `store.py` | Corrupted SQLite row values (`started_at`, `status`, `kind`) leaked raw `ValueError`/`ValidationError` instead of `TraceStoreError`. | Wrapped row deserialization in `TraceStoreError`. | `tests/test_store.py` |
| `BUG-13` (`MEDIUM-05`) | MEDIUM | `recorder.py` | Calling `wrap_openai_client`/`wrap_anthropic_client`/`wrap_gemini_client` twice double-recorded every LLM call. | Added `_agent_pdb_traced` idempotency sentinel on wrapped callables. | `tests/test_recorder.py` |
| `BUG-14` (`MEDIUM-06`) | MEDIUM | `diff.py` | Added/removed `None`-valued keys produced ambiguous `FieldChange(before=None, after=None)`. | Introduced `MISSING_SENTINEL` (`"<missing>"`) for absent keys/elements. | `tests/test_diff.py` |
| `BUG-15` (`M4-MEDIUM-01`) | MEDIUM | `cli.py` | `replay --dry-run` accepted out-of-range `--override-output` step indices without error. | Validated override step bounds against `1..total_steps` before dry-run rendering. | `tests/test_cli.py` |
| `BUG-16` (`M4-MEDIUM-02`) | MEDIUM | `stepper.py` | `InteractiveStepper._diff_state_dicts()` missed nested `{"flag": True}` vs `{"flag": 1}` changes. | Added recursive strict-type comparison before short-circuiting. | `tests/test_stepper.py` |
| `BUG-17` (`M4-MEDIUM-03`) | MEDIUM | `web/server.py` | `TraceWebServer` crashed with `socket.gaierror` on IPv6 loopback `::1` despite `is_loopback_host("::1") == True`. | Configured `address_family = socket.AF_INET6` for IPv6 hosts and bracketed IPv6 URLs. | `tests/test_web.py` |
| `BUG-18` (`LOW-02`) | LOW | `store.py` | `list_runs(tag=...)` accepted negative `limit`/`offset` and loaded steps before slicing. | Validated non-negative bounds and deferred `get_steps()` until after pagination. | `tests/test_store.py` |
| `BUG-19` (`LOW-03`) | LOW | `store.py` | `append_step()` used `INSERT OR REPLACE`, silently overwriting duplicate `step_index`. | Switched `append_step()` to strict `INSERT` raising `TraceStoreError` on duplicates. | `tests/test_store.py` |
| `BUG-20` (`LOW-04`) | LOW | `config.py` | `load_config()` silently ignored unknown top-level keys in `.agent-pdb.toml`. | Stripped only known sibling section tables (`check`, `contract`) and validated remaining keys strictly. | `tests/test_config.py` |
| `BUG-21` (`M4-LOW-01`) | LOW | `cli.py` | `export --output <dir>` (and `--junit`/`--markdown-summary`) crashed with unhandled `IsADirectoryError`. | Caught `OSError` on file writes with clean error output and exit code `1`. | `tests/test_cli.py` |
| `BUG-22` (`M4-LOW-02`) | LOW | `action.yml` | Used `echo "$tool" | xargs` for whitespace trimming (vulnerable to unmatched quotes / echo flags). | Replaced with pure bash parameter-expansion trimming. | Verified in `action.yml` |
