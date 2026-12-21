# Security & Redaction

`agent-pdb` is engineered with a defense-in-depth local security model.

## Three-Boundary Secret Redaction

Secrets are scrubbed automatically by `Redactor` across three boundaries:

1. **Pre-persistence (`TraceStore`)**: Enabled by default (`redact_secrets=True`). Every run name, tag, metadata dict, step name, input, output, state snapshot, and error message is redacted before hitting SQLite.
2. **Pre-export (`reporting/exporters.py`)**: `export_json`, `export_html`, and `export_junit` always re-redact payloads before writing output.
3. **Pre-render (`cli.py`, `stepper.py`, `web/server.py`)**: Terminal inspection and Web UI API responses re-redact traces before display.

### Built-in Redaction Coverage

`Redactor` recursively scrubs (without mutating caller objects) across nested dicts, lists, tuples, strings, and dict keys:

- OpenAI keys (`sk-...`, `sk-proj-...`)
- Anthropic keys (`sk-ant-...`)
- GitHub tokens (`ghp_...`, `gho_...`, `github_pat_...`)
- AWS access keys & secret keys (`AKIA...`, `aws_secret_access_key`)
- Google / Gemini API keys (`AIza...`)
- Slack & Stripe tokens
- `Bearer` / `Basic` authorization headers, JWTs, and PEM private key blocks
- Credential URLs (`https://user:pass@host`, `postgres://user:pass@host`, etc.)
- Generic sensitive key-value pairs (`password`, `secret`, `token`, `api_key`) in dicts, text, and JSON-encoded strings
- Custom user-defined regexes via `extra_redaction_patterns` (or legacy `custom_redaction_patterns`) in `pyproject.toml`, `agent-pdb.toml`, or `.agent-pdb.toml`, or via `--redact-pattern` on the CLI

### Custom Redaction Patterns

Configure project-wide regex patterns in `pyproject.toml`:

```toml
[tool.agent-pdb]
extra_redaction_patterns = [
    "INTERNAL_TOKEN_[A-Z0-9]{16}",
    "\b\d{3}-\d{2}-\d{4}\b",
]
```

Or in `agent-pdb.toml` / `.agent-pdb.toml`:

```toml
[agent-pdb]
extra_redaction_patterns = ["INTERNAL_TOKEN_[A-Z0-9]{16}"]
```

Patterns are validated when configuration is loaded so invalid regular expressions fail fast with a clear `ConfigError`. You can also pass one-off patterns on the CLI with `--redact-pattern` (repeatable) or construct a `Redactor` programmatically:

```python
from agent_pdb import AgentPdbConfig, Redactor

cfg = AgentPdbConfig(extra_redaction_patterns=[r"INTERNAL_TOKEN_[A-Z0-9]{16}"])
redactor = Redactor.from_config(cfg)
clean = redactor.redact_value({"auth": "Bearer sk-proj-secret1234567890"})
```

## Offline Web UI & HTML Export Hardening

- **Localhost-only by default**: `agent-pdb ui` binds to `127.0.0.1` and prints an explicit warning if configured with a non-loopback host.
- **Zero external CDNs**: Both the Web UI and `export_html` are 100% self-contained with zero external network requests.
- **Strict XSS defense**:
  - `export_html` escapes all trace content with `html.escape(..., quote=True)`.
  - The Web UI renders trace strings strictly via `textContent` (zero `innerHTML` with untrusted trace data) and sends `Content-Security-Policy` and `X-Content-Type-Options: nosniff` headers.
- **Path traversal protection**: The HTTP server enforces a strict route allowlist (`/`, `/api/health`, `/api/runs`, `/api/runs/<run_id>`, `/api/diff`) and never reads arbitrary filesystem paths.

For vulnerability disclosure instructions, see `SECURITY.md`.
