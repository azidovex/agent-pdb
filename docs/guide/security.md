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
- Custom user-defined regexes via `custom_redaction_patterns` in `.agent-pdb.toml`

```python
from agent_pdb import Redactor

redactor = Redactor(custom_patterns=[r"INTERNAL_TOKEN_[A-Z0-9]{16}"])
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
