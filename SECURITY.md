# Security Policy

## Supported Versions

Security fixes are applied to the latest minor release line:

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1.0 | :x:                |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Instead, report vulnerabilities privately using **GitHub Security Advisories**:

1. Navigate to <https://github.com/azidovex/agent-pdb/security/advisories/new>.
2. Provide a clear description of the vulnerability, steps to reproduce, potential impact, and any suggested mitigation.

### What to Expect

- **Acknowledgement**: Within 3 business days of receiving your report.
- **Triage & Updates**: We will keep you informed as we investigate and develop a fix.
- **Coordinated Disclosure**: Once a patch is ready, we will coordinate a release and credit reporters who wish to be acknowledged.

## Security Model & Best Practices

`agent-pdb` is designed as a **local-first** debugging tool for AI agent runs:

### Secret Redaction

- Recorded traces may contain prompts, tool arguments, tool outputs, and HTTP headers.
- `agent-pdb` redacts common secret patterns (API keys, bearer tokens, authorization headers, and sensitive environment variables) before writing traces to SQLite or exporting files.
- Redaction is defense-in-depth and cannot guarantee detection of every custom or domain-specific secret. Always review exported traces before sharing them outside your trusted environment, and avoid committing `.agent_pdb/` or `*.sqlite` files to version control.

### Localhost-Only Web UI

- The built-in trace inspector Web UI binds strictly to `127.0.0.1` (localhost) by default and is intended for single-user local development.
- The Web UI does not implement multi-user authentication or TLS termination. Do **not** expose the `agent-pdb` server directly to untrusted networks or the public internet.
- If you bind to a non-loopback interface, place it behind an authenticated reverse proxy with TLS.

### Local Storage & Replay Safety

- Traces are stored locally in SQLite without any telemetry or cloud upload.
- Time-travel replay can re-execute LLM calls or tool functions depending on replay mode. Use mocked/cached tool outputs when replaying traces that touch external or destructive side effects.
