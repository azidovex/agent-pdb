# CLI, Stepper & Web UI

`agent-pdb` ships with 9 Rich CLI commands, an interactive `pdb`-style terminal debugger, and a 100% offline localhost Web UI.

## Global Options

All subcommands accept shared root options before the subcommand name:

```bash
agent-pdb --db path/to/traces.sqlite list
agent-pdb --trace-dir ./custom_traces list
agent-pdb --config ./custom.toml inspect <run-id>
agent-pdb --version
```

## CLI Commands

| Command | Purpose |
| --- | --- |
| `agent-pdb init [--dir DIR] [--force]` | Scaffold `.agent-pdb.toml` and a runnable `sample_agent.py` |
| `agent-pdb list [--limit N] [--status S] [--name N] [--tag T]` | List recorded runs with status, steps, duration, tokens, cost, and fork lineage |
| `agent-pdb inspect <run-id> [--full]` | Render a run summary and step timeline (`--full` prints full JSON payloads) |
| `agent-pdb step <run-id>` | Launch the interactive `pdb`-style terminal stepper |
| `agent-pdb replay <run-id> --from-step N [--script / --target] [--override-output STEP=JSON] [--dry-run] [--no-strict]` | Deterministic time-travel replay from step `N` |
| `agent-pdb diff <run-a> <run-b>` | Highlight the first diverging step, field changes, and resource deltas |
| `agent-pdb ui [--port 8765] [--host 127.0.0.1] [--no-browser]` | Launch the offline localhost Web UI |
| `agent-pdb export <run-id> --format json\|html\|junit [--output PATH]` | Export a redacted portable report |
| `agent-pdb check <target> [--contract PATH] [--max-steps N] [--max-duration-ms F] [--max-tokens N] [--max-cost-usd F] [--required-tool NAME] [--forbidden-tool NAME] [--junit PATH] [--markdown-summary PATH]` | Validate runs against a behavioral/budget contract (exits `0` on pass, `1` on violation) |

## Interactive Stepper (`agent-pdb step`)

Inside `agent-pdb step <run-id>`, use familiar debugger commands:

| Command | Action |
| --- | --- |
| `n` | Move to the next step |
| `p` / `prev` / `back` | Move to the previous step |
| `g <n>` | Jump directly to 1-based step `n` |
| `b` / `break` | List active conditional breakpoints |
| `b error` | Break on any error step |
| `b tool <name>` | Break on any tool step matching `<name>` |
| `b tokens><N>` | Break on any step whose total tokens exceed `<N>` |
| `c` / `continue` | Advance to the next step matching an active breakpoint |
| `clear [id]` | Remove all breakpoints (or remove one by id) |
| `i` | Inspect full input, output, state snapshot, error, and metadata |
| `d` | Show state snapshot diff compared to the previous step |
| `l` | List all steps with the current pointer `>` |
| `f` | Show the exact `agent-pdb replay` fork command for the current step |
| `h` / `?` | Show help |
| `q` | Quit the stepper |

## Offline Local Web UI (`agent-pdb ui`)

Launch the local inspector:

```bash
agent-pdb ui --port 8765
```

- Binds strictly to `127.0.0.1` by default (prints a warning if bound to a non-loopback host).
- Zero external CDN dependencies — all CSS and JavaScript are self-contained and work offline.
- Provides a run list sidebar, color-coded step timeline (`llm`, `tool`, `state`, `error`, `replayed`), proportional latency bars, live search/filter, JSON payload inspector, and side-by-side run diff viewer.
