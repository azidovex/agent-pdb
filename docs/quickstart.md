# Quickstart

Get up and running with `agent-pdb` in under two minutes — no API keys required.

## 1. Install

Requires Python 3.11+.

=== "uv"

    ```bash
    uv add agent-pdb
    ```

=== "pip"

    ```bash
    pip install agent-pdb
    ```

Verify the CLI is installed:

```bash
agent-pdb --version
```

## 2. Scaffold a Starter Project

Run `agent-pdb init` in any directory to generate `.agent-pdb.toml` and a runnable `sample_agent.py`:

```bash
agent-pdb init
python sample_agent.py
agent-pdb list
```

## 3. Record, Replay, and Diff a Failing Agent

This repository includes a multi-step customer-support agent (`examples/support_agent.py`) with a deliberate refund calculation bug at step 3.

### Record the failing run

```bash
uv run python examples/support_agent.py
```

This records a `failed` run in `.agent_pdb/traces.sqlite` and prints its run ID (for example `6fc93ef741`).

### Inspect the timeline

```bash
agent-pdb inspect 6fc93ef741
```

You can also step through it interactively with the `pdb`-style terminal debugger:

```bash
agent-pdb step 6fc93ef741
```

### Time-travel replay from step 3 with the fix

Replay the failed run starting at step 3 using the fixed implementation. Steps 1 (`lookup_order`) and 2 (`classify_ticket`) are **mocked from the recorded trace** with zero re-execution; live execution resumes at step 3:

```bash
agent-pdb replay 6fc93ef741 --from-step 3 \
  --script examples/support_agent.py:run_fixed_agent
```

### Diff the failed run vs. the replayed fix

```bash
agent-pdb diff 6fc93ef741 <new-run-id>
```

`agent-pdb diff` highlights `First diverging step: #3`, prints the field-level before/after diff for `output_data`, `error`, and `error_type`, and reports token, cost, and latency deltas.

### Explore in the offline Web UI

```bash
agent-pdb ui
```

Opens a self-contained timeline and diff inspector at `http://127.0.0.1:8765/`.
