# CI Regression Gate

Prevent silent agent regressions (infinite tool loops, token/cost blowups, latency spikes, or unauthorized tool calls) by enforcing a `CheckContract` in CI.

## Defining a Contract

Add a `[check]` section to `.agent-pdb.toml` (or pass a standalone TOML/JSON contract file via `--contract`):

```toml
[check]
max_steps = 15
max_duration_ms = 30000.0
max_tokens = 10000
max_cost_usd = 0.25
required_tools = ["lookup_order"]
forbidden_tools = ["delete_production_db"]
allowed_statuses = ["completed", "replayed"]
```

## Running `agent-pdb check` Locally

`agent-pdb check` accepts a run ID/prefix, a SQLite database file, a JSON trace file, or a directory of exported JSON traces:

```bash
agent-pdb check .agent_pdb/traces.sqlite \
  --max-steps 10 \
  --max-tokens 5000 \
  --max-cost-usd 0.05 \
  --required-tool lookup_order \
  --forbidden-tool delete_production_db \
  --junit reports/agent-junit.xml \
  --markdown-summary reports/agent-summary.md
```

- Exits **`0`** if every run satisfies the contract.
- Exits **`1`** if any run violates any rule.

See `examples/ci_budget_check.py` for a runnable Python demonstration using `CheckContract` and `check_run()`.

## GitHub Actions Integration

`agent-pdb` ships with a reusable composite GitHub Action (`action.yml`) that runs `agent-pdb check`, appends a Markdown summary table to `$GITHUB_STEP_SUMMARY`, outputs JUnit XML, and optionally comments on pull requests:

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

      - name: Run agent evaluation suite
        run: uv run python examples/support_agent.py --fixed

      - name: Enforce agent-pdb contract
        uses: azidovex/agent-pdb@main
        with:
          trace-path: ".agent_pdb/traces.sqlite"
          max-steps: "10"
          max-tokens: "2000"
          max-cost-usd: "0.05"
          required-tools: "lookup_order,calculate_refund"
          forbidden-tools: "delete_production_db"
          junit-path: "agent-pdb-junit.xml"
          markdown-summary-path: "agent-pdb-summary.md"
          write-step-summary: "true"
          comment-pr: "true"
```
