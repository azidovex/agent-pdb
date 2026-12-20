# Time-Travel Replay & Diff

Time-travel replay lets you fork any recorded run at step `N` (`from_step >= 1`), mock steps `1..N-1` from SQLite without executing their real bodies, and resume live execution from step `N` onward.

## How Replay Works

```mermaid
flowchart LR
  P["Parent Run (failed at step 3)"] --> S1["Step 1: lookup_order (MOCKED)"]
  S1 --> S2["Step 2: classify_ticket (MOCKED)"]
  S2 --> S3["Step 3: calculate_refund (LIVE)"]
  S3 --> S4["Step 4: draft_reply (LIVE)"]
  S4 --> C["Child Run (status=replayed, parent_run_id=P, fork_from_step=3)"]
```

- **Zero side effects on steps `1..N-1`**: Decorated `@trace_tool` and `@trace_llm` functions return their recorded outputs directly and are saved with `replayed=True`.
- **Strict prefix validation**: By default (`strict_match=True`), `ReplayContext` verifies that each mocked step matches the parent run's `kind` and `name`, raising `ReplayError` on divergence. Pass `--no-strict` (CLI) or `strict_match=False` (Python) to relax this check.
- **Linked lineage**: The forked run is persisted with `parent_run_id` and `fork_from_step=N` so you can always trace and diff parent/child runs.

## Replay from the CLI

Preview what will be mocked vs. executed live with `--dry-run`:

```bash
agent-pdb replay <run-id> --from-step 3 --dry-run
```

Execute a replay against a Python script or importable module:

```bash
# Using a file path
agent-pdb replay <run-id> --from-step 3 \
  --script examples/support_agent.py:run_fixed_agent

# Using an importable module path
agent-pdb replay <run-id> --from-step 3 \
  --target my_pkg.agent:run_agent
```

### Injecting Output Overrides (`--override-output`)

Test "what-if" scenarios by overriding any recorded step output with JSON:

```bash
agent-pdb replay <run-id> --from-step 3 \
  --script examples/support_agent.py:run_fixed_agent \
  --override-output '1={"order_id":"ORD-8821","customer_tier":"gold","item":"Keyboard","subtotal_usd":120.0,"promo_discount_usd":0.0,"days_since_purchase":5}'
```

## Replay from Python

```python
from agent_pdb import ReplayEngine, TraceStore

with TraceStore(".agent_pdb/traces.sqlite") as store:
    engine = ReplayEngine(store)
    child_run = engine.replay(
        parent_run_id,
        run_fixed_agent,
        from_step=3,
        overrides={1: {"order_id": "ORD-8821", "subtotal_usd": 120.0}},
    )
    print(child_run.run_id, child_run.status)
```

For `async def` agent functions, use `await engine.areplay(...)`.

## Diffing Two Runs

Compare any two runs (parent vs. child, or two independent executions):

```bash
agent-pdb diff <run-a> <run-b>
```

Or in Python:

```python
from agent_pdb import TraceStore, diff_runs

with TraceStore(".agent_pdb/traces.sqlite") as store:
    run_a = store.find_run_by_prefix(id_a, include_steps=True)
    run_b = store.find_run_by_prefix(id_b, include_steps=True)

diff = diff_runs(run_a, run_b)
print("Identical:", diff.identical)
print("First diverging step:", diff.first_diverging_step)
print("Token delta:", diff.token_delta)
print("Cost delta (USD):", diff.cost_delta_usd)
print("Duration delta (ms):", diff.duration_delta_ms)
```
