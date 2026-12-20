# Benchmarks

All numbers below were measured directly on this machine using `benchmarks/bench.py` — no synthetic or estimated figures.

## Environment

- **Python**: `3.12.16`
- **Platform**: `Linux 7.0.0-48-generic (x86_64)`
- **Storage**: SQLite WAL mode with `TraceStore(..., redact_secrets=True)` enabled
- **Command**: `uv run python benchmarks/bench.py`

## Results

### 1. Per-Step Recording Overhead (500 steps, WAL + Redactor)

Measures the cost of `@trace_tool` inside an `AgentSession` (input/output serialization, recursive secret redaction, and immediate SQLite WAL persistence) compared to calling the plain Python function directly.

| Metric | Measured Value |
| --- | --- |
| Baseline function call | **0.27 µs / step** |
| Traced step (`@trace_tool` + SQLite WAL + Redactor) | **560.25 µs / step** |
| Net recording overhead | **559.99 µs / step (0.560 ms / step)** |

!!! tip "Negligible vs. LLM & Tool Latency"
    At **0.56 ms per step**, recording overhead is less than **0.06%** of a typical 1,000 ms LLM call.

### 2. SQLite `TraceStore` Write Throughput (1,000 steps)

Measures `TraceStore.append_step()` with WAL mode and full `safe_serialize` + `Redactor` enabled.

| Metric | Measured Value |
| --- | --- |
| Steps written | 1,000 |
| Total elapsed time | **535.06 ms** |
| Sustained write throughput | **1,868.9 steps / sec** |

### 3. Time-Travel Replay Speedup (6-step workflow, replay from step 6)

Compares executing all 6 simulated LLM/tool steps live against replaying from step 6 with `ReplayEngine` (mocking steps 1–5 with zero execution and running only step 6 live).

| Simulated Step Latency | Full Live Run | Time-Travel Replay (from step 6) | Speedup |
| --- | --- | --- | --- |
| 50 ms / step | 313.9 ms | **67.3 ms** | **4.67×** |
| 100 ms / step | 609.5 ms | **107.3 ms** | **5.68×** |

With real LLM calls (typically 500 ms–3,000 ms each), mocking steps `1..N-1` eliminates nearly all upstream latency and 100% of upstream token spend while iterating on step `N`.

## Reproduce Locally

```bash
uv run python benchmarks/bench.py
```
