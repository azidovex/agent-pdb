"""Reproducible local performance benchmarks for agent-pdb.

Measures real numbers on the current machine:
  1. Recording overhead per step (baseline vs @trace_tool + SQLite WAL + Redactor)
  2. SQLite TraceStore write throughput (steps/sec)
  3. Time-travel ReplayEngine speedup vs live execution (simulated 50ms & 100ms steps)

Run:
    uv run python benchmarks/bench.py
"""

from __future__ import annotations

import platform
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_pdb import (
    AgentSession,
    ReplayEngine,
    RunRecord,
    StepKind,
    StepRecord,
    TraceStore,
    trace_tool,
)


def _baseline_tool(x: int) -> dict[str, Any]:
    return {"x": x, "doubled": x * 2, "note": "ok"}


@trace_tool(name="traced_tool")
def _traced_tool(x: int) -> dict[str, Any]:
    return {"x": x, "doubled": x * 2, "note": "ok"}


def bench_recording_overhead(iterations: int = 500) -> dict[str, float]:
    """Measure per-step overhead of @trace_tool + AgentSession + SQLite WAL + redaction."""
    # Warmup
    for i in range(20):
        _baseline_tool(i)

    t0 = time.perf_counter()
    for i in range(iterations):
        _baseline_tool(i)
    baseline_total_ms = (time.perf_counter() - t0) * 1000.0
    baseline_us = (baseline_total_ms * 1000.0) / iterations

    with tempfile.TemporaryDirectory(prefix="agent_pdb_bench_") as tmp_dir:
        db_path = Path(tmp_dir) / "overhead.sqlite"
        with TraceStore(db_path, redact_secrets=True) as store:
            # Warmup session
            with AgentSession(name="warmup", store=store):
                _traced_tool(0)

            t1 = time.perf_counter()
            with AgentSession(name="bench-overhead", store=store):
                for i in range(iterations):
                    _traced_tool(i)
            traced_total_ms = (time.perf_counter() - t1) * 1000.0

    traced_us = (traced_total_ms * 1000.0) / iterations
    overhead_us = max(0.0, traced_us - baseline_us)
    return {
        "iterations": float(iterations),
        "baseline_us_per_step": baseline_us,
        "traced_us_per_step": traced_us,
        "overhead_us_per_step": overhead_us,
        "overhead_ms_per_step": overhead_us / 1000.0,
    }


def bench_store_throughput(num_steps: int = 1000) -> dict[str, float]:
    """Measure SQLite TraceStore append_step throughput (steps/sec) with WAL + redaction."""
    with tempfile.TemporaryDirectory(prefix="agent_pdb_bench_") as tmp_dir:
        db_path = Path(tmp_dir) / "throughput.sqlite"
        with TraceStore(db_path, redact_secrets=True) as store:
            run = RunRecord(run_id="bench-throughput-001", name="bench-throughput")
            store.create_run(run)

            now = datetime.now(UTC)
            steps = [
                StepRecord(
                    run_id=run.run_id,
                    step_index=idx,
                    kind=StepKind.TOOL,
                    name=f"tool_{idx % 5}",
                    input_data={"idx": idx, "query": "benchmark payload"},
                    output_data={"ok": True, "idx": idx},
                    started_at=now,
                    duration_ms=0.1,
                )
                for idx in range(1, num_steps + 1)
            ]

            t0 = time.perf_counter()
            for step in steps:
                store.append_step(step)
            elapsed_s = time.perf_counter() - t0

    steps_per_sec = num_steps / elapsed_s if elapsed_s > 0 else 0.0
    return {
        "num_steps": float(num_steps),
        "elapsed_ms": elapsed_s * 1000.0,
        "steps_per_sec": steps_per_sec,
    }


def bench_replay_speedup(
    *,
    total_steps: int = 6,
    fork_from_step: int = 6,
    simulated_step_ms: float = 50.0,
) -> dict[str, float]:
    """Compare full live execution against ReplayEngine mocking steps 1..N-1."""
    sleep_s = simulated_step_ms / 1000.0

    @trace_tool(name="slow_step")
    def slow_step(idx: int) -> dict[str, int]:
        time.sleep(sleep_s)
        return {"step": idx, "result": idx * 10}

    def workflow() -> list[dict[str, int]]:
        return [slow_step(i) for i in range(1, total_steps + 1)]

    with tempfile.TemporaryDirectory(prefix="agent_pdb_bench_") as tmp_dir:
        db_path = Path(tmp_dir) / "replay.sqlite"
        with TraceStore(db_path, redact_secrets=True) as store:
            t_live_0 = time.perf_counter()
            with AgentSession(name="live-run", store=store) as session:
                workflow()
            live_ms = (time.perf_counter() - t_live_0) * 1000.0

            engine = ReplayEngine(store)
            t_rep_0 = time.perf_counter()
            engine.replay(session.run_id, workflow, from_step=fork_from_step)
            replay_ms = (time.perf_counter() - t_rep_0) * 1000.0

    speedup = live_ms / replay_ms if replay_ms > 0 else 0.0
    return {
        "total_steps": float(total_steps),
        "fork_from_step": float(fork_from_step),
        "simulated_step_ms": simulated_step_ms,
        "live_ms": live_ms,
        "replay_ms": replay_ms,
        "speedup": speedup,
    }


def main() -> None:
    """Run all benchmarks and print a formatted summary."""
    print("agent-pdb Performance Benchmarks")
    print(f"Python:   {sys.version.split()[0]}")
    print(f"Platform: {platform.system()} {platform.release()} ({platform.machine()})")
    print("-" * 64)

    overhead = bench_recording_overhead(iterations=500)
    print(
        f"[1] Recording Overhead ({int(overhead['iterations'])} steps, WAL + Redactor):\n"
        f"    Baseline:  {overhead['baseline_us_per_step']:8.2f} us/step\n"
        f"    Traced:    {overhead['traced_us_per_step']:8.2f} us/step\n"
        f"    Overhead:  {overhead['overhead_us_per_step']:8.2f} us/step "
        f"({overhead['overhead_ms_per_step']:.3f} ms/step)"
    )

    throughput = bench_store_throughput(num_steps=1000)
    print(
        f"\n[2] SQLite TraceStore Write Throughput ({int(throughput['num_steps'])} steps):\n"
        f"    Elapsed:    {throughput['elapsed_ms']:8.2f} ms\n"
        f"    Throughput: {throughput['steps_per_sec']:8.1f} steps/sec"
    )

    replay_50 = bench_replay_speedup(total_steps=6, fork_from_step=6, simulated_step_ms=50.0)
    replay_100 = bench_replay_speedup(total_steps=6, fork_from_step=6, simulated_step_ms=100.0)
    print(
        f"\n[3] Time-Travel Replay Speedup (6-step workflow, replay from step 6):\n"
        f"    50 ms/step  -> live: {replay_50['live_ms']:7.1f} ms | "
        f"replay: {replay_50['replay_ms']:6.1f} ms | speedup: {replay_50['speedup']:.2f}x\n"
        f"    100 ms/step -> live: {replay_100['live_ms']:7.1f} ms | "
        f"replay: {replay_100['replay_ms']:6.1f} ms | speedup: {replay_100['speedup']:.2f}x"
    )


if __name__ == "__main__":
    main()
