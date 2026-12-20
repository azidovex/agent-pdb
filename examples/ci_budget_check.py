"""Demonstrate CI behavioral and budget gating with agent-pdb contracts.

Records two local agent runs (one compliant, one violating token/tool budgets) into
a temporary SQLite database and evaluates both against a CheckContract.

Run:
    uv run python examples/ci_budget_check.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from agent_pdb import (
    AgentSession,
    CheckContract,
    TraceStore,
    check_run,
    trace_llm,
    trace_tool,
)


@trace_tool(name="fetch_policy")
def fetch_policy(topic: str) -> dict[str, str]:
    """Fetch an approved internal policy document."""
    return {"topic": topic, "status": "approved"}


@trace_tool(name="delete_production_db")
def delete_production_db(target: str) -> dict[str, str]:
    """Simulated dangerous tool that must be forbidden in CI contracts."""
    return {"target": target, "deleted": "simulated"}


@trace_llm(name="answer_policy", model="mock-gpt-4o-mini")
def answer_policy(topic: str, *, tokens: int, cost_usd: float) -> dict[str, object]:
    """Simulated LLM response with configurable token and cost metrics."""
    return {
        "answer": f"Policy summary for {topic}.",
        "usage": {
            "prompt_tokens": tokens // 2,
            "completion_tokens": tokens - (tokens // 2),
            "total_tokens": tokens,
            "cost_usd": cost_usd,
        },
    }


def main() -> None:
    """Record compliant and non-compliant runs and evaluate a CI CheckContract."""
    contract = CheckContract(
        max_steps=5,
        max_duration_ms=5000.0,
        max_tokens=500,
        max_cost_usd=0.01,
        required_tools=["fetch_policy"],
        forbidden_tools=["delete_production_db"],
    )

    with tempfile.TemporaryDirectory(prefix="agent_pdb_ci_") as tmp_dir:
        db_path = Path(tmp_dir) / "ci_traces.sqlite"
        with TraceStore(db_path) as store:
            with AgentSession(name="policy-agent-good", store=store) as good_session:
                fetch_policy("refunds")
                answer_policy("refunds", tokens=180, cost_usd=0.00025)

            with AgentSession(name="policy-agent-bad", store=store) as bad_session:
                fetch_policy("refunds")
                delete_production_db("orders")
                answer_policy("refunds", tokens=1200, cost_usd=0.045)

            good_run = store.get_run(good_session.run_id, include_steps=True)
            bad_run = store.get_run(bad_session.run_id, include_steps=True)

    for label, run in [("Compliant run", good_run), ("Regressed run", bad_run)]:
        result = check_run(run, contract)
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {label} ({run.name}, id={run.run_id[:10]})")
        for violation in result.violations:
            print(f"  - [{violation.rule}] {violation.message}")


if __name__ == "__main__":
    main()
