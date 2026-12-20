"""Multi-step customer-support agent demonstrating agent-pdb recording, replay, and diff.

Run the buggy agent (fails at step 3 due to a refund-calculation bug):
    uv run python examples/support_agent.py

Inspect the failed run and time-travel replay from step 3 with the fix:
    agent-pdb list
    agent-pdb inspect <run-id>
    agent-pdb replay <run-id> --from-step 3 --script examples/support_agent.py:run_fixed_agent
    agent-pdb diff <buggy-run-id> <replayed-run-id>

Or run the fixed agent directly:
    uv run python examples/support_agent.py --fixed
"""

from __future__ import annotations

import argparse
from typing import Any

from agent_pdb import AgentSession, get_current_session, trace_agent, trace_llm, trace_tool

_ORDERS: dict[str, dict[str, Any]] = {
    "TKT-4092": {
        "order_id": "ORD-8821",
        "customer_tier": "gold",
        "item": "Mechanical Keyboard",
        "subtotal_usd": 120.00,
        "promo_discount_usd": 20.00,
        "days_since_purchase": 9,
    },
}


@trace_tool(name="lookup_order")
def lookup_order(ticket_id: str) -> dict[str, Any]:
    """Fetch order details from the local CRM store."""
    order = _ORDERS.get(ticket_id)
    if order is None:
        raise KeyError(f"Unknown ticket: {ticket_id}")
    return dict(order)


@trace_llm(name="classify_ticket", model="mock-gpt-4o-mini")
def classify_ticket(ticket_id: str, order: dict[str, Any]) -> dict[str, Any]:
    """Classify the customer request and select a refund policy."""
    return {
        "ticket_id": ticket_id,
        "intent": "refund_request",
        "eligible": order["days_since_purchase"] <= 30,
        "policy": "gold_full_refund" if order["customer_tier"] == "gold" else "standard_refund",
        "usage": {
            "prompt_tokens": 148,
            "completion_tokens": 44,
            "total_tokens": 192,
            "cost_usd": 0.00024,
        },
    }


@trace_tool(name="calculate_refund")
def calculate_refund_buggy(order: dict[str, Any], classification: dict[str, Any]) -> dict[str, Any]:
    """Buggy refund calculator: subtracts the entire subtotal instead of the promo discount."""
    if not classification["eligible"]:
        return {"approved": False, "refund_usd": 0.0}

    # BUG: subtracts subtotal_usd from promo_discount_usd, yielding a negative refund.
    refund_usd = round(order["promo_discount_usd"] - order["subtotal_usd"], 2)
    if refund_usd < 0:
        raise ValueError(
            f"Refund policy violation for {order['order_id']}: "
            f"calculated negative refund (${refund_usd:.2f})."
        )
    return {"approved": True, "refund_usd": refund_usd, "policy": classification["policy"]}


@trace_tool(name="calculate_refund")
def calculate_refund_fixed(order: dict[str, Any], classification: dict[str, Any]) -> dict[str, Any]:
    """Fixed refund calculator: refunds the actual amount paid (subtotal minus promo discount)."""
    if not classification["eligible"]:
        return {"approved": False, "refund_usd": 0.0}

    refund_usd = round(order["subtotal_usd"] - order["promo_discount_usd"], 2)
    return {
        "approved": True,
        "refund_usd": refund_usd,
        "policy": classification["policy"],
    }


@trace_llm(name="draft_reply", model="mock-gpt-4o-mini")
def draft_reply(order: dict[str, Any], refund: dict[str, Any]) -> dict[str, Any]:
    """Draft the customer-facing refund confirmation message."""
    return {
        "subject": f"Refund approved for {order['order_id']}",
        "body": (
            f"Hi! Your refund of ${refund['refund_usd']:.2f} for {order['item']} "
            f"has been approved under our {refund['policy']} policy."
        ),
        "usage": {
            "prompt_tokens": 112,
            "completion_tokens": 58,
            "total_tokens": 170,
            "cost_usd": 0.00021,
        },
    }


@trace_agent(name="support-agent", tags=["support", "buggy"])
def run_buggy_agent(ticket_id: str = "TKT-4092") -> dict[str, Any]:
    """Run the support agent with the step-3 refund bug."""
    order = lookup_order(ticket_id)
    classification = classify_ticket(ticket_id, order)
    refund = calculate_refund_buggy(order, classification)
    reply = draft_reply(order, refund)
    session = get_current_session()
    if session is not None:
        session.snapshot({"ticket_id": ticket_id, "refund_usd": refund["refund_usd"]})
    return reply


@trace_agent(name="support-agent", tags=["support", "fixed"])
def run_fixed_agent(ticket_id: str = "TKT-4092") -> dict[str, Any]:
    """Run the support agent with the fixed step-3 refund calculator."""
    order = lookup_order(ticket_id)
    classification = classify_ticket(ticket_id, order)
    refund = calculate_refund_fixed(order, classification)
    reply = draft_reply(order, refund)
    session = get_current_session()
    if session is not None:
        session.snapshot({"ticket_id": ticket_id, "refund_usd": refund["refund_usd"]})
    return reply


def main() -> None:
    """CLI entrypoint for recording either the buggy or fixed support agent run."""
    parser = argparse.ArgumentParser(description="Run the agent-pdb customer support demo.")
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Run the fixed version of the agent instead of the buggy version.",
    )
    parser.add_argument(
        "--ticket",
        default="TKT-4092",
        help="Ticket ID to process (default: TKT-4092).",
    )
    args = parser.parse_args()

    if args.fixed:
        with AgentSession(name="support-agent", tags=["support", "fixed"]) as session:
            result = run_fixed_agent(args.ticket)
        print(f"Recorded FIXED run: {session.run_id}")
        print(f"Reply: {result['body']}")
        return

    run_id = ""
    try:
        with AgentSession(name="support-agent", tags=["support", "buggy"]) as session:
            run_id = session.run_id
            run_buggy_agent(args.ticket)
    except ValueError as exc:
        print(f"Recorded FAILED run: {run_id}")
        print(f"Error at step 3: {exc}")
        print("\nNext steps:")
        print(f"  agent-pdb inspect {run_id[:10]}")
        print(
            f"  agent-pdb replay {run_id[:10]} --from-step 3 "
            "--script examples/support_agent.py:run_fixed_agent"
        )


if __name__ == "__main__":
    main()
