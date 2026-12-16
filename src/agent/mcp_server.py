"""Local FastMCP server (stdio): the refund policy engine + ticket logger.

Exposes exactly two narrowly typed tools:
  * verify_return_policy - deterministic eligibility check (pure Python rules, no LLM)
  * log_ticket_decision  - writes the decision to the tickets table and, for an
                           auto-approval, marks the order's refund as approved

The LLM never decides eligibility: it only reads the customer's message. Every
money decision comes from `evaluate_policy`, so a 4B model (or a prompt
injection) cannot talk the agent into an unauthorised refund.

Run standalone:  python src/agent/mcp_server.py --db data/orders.db
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal, Optional

os.environ.setdefault("FASTMCP_LOG_LEVEL", "WARNING")  # stdio: keep stderr quiet

from fastmcp import FastMCP  # noqa: E402
from pydantic import BaseModel  # noqa: E402

ReasonCategory = Literal[
    "damaged", "defective", "wrong_item", "not_as_described", "size_fit", "changed_mind", "other"
]
Decision = Literal["auto_approve", "human_escalate"]

# ---------------------------------------------------------------------------
# Return & refund policy (single source of truth, mirrored in README)
# ---------------------------------------------------------------------------
DEFAULT_WINDOW_DAYS = 30
CATEGORY_WINDOW_DAYS = {"electronics": 10}
NON_RETURNABLE_CATEGORIES = {"grocery", "innerwear", "personal_care", "digital"}
HIGH_VALUE_LIMIT_INR = 20000.0
FREQUENT_RETURNER_LIMIT = 3  # refunds in the last 90 days
CHANGED_MIND_FEE_INR = 99.0

DB_PATH = os.environ.get(
    "ORDERS_DB_PATH", str(Path(__file__).resolve().parents[2] / "data" / "orders.db")
)


class OrderRecord(BaseModel):
    """An order row as returned by the SQLite MCP server."""

    order_id: str
    customer_email: str
    customer_name: str = ""
    item_name: str = ""
    category: str
    order_value: float
    status: str  # processing | shipped | delivered | cancelled
    delivered_on: Optional[str] = None  # YYYY-MM-DD
    final_sale: int = 0
    refund_status: str = "none"  # none | approved | refunded


class PolicyDecision(BaseModel):
    decision: Decision
    rule_code: str
    refund_amount: float
    days_since_delivery: Optional[int] = None
    explanation: str


def _escalate(rule: str, why: str, days: Optional[int] = None) -> PolicyDecision:
    return PolicyDecision(
        decision="human_escalate", rule_code=rule, refund_amount=0.0,
        days_since_delivery=days, explanation=why,
    )


def evaluate_policy(
    order: OrderRecord,
    reason_category: str,
    requester_email: str,
    prior_refunds_90d: int,
    as_of_date: str,
) -> PolicyDecision:
    """Apply the policy rules in a fixed order; the first failing rule wins."""
    if requester_email.strip().lower() != order.customer_email.strip().lower():
        return _escalate("ownership_mismatch", "The requester's email does not match the order's customer.")
    if order.status == "cancelled":
        return _escalate("order_cancelled", "The order was cancelled, so there is nothing to return.")
    if order.status != "delivered" or not order.delivered_on:
        return _escalate("not_delivered", f"The order is '{order.status}', not delivered yet.")
    if order.refund_status != "none":
        return _escalate("already_refunded", f"A refund already exists for this order (status: {order.refund_status}).")
    if order.category in NON_RETURNABLE_CATEGORIES:
        return _escalate("non_returnable_category", f"'{order.category}' items are not returnable.")
    if order.final_sale:
        return _escalate("final_sale_item", "Final-sale (clearance) items cannot be returned.")

    days = (date.fromisoformat(as_of_date) - date.fromisoformat(order.delivered_on)).days
    window = CATEGORY_WINDOW_DAYS.get(order.category, DEFAULT_WINDOW_DAYS)
    if days < 0:
        return _escalate("invalid_delivery_date", "The delivery date is after the request date.", days)
    if days > window:
        return _escalate(
            "outside_return_window",
            f"Delivered {days} days ago; {order.category} items can be returned within {window} days.",
            days,
        )
    if order.order_value > HIGH_VALUE_LIMIT_INR:
        return _escalate(
            "high_value_review",
            f"Order value Rs {order.order_value:,.0f} is above the Rs {HIGH_VALUE_LIMIT_INR:,.0f} auto-approval limit.",
            days,
        )
    if prior_refunds_90d >= FREQUENT_RETURNER_LIMIT:
        return _escalate(
            "frequent_returner_review",
            f"The customer already has {prior_refunds_90d} refunds in the last 90 days.",
            days,
        )

    fee = CHANGED_MIND_FEE_INR if reason_category == "changed_mind" else 0.0
    amount = round(order.order_value - fee, 2)
    why = f"Delivered {days} days ago, within the {window}-day window."
    if fee:
        why += f" A Rs {fee:.0f} return-shipping fee applies to change-of-mind returns."
    return PolicyDecision(
        decision="auto_approve", rule_code="within_policy", refund_amount=amount,
        days_since_delivery=days, explanation=why,
    )


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------
mcp = FastMCP("refund-policy")


@mcp.tool
def verify_return_policy(
    order: OrderRecord,
    reason_category: ReasonCategory,
    requester_email: str,
    prior_refunds_90d: int,
    as_of_date: str,
) -> dict:
    """Deterministically check one order against the return/refund policy.

    Returns decision (auto_approve | human_escalate), rule_code, refund_amount (INR),
    days_since_delivery and a one-line explanation.
    """
    return evaluate_policy(order, reason_category, requester_email, prior_refunds_90d, as_of_date).model_dump()


@mcp.tool
def log_ticket_decision(
    request_id: str,
    order_id: Optional[str],
    requester_email: str,
    decision: Decision,
    rule_code: str,
    reason_category: ReasonCategory,
    refund_amount: float,
    customer_message: str,
) -> dict:
    """Record the decision as a support ticket.

    auto_approve closes the ticket and marks the order refund as 'approved';
    human_escalate opens a ticket in the human review queue (order unchanged).
    """
    status = "closed_auto_approved" if decision == "auto_approve" else "pending_human_review"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute(
            "INSERT INTO tickets (request_id, order_id, requester_email, decision, rule_code,"
            " reason_category, refund_amount, customer_message, status, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (request_id, order_id, requester_email, decision, rule_code, reason_category,
             refund_amount, customer_message, status, now),
        )
        ticket_no = cur.lastrowid
        updated = 0
        if decision == "auto_approve" and order_id:
            updated = con.execute(
                "UPDATE orders SET refund_status='approved', refund_amount=?, refunded_on=?"
                " WHERE order_id=? AND refund_status='none'",
                (refund_amount, now[:10], order_id),
            ).rowcount
    return {"ticket_id": f"TCK-{ticket_no:05d}", "status": status, "order_updated": bool(updated)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refund policy FastMCP server (stdio)")
    parser.add_argument("--db", default=DB_PATH, help="Path to the orders SQLite database")
    DB_PATH = parser.parse_args().db
    mcp.run(show_banner=False)
