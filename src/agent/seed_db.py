"""Create (or reset) the orders database from data/orders_seed.json.

Usage:  python -m src.agent.seed_db
Dates are computed from AS_OF_DATE, so the same seed always yields the same database.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import AS_OF_DATE, DB_PATH  # noqa: E402

SCHEMA = """
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS tickets;
CREATE TABLE orders (
    order_id       TEXT PRIMARY KEY,
    customer_email TEXT NOT NULL,
    customer_name  TEXT,
    item_name      TEXT,
    category       TEXT NOT NULL,
    order_value    REAL NOT NULL,
    status         TEXT NOT NULL,          -- processing | shipped | delivered | cancelled
    ordered_on     TEXT,
    delivered_on   TEXT,
    final_sale     INTEGER DEFAULT 0,
    refund_status  TEXT DEFAULT 'none',    -- none | approved | refunded
    refund_amount  REAL,
    refunded_on    TEXT
);
CREATE TABLE tickets (
    ticket_no        INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id       TEXT,
    order_id         TEXT,
    requester_email  TEXT,
    decision         TEXT,                 -- auto_approve | human_escalate
    rule_code        TEXT,
    reason_category  TEXT,
    refund_amount    REAL,
    customer_message TEXT,
    status           TEXT,                 -- closed_auto_approved | pending_human_review
    created_at       TEXT
);
"""


def load_seed() -> list[dict]:
    return json.loads((ROOT / "data" / "orders_seed.json").read_text())["orders"]


def seed(db_path: str = DB_PATH, as_of: str = AS_OF_DATE) -> int:
    base = date.fromisoformat(as_of)

    def ago(days):
        return None if days is None else (base - timedelta(days=days)).isoformat()

    orders = load_seed()
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.executescript(SCHEMA)
        for o in orders:
            refunded = o["refund_status"] == "refunded"
            con.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    o["order_id"], o["customer_email"], o["customer_name"], o["item_name"],
                    o["category"], float(o["order_value"]), o["status"],
                    ago((o.get("delivered_days_ago") or 0) + 4), ago(o.get("delivered_days_ago")),
                    int(o["final_sale"]), o["refund_status"],
                    float(o["order_value"]) if refunded else None, ago(o.get("refunded_days_ago")),
                ),
            )
    return len(orders)


if __name__ == "__main__":
    n = seed()
    print(f"Seeded {n} orders into {DB_PATH} (as of {AS_OF_DATE})")
