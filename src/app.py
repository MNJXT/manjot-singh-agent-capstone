"""Live demo for the refund agent: Gradio web UI (default) or a one-shot CLI.

  python src/app.py                                                     # web UI on http://127.0.0.1:7860
  python src/app.py --message "My kurta ORD-1001 arrived torn" --email priya.sharma@example.com
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as settings  # noqa: E402
from src.agent.graph import RefundAgent  # noqa: E402
from src.agent.seed_db import seed  # noqa: E402

SAMPLES = json.loads((ROOT / "data" / "sample_queries.json").read_text())
TICKET_COLUMNS = ["ticket_no", "order_id", "requester_email", "decision", "rule_code",
                  "reason_category", "refund_amount", "status"]
DETAIL_KEYS = ("request_id", "order_id", "id_source", "intake", "sql", "sql_source", "prior_refunds_90d",
               "decision", "rule_code", "refund_amount", "ticket", "path", "reply_source",
               "tools_kept_for_agent", "tools_exposed_by_servers", "trace_url")

_agent: RefundAgent | None = None
_agent_lock = asyncio.Lock()


async def get_agent() -> RefundAgent:
    """One agent (and one pair of MCP stdio sessions) shared by the whole UI."""
    global _agent
    async with _agent_lock:
        if _agent is None:
            _agent = await RefundAgent().__aenter__()
    return _agent


def tickets_table() -> list[list]:
    with sqlite3.connect(settings.DB_PATH) as con:
        return [list(r) for r in con.execute(
            f"SELECT {', '.join(TICKET_COLUMNS)} FROM tickets ORDER BY ticket_no DESC")]


def summary_markdown(r: dict) -> str:
    if r["decision"] == "auto_approve":
        head = f"### ✅ Auto-approved: refund of Rs {r['refund_amount']:,.2f}"
    else:
        head = "### 🧑‍💼 Escalated to human review (no refund issued)"
    lines = [
        head,
        f"**Policy rule:** `{r['rule_code']}`. {r['explanation']}",
        f"**Graph path:** {' → '.join(r['path'])}",
        f"**Ticket:** {r['ticket']['ticket_id']} ({r['ticket']['status']})",
    ]
    if r.get("trace_url"):
        lines.append(f"[Open this run in Langfuse]({r['trace_url']})")
    return "\n\n".join(lines)


async def handle(message: str, email: str, session_id: str):
    if not message.strip() or not email.strip():
        return "Please enter both an email and a message.", "", {}, tickets_table()
    agent = await get_agent()
    r = await agent.run(message, email, session_id=session_id, tags=("ui-demo",),
                        public=os.getenv("PUBLIC_TRACES") == "1")
    return summary_markdown(r), r["reply"], {k: r.get(k) for k in DETAIL_KEYS}, tickets_table()


def reset_db():
    n = seed()
    return tickets_table(), f"Database reset: {n} seeded orders, 0 tickets."


def build_ui():
    import gradio as gr

    with gr.Blocks(title="Refund Decision Agent") as demo:
        gr.Markdown(
            "# 🛒 E-Commerce Return & Refund Decision Agent\n"
            f"Gatekeeper / policy-routing **LangGraph** · `{settings.OLLAMA_MODEL}` on Ollama · "
            "official **SQLite MCP** + **FastMCP** policy server · **Langfuse** tracing · "
            f"policy date {settings.AS_OF_DATE}"
        )
        session = gr.State(lambda: settings.new_request_id().replace("REQ", "UI-SESSION"))
        with gr.Row():
            with gr.Column():
                email = gr.Textbox(label="Logged-in customer email", value=SAMPLES[0]["customer_email"])
                message = gr.Textbox(label="Customer message", lines=4, value=SAMPLES[0]["message"])
                submit = gr.Button("Submit refund request", variant="primary")
                gr.Examples(
                    examples=[[s["message"], s["customer_email"]] for s in SAMPLES],
                    inputs=[message, email], example_labels=[s["label"] for s in SAMPLES],
                )
            with gr.Column():
                decision = gr.Markdown()
                reply = gr.Textbox(label="Reply sent to the customer", lines=6)
                details = gr.JSON(label="Agent state: intake JSON, SQL, policy result, ticket, tools")
        with gr.Accordion("Tickets table (database state after each decision)", open=True):
            tickets = gr.Dataframe(headers=TICKET_COLUMNS, value=tickets_table, interactive=False)
            with gr.Row():
                refresh = gr.Button("Refresh")
                reset = gr.Button("Reset demo database")
            status = gr.Markdown()
        submit.click(handle, [message, email, session], [decision, reply, details, tickets])
        refresh.click(tickets_table, None, tickets)
        reset.click(reset_db, None, [tickets, status])
    return demo


async def run_cli(message: str, email: str) -> None:
    async with RefundAgent() as agent:
        r = await agent.run(message, email, tags=("cli",))
    print(json.dumps({**{k: r.get(k) for k in DETAIL_KEYS}, "reply": r["reply"]}, indent=2, default=str))
    lf = settings.get_langfuse()
    if lf:
        lf.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Refund decision agent demo")
    parser.add_argument("--message", help="run one request from the command line instead of the UI")
    parser.add_argument("--email", default=SAMPLES[0]["customer_email"], help="customer email for --message")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "7860")))
    args = parser.parse_args()
    if not Path(settings.DB_PATH).exists():
        seed()
    if args.message:
        asyncio.run(run_cli(args.message, args.email))
    else:
        build_ui().launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
