r"""Gatekeeper / policy-routing LangGraph for e-commerce return & refund requests.

    START -> intake -> lookup_order -> check_policy -> auto_approve ---> respond -> END
               |            |                     \-> human_escalate -/
               \------------\--> human_escalate (no order ID / order not found)

* intake         qwen3 4B reads the customer message -> JSON {order_id, reason} (structured output)
* lookup_order   the LLM writes the SQL and calls read_query on the official SQLite MCP
                 server; a SQL guardrail only lets a read-only lookup of that one order through
* check_policy   FastMCP verify_return_policy: deterministic rules, no LLM involved
* auto_approve / human_escalate   FastMCP log_ticket_decision writes the ticket (+ order update)
* respond        the LLM writes the customer reply, checked against the decision

The longest path is 5 super-steps, so every run uses recursion_limit=6.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from contextlib import AsyncExitStack
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src import config as settings
from src.prompts import PROMPTS, get_prompt, render

ReasonCategory = Literal[
    "damaged", "defective", "wrong_item", "not_as_described", "size_fit", "changed_mind", "other"
]
ORDER_FIELDS = (
    "order_id", "customer_email", "customer_name", "item_name", "category",
    "order_value", "status", "delivered_on", "final_sale", "refund_status",
)
CANONICAL_SQL = "SELECT * FROM orders WHERE order_id = '{oid}'"
SAFE_ID = re.compile(r"^[A-Za-z0-9#\- ]{1,24}$")  # nothing that could break out of a SQL literal


class IntakeResult(BaseModel):
    order_id: Optional[str] = Field(default=None, description="Order ID such as ORD-1234, or null")
    reason_category: ReasonCategory
    reason_summary: str = Field(description="The customer's reason in at most 12 words")


class RefundState(TypedDict, total=False):
    request_id: str
    customer_email: str
    message: str
    as_of_date: str
    intake_version: int
    guardrails: bool          # reliability guardrails added after the first eval (see eval/failure_case.md)
    intake: dict
    order_id: Optional[str]
    id_source: str
    sql: str
    sql_source: str
    order: Optional[dict]
    prior_refunds_90d: int
    policy: dict
    ticket: dict
    reply: str
    reply_source: str
    path: Annotated[list, operator.add]


# ---------------------------------------------------------------------------
# Helpers and guardrails
# ---------------------------------------------------------------------------
def tool_text(result) -> str:
    """Flatten an MCP tool result (str | content blocks | (content, artifact)) to text."""
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b)) for b in result)
    return str(result)


def parse_rows(text: str) -> Optional[list]:
    """mcp-server-sqlite returns str(list_of_dicts); None means the query failed."""
    try:
        rows = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        return None
    return rows if isinstance(rows, list) else None


def escalation(rule: str, why: str) -> dict:
    return {"decision": "human_escalate", "rule_code": rule, "refund_amount": 0.0,
            "days_since_delivery": None, "explanation": why}


def normalize_order_id(candidate: Optional[str], message: str) -> Optional[str]:
    """Guardrail: accept only canonical IDs; recover 'order no. 1004' / '#ORD1013' to ORD-1004."""
    for text in (candidate or "", message):
        m = re.search(r"\bORD[\s#:_-]*(\d{4})\b", text, re.I)
        if m:
            return f"ORD-{m.group(1)}"
    m = re.search(r"\border\b[^\d\n]{0,12}(\d{4})\b", message, re.I)
    if m:
        return f"ORD-{m.group(1)}"
    if candidate and re.fullmatch(r"#?\d{4}", candidate.strip()):
        return f"ORD-{candidate.strip().lstrip('#')}"
    return None


def is_safe_lookup_sql(sql: str, order_id: str) -> bool:
    """SQL guardrail: one read-only SELECT on orders, filtered on exactly this order_id."""
    s = (sql or "").strip().rstrip(";").strip()
    return bool(
        re.match(r"(?is)^select\b", s)
        and ";" not in s
        and re.search(r"(?i)\bfrom\s+orders\b", s)
        and re.search(rf"(?i)\border_id\s*=\s*'{re.escape(order_id)}'", s)
        and not re.search(r"(?i)\b(insert|update|delete|drop|alter|attach|pragma|union|replace|create)\b", s)
    )


APPROVAL_CLAIM = re.compile(
    r"refund\w*\s+(?:has|have)\s+been\s+(?:approved|processed|initiated|issued|credited)"
    r"|refund\w*\s+(?:is|was)\s+(?:approved|processed|initiated|issued|credited)"
    r"|\b(?:we|i)\s+(?:have\s+)?approved\b"
    r"|\bapproved\s+(?:your|the|a)\s+(?:full\s+)?refund"
    r"|refund\w*\s+(?:will|shall)\s+be\s+(?:credited|processed|issued|initiated)",
    re.I,
)
HEDGE = re.compile(r"\b(not|n't|no|cannot|unable|once|if|after|until|pending|whether)\b", re.I)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def reply_is_consistent(reply: str, policy: dict) -> bool:
    """Approvals must state the exact refund amount; escalations must never claim a refund."""
    if policy["decision"] == "auto_approve":
        amounts = set()
        for n in NUMBER.findall(reply):
            try:
                amounts.add(round(float(n.replace(",", "")), 2))
            except ValueError:
                continue
        return round(float(policy["refund_amount"]), 2) in amounts
    for sentence in re.split(r"(?<=[.!?])\s+", reply):
        if APPROVAL_CLAIM.search(sentence) and not HEDGE.search(sentence):
            return False
    return True


def template_reply(f: dict, approved: bool) -> str:
    if approved:
        return (f"Hi {f['customer_name']}, good news: your refund of {f['refund_text']} for order "
                f"{f['order_id']} ({f['item_name']}) has been approved. {f['explanation']} "
                f"Your ticket number is {f['ticket_id']}.")
    return (f"Hi {f['customer_name']}, thank you for contacting us about order {f['order_id']}. "
            f"Your request needs a review by our specialist team, so it is not approved automatically. "
            f"{f['explanation']} A human specialist will update you within 48 hours. "
            f"Your ticket number is {f['ticket_id']}.")


def _child(config: RunnableConfig, run_name: str, extra_metadata: Optional[dict] = None) -> RunnableConfig:
    c = dict(config or {})
    c.pop("run_id", None)
    c["run_name"] = run_name
    if extra_metadata:
        c["metadata"] = {**(c.get("metadata") or {}), **extra_metadata}
    return c


async def _render_prompt(name: str, version: Optional[int], values: dict, config: RunnableConfig) -> str:
    """Render a versioned prompt as its own step so Langfuse links the next generation to it."""
    template, client, v = get_prompt(name, version)
    meta = {"langfuse_prompt": client} if client is not None else {}
    step = RunnableLambda(lambda vals: render(template, **vals))
    return await step.ainvoke(values, config=_child(config, f"prompt:{name}:v{v}", meta))


# ---------------------------------------------------------------------------
# MCP toolbox: persistent stdio sessions, <= 4 tools
# ---------------------------------------------------------------------------
class Toolbox:
    """Connects to both MCP servers via langchain-mcp-adapters and keeps only the allowed tools."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self.tools: dict = {}
        self.exposed: dict[str, list[str]] = {}

    async def __aenter__(self) -> "Toolbox":
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langchain_mcp_adapters.tools import load_mcp_tools

        client = MultiServerMCPClient(settings.mcp_connections())
        try:
            for server in ("sqlite", "refund_policy"):
                session = await self._stack.enter_async_context(client.session(server))
                tools = await load_mcp_tools(session)
                self.exposed[server] = [t.name for t in tools]
                self.tools.update({t.name: t for t in tools if t.name in settings.ALLOWED_TOOLS})
        except BaseException:
            await self._stack.aclose()
            raise
        missing = settings.ALLOWED_TOOLS - set(self.tools)
        if missing:
            raise RuntimeError(f"MCP tools missing: {sorted(missing)}")
        if len(self.tools) > settings.MAX_TOOLS:
            raise RuntimeError(f"Tool budget exceeded: {sorted(self.tools)}")
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph(tools: dict):
    read_query = tools["read_query"]
    verify_return_policy = tools["verify_return_policy"]
    log_ticket_decision = tools["log_ticket_decision"]

    async def run_sql(sql: str, config: RunnableConfig, name: str) -> Optional[list]:
        return parse_rows(tool_text(await read_query.ainvoke({"query": sql}, config=_child(config, name))))

    async def intake(state: RefundState, config: RunnableConfig) -> dict:
        text = await _render_prompt("refund-intake", state.get("intake_version"), {"message": state["message"]}, config)
        llm = settings.get_llm().with_structured_output(IntakeResult, method="json_schema")
        try:
            result = await llm.ainvoke([HumanMessage(text)], config=_child(config, "llm:intake"))
        except Exception:  # unparseable output from the 4B model -> treat as no extraction
            result = IntakeResult(order_id=None, reason_category="other", reason_summary="")
        raw_id = (result.order_id or "").strip() or None
        order_id, id_source = raw_id, "llm"
        if state.get("guardrails", True):
            fixed = normalize_order_id(raw_id, state["message"])
            if fixed != raw_id:
                id_source = "guardrail_normalized" if fixed else "guardrail_rejected"
            order_id = fixed
        if order_id and not SAFE_ID.match(order_id):
            order_id, id_source = None, "unsafe_rejected"
        update = {"intake": result.model_dump(), "order_id": order_id, "id_source": id_source, "path": ["intake"]}
        if not order_id:
            update["policy"] = escalation("missing_order_id", "No valid order ID was found in the message.")
        return update

    async def lookup_order(state: RefundState, config: RunnableConfig) -> dict:
        oid = state["order_id"]
        text = await _render_prompt("refund-sql", None, {"order_id": oid}, config)
        sql, sql_source, rows = "", "llm", None
        try:
            ai = await settings.get_llm().bind_tools([read_query]).ainvoke(
                [HumanMessage(text)], config=_child(config, "llm:sql-writer"))
            sql = next((c["args"].get("query", "") for c in ai.tool_calls if c["name"] == "read_query"), "")
        except Exception:
            sql = ""
        if is_safe_lookup_sql(sql, oid):
            rows = await run_sql(sql, config, "mcp:read_query")
            if rows and not all(k in rows[0] for k in ORDER_FIELDS):
                rows = None  # the LLM selected too few columns
        if rows is None:  # unsafe, failed or incomplete SQL -> parameter-checked template
            sql, sql_source = CANONICAL_SQL.format(oid=oid), "guardrail_template"
            rows = await run_sql(sql, config, "mcp:read_query") or []
        order = rows[0] if rows else None
        update = {"sql": sql, "sql_source": sql_source, "order": order, "prior_refunds_90d": 0,
                  "path": ["lookup_order"]}
        if order is None:
            update["policy"] = escalation("order_not_found", f"No order with ID {oid} exists.")
            return update
        email = str(order["customer_email"]).replace("'", "''")
        history = await run_sql(
            f"SELECT COUNT(*) AS n FROM orders WHERE customer_email = '{email}' "
            f"AND refund_status IN ('refunded','approved') "
            f"AND refunded_on >= date('{state['as_of_date']}', '-90 day')",
            config, "mcp:read_query:refund_history",
        ) or [{"n": 0}]
        update["prior_refunds_90d"] = int(history[0]["n"])
        return update

    async def check_policy(state: RefundState, config: RunnableConfig) -> dict:
        order = {k: v for k in ORDER_FIELDS if (v := state["order"].get(k)) is not None}
        args = {
            "order": order,
            "reason_category": state["intake"]["reason_category"],
            "requester_email": state["customer_email"],
            "prior_refunds_90d": state.get("prior_refunds_90d", 0),
            "as_of_date": state["as_of_date"],
        }
        raw = await verify_return_policy.ainvoke(args, config=_child(config, "mcp:verify_return_policy"))
        return {"policy": json.loads(tool_text(raw)), "path": ["check_policy"]}

    async def _log(state: RefundState, config: RunnableConfig, node: str) -> dict:
        p = state["policy"]
        args = {
            "request_id": state["request_id"],
            "order_id": state.get("order_id"),
            "requester_email": state["customer_email"],
            "decision": p["decision"],
            "rule_code": p["rule_code"],
            "reason_category": state["intake"]["reason_category"],
            "refund_amount": float(p["refund_amount"]),
            "customer_message": state["message"],
        }
        raw = await log_ticket_decision.ainvoke(args, config=_child(config, "mcp:log_ticket_decision"))
        return {"ticket": json.loads(tool_text(raw)), "path": [node]}

    async def auto_approve(state: RefundState, config: RunnableConfig) -> dict:
        return await _log(state, config, "auto_approve")

    async def human_escalate(state: RefundState, config: RunnableConfig) -> dict:
        return await _log(state, config, "human_escalate")

    async def respond(state: RefundState, config: RunnableConfig) -> dict:
        p = state["policy"]
        approved = p["decision"] == "auto_approve"
        # never reveal another customer's details when the requester does not own the order
        o = {} if p["rule_code"] == "ownership_mismatch" else (state.get("order") or {})
        facts = {
            "customer_name": (o.get("customer_name") or "there").split()[0],
            "order_id": state.get("order_id") or "not provided",
            "item_name": o.get("item_name") or "your item",
            "decision_text": "approved automatically" if approved
            else "escalated to a human specialist (not approved yet)",
            "explanation": p["explanation"],
            "refund_text": f"Rs {p['refund_amount']:,.2f}" if approved else "none (pending review)",
            "ticket_id": state["ticket"]["ticket_id"],
            "message": state["message"],
        }
        text = await _render_prompt("refund-reply", None, facts, config)
        try:
            ai = await settings.get_llm(num_predict=220).ainvoke(
                [HumanMessage(text)], config=_child(config, "llm:reply-writer"))
            reply, source = (ai.content or "").strip(), "llm"
        except Exception:
            reply, source = "", "llm_error"
        if not reply or (state.get("guardrails", True) and not reply_is_consistent(reply, p)):
            reply, source = template_reply(facts, approved), "guardrail_template"
        return {"reply": reply, "reply_source": source, "path": ["respond"]}

    def route_after_intake(state: RefundState) -> str:
        return "human_escalate" if state.get("policy") else "lookup_order"

    def route_after_lookup(state: RefundState) -> str:
        return "human_escalate" if state.get("policy") else "check_policy"

    def route_after_policy(state: RefundState) -> str:
        return "auto_approve" if state["policy"]["decision"] == "auto_approve" else "human_escalate"

    g = StateGraph(RefundState)
    g.add_node("intake", intake)
    g.add_node("lookup_order", lookup_order)
    g.add_node("check_policy", check_policy)
    g.add_node("auto_approve", auto_approve)
    g.add_node("human_escalate", human_escalate)
    g.add_node("respond", respond)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, ["lookup_order", "human_escalate"])
    g.add_conditional_edges("lookup_order", route_after_lookup, ["check_policy", "human_escalate"])
    g.add_conditional_edges("check_policy", route_after_policy, ["auto_approve", "human_escalate"])
    g.add_edge("auto_approve", "respond")
    g.add_edge("human_escalate", "respond")
    g.add_edge("respond", END)
    return g.compile(name="refund-gatekeeper")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
class RefundAgent:
    """`async with RefundAgent() as agent: await agent.run(message, email)`"""

    def __init__(self) -> None:
        self.toolbox = Toolbox()
        self.graph = None

    async def __aenter__(self) -> "RefundAgent":
        await self.toolbox.__aenter__()
        self.graph = build_graph(self.toolbox.tools)
        return self

    async def __aexit__(self, *exc) -> None:
        await self.toolbox.__aexit__(*exc)

    async def run(
        self,
        message: str,
        customer_email: str,
        *,
        session_id: Optional[str] = None,
        intake_version: Optional[int] = None,
        guardrails: bool = True,
        as_of_date: Optional[str] = None,
        request_id: Optional[str] = None,
        tags: tuple = (),
        public: bool = False,
    ) -> dict:
        request_id = request_id or settings.new_request_id()
        version = intake_version or PROMPTS["refund-intake"]["production"]
        email = customer_email.strip().lower()
        state: RefundState = {
            "request_id": request_id, "customer_email": email, "message": message,
            "as_of_date": as_of_date or settings.AS_OF_DATE, "intake_version": version,
            "guardrails": guardrails, "path": [],
        }
        handler = settings.get_langfuse_handler()
        run_config: RunnableConfig = {
            "recursion_limit": settings.RECURSION_LIMIT,
            "callbacks": [handler] if handler else [],
            "run_name": "refund-gatekeeper-graph",
            "metadata": {"request_id": request_id},
        }
        lf = settings.get_langfuse()
        base_tags = ["refund-agent", f"intake-v{version}",
                     "guardrails-on" if guardrails else "guardrails-off", *tags]
        trace_id = None
        with settings.trace_attributes(
            session_id=session_id or request_id, user_id=email, tags=base_tags,
            trace_name="refund-request", metadata={"request_id": request_id},
        ):
            if lf is None:
                final = await self.graph.ainvoke(state, config=run_config)
            else:
                with lf.start_as_current_observation(
                    name="refund-request", as_type="agent",
                    input={"message": message, "customer_email": email},
                ) as root:
                    if public:  # shareable read-only link, used for the demo video and docs
                        lf.set_current_trace_as_public()
                    final = await self.graph.ainvoke(state, config=run_config)
                    p = final["policy"]
                    decision_tag = "approved" if p["decision"] == "auto_approve" else "escalated"
                    try:  # stamp the outcome on the still-open root observation as well
                        from langfuse import LangfuseOtelSpanAttributes

                        root._otel_span.set_attribute(
                            LangfuseOtelSpanAttributes.TRACE_TAGS,
                            [*base_tags, decision_tag, f"rule:{p['rule_code']}"],
                        )
                    except Exception:
                        pass
                    with settings.trace_attributes(tags=[decision_tag, f"rule:{p['rule_code']}"]):
                        with lf.start_as_current_observation(
                            name="final-decision", as_type="guardrail",
                            input={"order_id": final.get("order_id")},
                            output={k: p[k] for k in ("decision", "rule_code", "refund_amount")},
                        ):
                            pass
                    root.update(output={"decision": p["decision"], "rule_code": p["rule_code"],
                                        "refund_amount": p["refund_amount"], "reply": final.get("reply")})
                    trace_id = root.trace_id
        p = final["policy"]
        return {
            "request_id": request_id,
            "decision": p["decision"],
            "rule_code": p["rule_code"],
            "refund_amount": p["refund_amount"],
            "explanation": p["explanation"],
            "order_id": final.get("order_id"),
            "id_source": final.get("id_source"),
            "intake": final.get("intake"),
            "sql": final.get("sql"),
            "sql_source": final.get("sql_source"),
            "order": final.get("order"),
            "prior_refunds_90d": final.get("prior_refunds_90d"),
            "ticket": final.get("ticket"),
            "reply": final.get("reply"),
            "reply_source": final.get("reply_source"),
            "path": final.get("path"),
            "tools_exposed_by_servers": self.toolbox.exposed,
            "tools_kept_for_agent": sorted(self.toolbox.tools),
            "trace_id": trace_id,
            "trace_url": lf.get_trace_url(trace_id=trace_id) if lf and trace_id else None,
        }
