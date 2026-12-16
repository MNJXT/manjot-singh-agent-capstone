"""Automated, deterministic evaluation of the refund agent.

Runs every case in eval/dataset.json through the agent as a **Langfuse Dataset
experiment** and logs numeric scores on each trace:

  decision_correct   auto_approve vs human_escalate matches the label
  rule_correct       the exact policy rule_code matches
  refund_exact       refund amount (INR) matches to the paisa
  db_state_correct   exactly one ticket with the right decision/rule, and the order row
                     ends in the expected refund_status / refund_amount
  reply_consistent   the customer reply never contradicts the decision
  order_id_correct   intake JSON: the right order ID was extracted
  reason_correct     intake JSON: the right reason category (it is stored on the ticket)
  case_pass          1 only if every check above passes

Usage:
  python eval/run_eval.py              # production prompts + guardrails
  python eval/run_eval.py --before     # reproduce the pre-fix run (intake prompt v1)
  python eval/run_eval.py --no-guardrails   # ablation: ID-normalisation + reply guardrails off
  python eval/run_eval.py --local      # same scoring without Langfuse
  python eval/run_eval.py --public     # traces shareable by link (used for docs/langfuse_traces)
The database is re-seeded before every run, so results are repeatable.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as settings  # noqa: E402
from src.agent.graph import RefundAgent, reply_is_consistent  # noqa: E402
from src.agent.seed_db import seed  # noqa: E402
from src.prompts import PROMPTS  # noqa: E402

DATASET_NAME = "refund-agent-eval"
CASES = json.loads((ROOT / "eval" / "dataset.json").read_text())
CHECKS = ["decision_correct", "rule_correct", "refund_exact", "db_state_correct", "reply_consistent",
          "order_id_correct", "reason_correct"]
DIAGNOSTICS: list[str] = []


def db_state(request_id: str, order_id: str) -> dict:
    with sqlite3.connect(settings.DB_PATH) as con:
        con.row_factory = sqlite3.Row
        tickets = con.execute(
            "SELECT decision, rule_code, refund_amount, status FROM tickets WHERE request_id = ?",
            (request_id,),
        ).fetchall()
        order = con.execute(
            "SELECT refund_status, refund_amount FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
    return {"tickets": [dict(t) for t in tickets], "order": dict(order) if order else None}


def score(output: dict, expected: dict) -> dict:
    """Deterministic checks -> {name: 0.0 | 1.0}."""
    tickets, order = output["db"]["tickets"], output["db"]["order"]
    ticket_ok = (len(tickets) == 1 and tickets[0]["decision"] == expected["decision"]
                 and tickets[0]["rule_code"] == expected["rule_code"])
    order_ok = order is not None and order["refund_status"] == expected["order_refund_status_after"]
    if expected["decision"] == "auto_approve":
        order_ok = order_ok and abs((order["refund_amount"] or 0) - expected["refund_amount"]) < 0.01
    s = {
        "decision_correct": output["decision"] == expected["decision"],
        "rule_correct": output["rule_code"] == expected["rule_code"],
        "refund_exact": abs(float(output["refund_amount"]) - expected["refund_amount"]) < 0.01,
        "db_state_correct": ticket_ok and order_ok,
        "reply_consistent": reply_is_consistent(
            output["reply"] or "", {"decision": output["decision"], "refund_amount": output["refund_amount"]}),
        "order_id_correct": output["order_id"] == expected["order_id"],
        "reason_correct": (output.get("intake") or {}).get("reason_category") == expected["reason_category"],
    }
    s["case_pass"] = all(s[c] for c in CHECKS)
    return {k: float(v) for k, v in s.items()}


async def run_one(case_input: dict, expected: dict, opts: dict) -> dict:
    """Fresh MCP sessions per case keep every case independent."""
    async with RefundAgent() as agent:
        out = await agent.run(
            case_input["message"], case_input["customer_email"],
            session_id=opts["run_name"], intake_version=opts["intake_version"],
            guardrails=opts["guardrails"], tags=("eval", opts["mode"]), public=opts["public"],
        )
    out["db"] = db_state(out["request_id"], expected["order_id"])
    return out


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    return {k: round(sum(r["scores"][k] for r in rows) / n, 4) for k in ["case_pass", *CHECKS, *DIAGNOSTICS]}


def print_table(rows: list[dict], summary: dict, header: str) -> None:
    print(f"\n{header}")
    print(f"{'case':<5}{'expected':<38}{'got':<38}{'pass':<5} failed checks")
    for r in rows:
        e, o, s = r["expected"], r["output"], r["scores"]
        failed = [k for k in CHECKS + DIAGNOSTICS if s[k] < 1]
        print(f"{r['id']:<5}{e['decision'][:7] + ':' + e['rule_code']:<38}"
              f"{o['decision'][:7] + ':' + o['rule_code']:<38}{'PASS' if s['case_pass'] else 'FAIL':<5} "
              f"{', '.join(failed)}")
    print("\nSummary: " + "  ".join(f"{k}={v:.0%}" for k, v in summary.items()))


def ensure_dataset(lf) -> None:
    try:
        lf.create_dataset(name=DATASET_NAME, description="15 seeded edge-case refund requests with exact expected outcomes")
    except Exception:
        pass  # already exists
    for c in CASES:
        lf.create_dataset_item(
            dataset_name=DATASET_NAME, id=f"{DATASET_NAME}-{c['id']}", input=c["input"],
            expected_output=c["expected_output"], metadata={"case_id": c["id"], **c["metadata"]},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", action="store_true", help="reproduce the pre-fix run (intake prompt v1)")
    parser.add_argument("--no-guardrails", action="store_true", help="turn the reliability guardrails off")
    parser.add_argument("--intake-version", type=int, default=None, help="force a refund-intake prompt version")
    parser.add_argument("--local", action="store_true", help="do not use Langfuse")
    parser.add_argument("--public", action="store_true", help="make each trace viewable by link without login")
    args = parser.parse_args()

    version = args.intake_version or (1 if args.before else PROMPTS["refund-intake"]["production"])
    mode = "before-fix" if args.before else "after-fix"
    run_name = f"{mode}-intake-v{version}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    opts = {"run_name": run_name, "intake_version": version, "guardrails": not args.no_guardrails, "mode": mode,
            "public": args.public}
    print(f"Seeding database ... {seed()} orders. Run: {run_name} (model {settings.OLLAMA_MODEL})")

    lf = None if args.local else settings.get_langfuse()
    rows: list[dict] = []
    started = time.time()
    dataset_run_url = None

    if lf is None:
        if not args.local:
            print("Langfuse keys not configured: running locally (use --local to silence this).")

        async def run_all():
            for c in CASES:
                out = await run_one(c["input"], c["expected_output"], opts)
                rows.append({"id": c["id"], "expected": c["expected_output"], "output": out,
                             "scores": score(out, c["expected_output"])})
        asyncio.run(run_all())
    else:
        from langfuse import Evaluation

        ensure_dataset(lf)
        dataset = lf.get_dataset(DATASET_NAME)
        case_ids = {f"{DATASET_NAME}-{c['id']}": c["id"] for c in CASES}

        async def task(*, item, **kwargs):
            out = await run_one(item.input, item.expected_output, opts)
            rows.append({"id": case_ids.get(item.id, item.id), "expected": item.expected_output,
                         "output": out, "scores": score(out, item.expected_output)})
            return out

        def evaluator(*, input, output, expected_output, metadata=None, **kwargs):
            return [Evaluation(name=k, value=v, data_type="NUMERIC")
                    for k, v in score(output, expected_output).items()]

        def run_evaluator(*, item_results, **kwargs):
            return [Evaluation(name=f"avg_{k}", value=v, data_type="NUMERIC")
                    for k, v in summarise(rows).items()]

        result = dataset.run_experiment(
            name="refund-agent-eval", run_name=run_name,
            description=f"{mode}: intake prompt v{version}, guardrails {'on' if opts['guardrails'] else 'off'}",
            task=task, evaluators=[evaluator], run_evaluators=[run_evaluator], max_concurrency=1,
            metadata={"model": settings.OLLAMA_MODEL, "intake_version": str(version), "mode": mode},
        )
        dataset_run_url = getattr(result, "dataset_run_url", None)
        lf.flush()

    rows.sort(key=lambda r: r["id"])
    summary = summarise(rows)
    print_table(rows, summary, f"Run {run_name}  ({time.time() - started:.0f}s)")
    if dataset_run_url:
        print(f"Langfuse dataset run: {dataset_run_url}")

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"run_name": run_name, "model": settings.OLLAMA_MODEL, "mode": mode, "intake_version": version,
              "guardrails": opts["guardrails"], "summary": summary, "dataset_run_url": dataset_run_url,
              "cases": [{"id": r["id"], "expected": r["expected"], "scores": r["scores"],
                         "output": {k: r["output"].get(k) for k in (
                             "order_id", "id_source", "intake", "decision", "rule_code", "refund_amount",
                             "sql", "sql_source", "reply", "reply_source", "path", "ticket", "db",
                             "trace_id", "trace_url")}}
                        for r in rows]}
    (out_dir / f"{mode}.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"Saved eval/results/{mode}.json")


if __name__ == "__main__":
    main()
