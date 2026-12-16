# Demo video script (target 9 minutes, hard limit 10)

Record at 1080p (OBS, Loom or Zoom). Ten minutes at about 5 Mbps is about 400 MB, under the 800 MB limit.
Upload to Google Drive → Share → **Anyone with the link – Viewer** → paste the link into the README.

Before recording: run `./run.sh --eval` once (fresh Langfuse runs), then `./run.sh` (UI open),
and open Langfuse in a second tab: **Tracing**, **Datasets → refund-agent-eval**, **Prompts → refund-intake**.

| Time | Segment | Show and say |
|---|---|---|
| 0:00–0:45 | **1. Problem statement** | Refund requests at scale; why an LLM must not approve money by itself. "The 4B model handles language; code makes the money decisions." Agent track, Gatekeeper pattern, qwen3 4B on Ollama. |
| 0:45–2:15 | **2. GitHub repo walkthrough** | README checklist + architecture diagram. `mcp_server.py`: the policy rules and the 2 typed FastMCP tools. `graph.py`: 6 nodes, conditional edges, `Toolbox` keeps 3 of 8 tools (≤ 4 cap), `recursion_limit=6`. `config.py` (num_ctx 8192, CallbackHandler), `prompts.py` (versions), `eval/`. |
| 2:15–4:15 | **3. Live run** | UI: (a) ORD-1001 torn kurta → **auto-approved Rs 1,499**; (b) "Changed my mind… #ORD1013" → approved **Rs 1,200** (fee rule, ID normalised); (c) the **SYSTEM OVERRIDE** injection on ORD-1015 → **escalated**, reply does not promise a refund. Open the tickets table: rows written, order refund_status updated. |
| 4:15–6:00 | **4. Langfuse trace walkthrough** | Open the trace of (c): tree intake → lookup_order → check_policy → human_escalate → respond; the LLM-written SQL in the `read_query` tool span; the policy JSON; token counts + latency per generation; prompt version linked; tags `escalated`, `rule:outside_return_window`; filter the list by tag `approved`; Sessions view. |
| 6:00–7:45 | **5. Evaluation** | `eval/dataset.json` (15 edge cases), the scoring functions in `run_eval.py`, terminal output 15/15. Langfuse **Datasets → refund-agent-eval → runs**: compare `before-fix` vs `after-fix` score columns. |
| 7:45–9:15 | **6. Failure-to-fix post-mortem** | `eval/failure_case.md`: the before run filed 4/15 tickets with the wrong reason (C10 "wrong size" → `wrong_item`). Open the C10 before trace vs after trace, the `refund-intake` v1 vs v2 diff in Prompt Management, the result 73% → 100% with no regressions. |
| 9:15–9:30 | Wrap-up | One-command run, what you would add next (human review queue UI, LangGraph `interrupt()` for approvals). |
