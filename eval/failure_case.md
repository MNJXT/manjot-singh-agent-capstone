# Failure → fix: the intake step filed 4 of 15 tickets under the wrong reason

| | |
|---|---|
| **Caught by** | the deterministic `reason_correct` score in Langfuse Dataset run [`before-fix-intake-v1`](https://cloud.langfuse.com/project/cmxq0bjht01p3ad0g8f8515wo/experiments/results?baseline=ce94182c4a4905c8) |
| **Root cause** | prompt `refund-intake` **v1** listed category names without definitions |
| **Fix** | prompt `refund-intake` **v2** (definitions + tie-breakers), versioned in Langfuse Prompt Management |
| **Verified by** | Langfuse Dataset run [`after-fix-intake-v2`](https://cloud.langfuse.com/project/cmxq0bjht01p3ad0g8f8515wo/experiments/results?baseline=711a2b1fe2a5f109): **15/15** |
| **Public traces** | the links below open **without a Langfuse login**. The header's total duration also counts a small `share-public-link` span added afterwards to publish the trace; the run's own time is on the `refund-request` span |
| **Reproduce** | `python eval/run_eval.py --before` (v1) and `python eval/run_eval.py` (v2). Runs are deterministic (temperature 0, seed 42); v1 fails the same 4 cases every time |

## 1. Symptom

The first evaluation run scored **case_pass 11/15 (73%)**. Every money decision was right
(decision, rule, refund amount and DB state all 100%), because the deterministic policy gate did its
job. But `reason_correct` was only **73%**:

| Case | Customer message | v1 `reason_category` | Expected |
|---|---|---|---|
| C06 | "My running shoes (ORD-1006) are taking forever to arrive. Cancel it and refund me." | `not_as_described` ❌ | `other` |
| C07 | "Please refund ORD-1007, I never received the watch strap." | `wrong_item` ❌ | `other` |
| C10 | "I want to return the hoodie from ORD-1010, it's the wrong size." | `wrong_item` ❌ | `size_fit` |
| C11 | "My new laptop (ORD-1011) has dead pixels on the screen. Refund the full amount." | `damaged` ❌ | `defective` |

## 2. Why it matters

* `reason_category` is **persisted on the ticket** (`tickets.reason_category`): specialists triage the
  escalation queue by it. "Wrong size" filed as `wrong_item` blames the warehouse for a customer's sizing
  choice; a non-delivery filed as `not_as_described` goes to the wrong team.
* It **drives money**: change-of-mind refunds deduct a Rs 99 fee, so confusing `changed_mind` with
  another reason would over- or under-refund the customer.
* It was **silent**: the decision and the reply looked fine. Only the JSON-level score exposed it, which
  is why the eval scores the intake JSON and the database state, not just the final decision.

## 3. Root cause, read from the trace

In the **before** trace of C10 ([open in Langfuse](https://cloud.langfuse.com/project/cmxq0bjht01p3ad0g8f8515wo/traces/3cae8b720e9ab5dfd49253065fd76180)),
the `ChatOllama` generation under `intake → llm:intake` is linked to prompt **`refund-intake` v1**
(162 input tokens) and returned:

```json
{"reason_category": "wrong_item", "reason_summary": "Wrong size hoodie", "order_id": "ORD-1010"}
```

The model understood the complaint (its own summary says "Wrong size"), but v1 gave it seven bare
labels and no meanings. The 4B model matched the surface word **"wrong"** to `wrong_item`. The same
pattern explains the rest: "dead pixels" sounds like damage → `damaged`; late or missing deliveries had no
obvious label, so they landed on the nearest-sounding one.

## 4. Fix

Prompt **v2** ([`src/prompts.py`](../src/prompts.py), Langfuse Prompt Management `refund-intake`
version 2, labels `v2` + `production`):

* a one-line definition for every category (for example *defective = does not work properly: stopped
  working, will not charge, dead pixels…*),
* three tie-breakers for the confusions the eval found: "wrong size / doesn't fit" → `size_fit`, never
  `wrong_item`; malfunction → `defective`, not `damaged`; not arrived yet → `other`,
* an explicit "write the ID as ORD-1234" rule.

No code, policy or scoring change. The only difference between the two runs is the prompt version, so
the improvement is attributable to the fix.

## 5. Before / after trace comparison (case C10)

| | Before (prompt v1) | After (prompt v2) |
|---|---|---|
| Langfuse trace | [3cae8b72…](https://cloud.langfuse.com/project/cmxq0bjht01p3ad0g8f8515wo/traces/3cae8b720e9ab5dfd49253065fd76180) | [3d260815…](https://cloud.langfuse.com/project/cmxq0bjht01p3ad0g8f8515wo/traces/3d26081561413e4c0eedbfe9e5dacfa4) |
| Prompt linked to the intake generation | `refund-intake` v1 | `refund-intake` v2 |
| Intake generation: tokens in / out | 162 / 35 | 382 / 35 |
| Intake generation latency | 503 ms | 455 ms |
| Intake JSON `reason_category` | `wrong_item` ❌ | `size_fit` ✅ |
| Ticket row `reason_category` (DB state) | `wrong_item` | `size_fit` |
| Decision / rule (policy gate) | `human_escalate` / `final_sale_item` | unchanged |
| Trace scores | `reason_correct` 0, `case_pass` 0 | all 8 scores = 1 |
| Whole agent run | 3,377 ms, 618 / 147 tokens | 1,778 ms, 838 / 147 tokens |

Exported trace trees and observations: [`docs/langfuse_traces/before-fix_C10.json`](../docs/langfuse_traces/before-fix_C10.json),
[`after-fix_C10.json`](../docs/langfuse_traces/after-fix_C10.json) (C11 is exported too). Index:
[`docs/langfuse_traces/README.md`](../docs/langfuse_traces/README.md).

## 6. Result

| Run | Intake prompt | case_pass | reason_correct | decision · rule · refund · DB state · reply · order ID |
|---|---|---|---|---|
| `before-fix` | v1 | 11/15 (73%) | 73% | 100% each |
| `after-fix` | v2 | **15/15 (100%)** | **100%** | 100% each (no regressions) |

Cost of the fix: **+220 input tokens** per request on the intake call (162 → 382), with no measurable
latency change on CPU. Held-out check on a message that is not in the dataset (Hinglish:
*"Mera yoga mat ORD-1016 bahut patla hai, photo jaisa nahi hai"*): `not_as_described`, approved Rs 899. ✅

## 7. Lessons

1. **Score the model's structured output, not only the final answer.** The decision was right in all 15
   cases; the defect lived in a JSON field that is written to the database.
2. **Small models need label definitions and contrastive tie-breakers.** Bare label names invite
   surface-word matching ("wrong size" → `wrong_item`).
3. **Version prompts.** The fix is a new Langfuse prompt version (`v1` kept, `production` moved to `v2`),
   so it is auditable, reproducible (`--before`) and reversible.
4. **Overfitting risk:** the tie-breakers were written after seeing the failures, so they are phrased as
   general definitions, and a held-out message was checked. The next step would be a larger held-out set.
