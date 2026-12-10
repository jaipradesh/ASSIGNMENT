# Day 7: AI Agent Orchestration & Workflow Design

A stateful, multi-step customer-support workflow built with **LangGraph** and **Gemini (`gemini-3.5-flash-lite`)**, featuring explicit state tracking, conditional routing, an evaluator-retry loop, and human escalation/fallback handling.

---

## Workflow Diagram

```text
                        +---------+
                        |  START  |
                        +----+----+
                             |
                             v
                     +---------------+
                     |   classify    |  (order | policy | other)
                     +-------+-------+
                             |
         +-------------------+-------------------+
         | category == "order"                   | category == "policy"
         v                                       v
  +--------------+                       +---------------+
  | lookup_order |                       | lookup_policy |
  +------+-------+                       +-------+-------+
         |                                       |
         +-------------------+-------------------+
                             |
                             v
                     +---------------+
                     |  draft_reply  |
                     +-------+-------+
                             |
                             v
                     +---------------+
                     | review_reply  |  (pass | retry | escalate)
                     +-------+-------+
                             |
             +---------------+---------------+
             | decision == "retry"           | decision == "escalate"
             | (retries <= max_retries)      | (or max_retries exceeded)
             v                               v
         draft_reply                   +---------------+
                                       |   escalate    |
                                       +-------+-------+
                                               |
       +---------------------------------------+
       | decision == "pass"
       v
  +---------+
  |   END   |
  +---------+



  Nodes, State & Error Handling

    State (TicketState): Tracks ticket, category, lookup_result, error, draft, review_feedback, decision, retries, max_retries, final_response, and trace.

    Nodes:

     classify — Classifies incoming tickets (order, policy, or other) with output validation.

     lookup_order — Looks up ORD-xxx records and handles missing IDs cleanly without crashing.

     lookup_policy — Loads company_handbook.txt with a fallback message if missing.

     draft_reply — Drafts a grounded response incorporating any reviewer feedback.

     review_reply — Evaluates the draft and routes to pass (END), retry (draft_reply), or escalate.

     escalate — Provides a safe human handoff when out of scope or when retries are exhausted.

Error & Loop Safety: Uses exponential backoff retries (1s, 2s, 4s) for Gemini calls, capped max_retries (2) to prevent infinite loops, and non-crashing fallbacks/escalations so every path terminates cleanly.