# Day 8: Multi-Agent Systems & Hierarchical Orchestration

A coordinated multi-agent pipeline (`Researcher` -> `Analyst` -> `Reviewer` -> `Writer`) built in Python using **`google-genai`** (`gemini-3.5-flash-lite`) and **`python-dotenv`**. Agents exchange structured JSON handoffs with explicit retry caps, total step limits, and per-step trace logging.

---

## Architecture Diagram

```text
                      +-----------------------+
                      |     Topic Input       |
                      | ("EV adoption in India")|
                      +-----------+-----------+
                                  |
                                  v
                      +-----------------------+
                      |   1. Researcher Agent |  -> JSON: facts (claim, source)
                      +-----------+-----------+
                                  |  (structured handoff + goal)
                                  v
                      +-----------------------+
                      |    2. Analyst Agent   |  -> JSON: trends, risks, opportunities
                      +-----------+-----------+
                                  |  (structured handoff + goal)
                                  v
                      +-----------------------+
                      |   3. Reviewer Agent   |  -> JSON: PASS / FAIL + feedback
                      +-----+-----------+-----+
                            |           |
           (FAIL & retries  |           | (PASS or max retries
            < max_retries)  |           |  reached)
                            v           v
                   (retry loop)   +-----------------------+
                            +---->|    4. Writer Agent    |  -> ~200-word manager summary
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |    Final Report +     |
                                  |   Agent Trace Log     |
                                  +-----------------------+

Agent Responsibilities
Researcher

 Role: Gather key facts and source labels for the topic without inventing data.

 Tools: None (prompt/context).

 Output Contract: JSON {"facts": [{"claim": "...", "source": "..."}]}.

Analyst

 Role: Derive trends, risks, and opportunities grounded strictly in provided facts.

 Tools: None.

 Output Contract: JSON {"trends": [...], "risks": [...], "opportunities": [...]}.

Reviewer

 Role: Verify coverage and alignment with facts and decide whether to pass or revise.
 
 Tools: None.

 Output Contract: JSON {"status": "PASS" | "FAIL", "feedback": "..."}.

Writer

 Role: Write a clear ~200-word executive summary for a manager.

 Tools: None.

 Output Contract: Concise ~200-word executive summary.

Communication & Reliability Guardrails
Structured JSON Handoffs: Agents exchange parsed JSON dictionaries rather than free-form prose while retaining the original topic/goal so context is not lost.

Loop & Step Caps: Bounded by max_retries (2) and max_steps (8) to prevent infinite loops or runaway token usage.

Error Handling & Logging: Transient API errors use retry with backoff, JSON parsing strips code fences cleanly with safe fallbacks, and every step logs its progress ([Step X/8]).

SAMPLE OUTPUT:

[Step 1/8] Researcher: Returned 5 fact item(s).
[Step 2/8] Analyst: Run 1: 2 trends, 0 risks, 3 opportunities.
[Step 3/8] Reviewer: PASS - The analysis correctly categorizes trends and opportunities based entirely on the provided facts.
[Step 4/8] Writer: Executive summary ready.

--- EXECUTIVE SUMMARY ---
<Generated (~200 EV India adoption executive in summary words)>