# Day 9: Production-Ready Support & Policy Workflow

An upgraded customer support and internal policy workflow built with Python, `python-dotenv`, and the `google-genai` SDK using `gemini-3.5-flash-lite`. It extends the Day 7 routing, lookup, and draft-and-review workflow with four production pillars: **Memory**, **Evaluation**, **Observability**, and **Security**, plus rate-limit backoff handling.

## Project Structure

* `day9_workflow_app.py` — Main workflow script, memory store, golden evaluation runner, JSONL trace logger, and security guards.
* `.env` — Local environment file storing `GEMINI_API_KEY` (keep local; do not commit to Git).
* `.env.example` — Template showing required environment variables.
* `company_handbook.txt` — Optional policy source file (falls back to built-in intern leave policy if absent).
* `day9_memory.json` — Persisted long-term facts and rolling conversation summary.
* `day9_eval_results.json` — Output report from the 10-case golden evaluation suite.
* `llm_calls.jsonl` — Append-only JSON Lines call trace log.

## Setup & Execution

1. Install dependencies:
   ```powershell
   pip install google-genai python-dotenv



Production Pillars Implemented
Memory: Combines a bounded short-term turn window (MAX_TURNS = 6) with automated summary folding (fold_history) and a JSON-backed fact store (day9_memory.json) via remember and get_relevant_facts.

Evaluation: Runs GOLDEN_TESTS (10 test cases covering order lookups, intern leave policy, human escalation, unknown order IDs, and prompt injection) through an automated judge and saves results to day9_eval_results.json (10/10 — 100.0%).

Observability: Wraps Gemini calls in traced_llm to record trace_id, timestamp, stage, model, attempt count, status, latency (latency_ms), token usage when returned, and previews in llm_calls.jsonl.

Security & Rate-Limit Resilience: Enforces input length bounds (MAX_INPUT_CHARS = 1000), prompt-injection pattern checks, <user_input> delimiters, secret redaction (mask_secrets), pacing intervals, and retry backoff for 429 quota responses.