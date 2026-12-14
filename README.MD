
# AI Interview Coach

A modular mock-interview practice and evaluation pipeline built with Python and the Google GenAI SDK (`gemini-3.5-flash-lite`).

## Architecture Overview

The codebase follows a single-responsibility structure so each step of a practice turn is isolated, testable, and easy to maintain:

* **Entry Point (`app/main.py`):** Configures environment variables and the Gemini client, runs a practice turn, and outputs the structured result.
* **Orchestrator (`app/workflow.py`):** Coordinates input validation, rubric retrieval, question generation, answer evaluation, output sanitization, session memory updates, and run logging.
* **Guardrails (`app/guardrails.py`):** Validates practice inputs before model calls and sanitizes evaluation outputs to keep scores and fields within expected bounds.
* **RAG Layer (`app/rag/ingest.py`, `app/rag/retriever.py`):** Loads and chunks `data/role_rubric.txt` and retrieves relevant rubric context and source IDs for each turn.
* **Agents (`app/agents/question_agent.py`, `app/agents/evaluator_agent.py`):** Generates rubric-aligned interview questions and grades candidate responses into structured JSON (`score`, `strengths`, `weak_areas`, `feedback`).
* **Memory & Logging (`app/memory.py`, `app/logger.py`):** Persists turn history and recurring weak areas in `data/session_memory.json`, and appends run telemetry to `data/run_logs.jsonl`.

![Architecture Diagram](docs/architecture.png)

## Project Structure

```text
Day 10 ai/
├── app/
│   ├── agents/
│   │   ├── evaluator_agent.py
│   │   └── question_agent.py
│   ├── rag/
│   │   ├── ingest.py
│   │   └── retriever.py
│   ├── guardrails.py
│   ├── logger.py
│   ├── main.py
│   ├── memory.py
│   └── workflow.py
├── data/
│   ├── role_rubric.txt
│   ├── run_logs.jsonl
│   └── session_memory.json
├── docs/
│   └── architecture.png
├── .env.example
└── README.md