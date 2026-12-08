# Day 4 Assignment: RAG Fundamentals & Core Architecture

## Overview
This project implements an end-to-end Retrieval-Augmented Generation (RAG) pipeline in Python using `google-genai` (`gemini-3.5-flash-lite`) and `chromadb`. Document text is stored in an external file (`company_handbook.txt`) and passed by filename, with **Phase 1 (Indexing)** separated from **Phase 2 (Querying)** and retrieval scores converted to a `-1` to `1` cosine similarity scale.

## Architecture Diagram

```text
PHASE 1 · INDEXING (ONCE)
[company_handbook.txt]
        │
        ▼
  load_document()
        │
        ▼
  chunk_text() ──► overlapping text chunks + metadata
        │
        ▼
  build_vector_db() ──► ChromaDB (hnsw:space="cosine", embeddings + docs + metadata)


PHASE 2 · QUERYING (PER QUESTION)
[User Question]
        │
        ▼
  retrieve_chunks() ──► Top-K nearest chunks from ChromaDB
        │               cosine_similarity = round(1.0 - distance, 4)   # scale: -1 to 1
        ▼
  generate_grounded_answer() ──► Context-stuffed prompt ─► gemini-3.5-flash-lite
        │
        ▼
  [Grounded Answer with Citations]  OR  ["I don't know based on the provided documents."]
```

## Project Structure
```text
day 4 ai/
├── rag_app.py
├── company_handbook.txt
├── README.md
├── .env              # Not committed (contains GEMINI_API_KEY)
└── screenshots/
    ├── run_1_in_scope.png
    └── run_2_out_of_scope.png
```

## Setup & Run
1. Install dependencies:
   ```bash
   pip install google-genai python-dotenv chromadb
   ```
2. Add your API key to `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Run the RAG pipeline:
   ```bash
   python rag_app.py
   ```

## Pipeline Breakdown & Rubric Alignment
* **Modular Pipeline:** `load_document()`, `chunk_text()`, and `build_vector_db()` handle offline indexing, while `retrieve_chunks()`, `generate_grounded_answer()`, and `run_rag_from_file()` handle querying.
* **Cosine Similarity (`-1` to `1`):** ChromaDB is configured with `metadata={"hnsw:space": "cosine"}` and converts cosine distance (`dist`) to similarity via `1.0 - float(dist)`.
* **Grounded Responses & Guardrails:** System instructions restrict `gemini-3.5-flash-lite` to the retrieved context chunks, require source labels on answers, and return `"I don't know based on the provided documents."` when information is missing.

## Execution & Test Results
* **In-scope questions:** Retrieves top-$k$ chunks from `company_handbook.txt` with cosine similarity scores and cites the relevant policy sections.
* **Out-of-scope question:** Returns `"I don't know based on the provided documents."` instead of guessing from outside knowledge.
* **Screenshots:**
  ![In-Scope Retrieval & Answer](screenshots/run_1_in_scope.png)
  ![Out-of-Scope Guardrail](screenshots/run_2_out_of_scope.png)




  flowchart LR
    subgraph P1["Phase 1: Indexing (Run Once)"]
        DOC["External Document<br/>(company_handbook.txt)"] --> LOAD["load_document()"]
        LOAD --> CHUNK["chunk_text()<br/>(chunk_size & overlap)"]
        CHUNK --> VDB[("ChromaDB Collection<br/>hnsw:space = cosine<br/>Vectors + Metadata")]
    end

    subgraph P2["Phase 2: Querying (Per Question)"]
        Q["User Question"] --> RET["retrieve_chunks()<br/>Top-K Query &<br/>sim = 1 - distance (-1 to 1)"]
        VDB --> RET
        RET --> AUG["Augment Prompt<br/>Context Chunks + Question"]
        AUG --> GEN["generate_grounded_answer()<br/>gemini-3.5-flash-lite<br/>(Strict Context + Citations)"]
        GEN --> ANS["Grounded Answer or<br/>'I don't know...'"]
    end