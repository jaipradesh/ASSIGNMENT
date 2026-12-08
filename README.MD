# Day 5: Advanced RAG & Hybrid Retrieval

Upgraded RAG pipeline using **Google GenAI (`gemini-3.5-flash-lite`)** and **ChromaDB** (`hnsw:space="cosine"`), improving on the Day 4 baseline with **structure-aware chunking**, **section metadata**, and **hybrid retrieval** (cosine similarity + keyword token overlap).

---

## Architecture

```text
company_handbook.txt
   ├──► [Day 4 Baseline] Fixed Chunking (320 chars) ──► Cosine Vector Search ──────────────────┐
   │                                                                                           ├──► Gemini 3.5 Flash-Lite
   └──► [Day 5 Advanced] Structure-Aware Chunking ───► Hybrid Search (0.75 Cos + 0.25 Keyword) ┘    (Grounded + Citations)


   Key Upgrades (Day 4 vs. Day 5)
Structure-Aware Chunking (chunk_by_structure): Groups lines under section headers (Section 1, Section 2, Section 3) instead of slicing mid-sentence every 320 characters.

Section Metadata Tagging: Attaches source, section, and chunk_index to every chunk in ChromaDB for accurate citations.

Hybrid Retrieval (retrieve_hybrid): Combines dense cosine similarity (1 - distance) with lexical token overlap:hybrid_score = 0.75 * cosine_similarity + 0.25 * keyword_overlap

Strict Grounding (generate_answer): Uses temperature=0.1 and abstains with "I don't know based on the provided documents." when unsupported.


## Before (Day 4) vs. After (Day 5) vs. Alone

| Aspect | Before (Day 4 Baseline) | After (Day 5 Advanced) | Alone (How Each Works on Its Own) |
| :--- | :--- | :--- | :--- |
| **Chunking** | Fixed 320-char slices (`60` overlap) | Structure-aware section chunks (`400` max, `50` overlap) | Fixed splits blindly by length; structure-aware keeps headings/sections intact |
| **Metadata** | Generic `section="general"` | Exact `section`, `source`, and `chunk_index` | Generic tags lose policy context; section tags preserve exact citations |
| **Retrieval** | Pure vector cosine similarity (`top_k=3`) | Hybrid (`0.75 * cosine_sim + 0.25 * kw_overlap`) | Vector catches meaning/paraphrases; keyword catches exact terms/rules |
| **Stress Test (Q3)** | `0.4903` top cosine similarity | `0.6014` sim / `0.6783` hybrid (`+0.1880` gain) | Shows how hybrid + section metadata boosts multi-section queries |
| **Out-of-Scope (Q4)** | `0.3441` sim -> `"I don't know..."` | `0.3171` sim / `0.3316` hybrid -> `"I don't know..."` | Both abstain cleanly at low similarity without hallucinating |