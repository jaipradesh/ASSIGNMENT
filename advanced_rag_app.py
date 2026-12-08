import os
import re
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

CHAT_MODEL = "gemini-3.5-flash-lite"
DOC_FILE = "company_handbook.txt"


def load_document(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path.resolve()}")
    return path.read_text(encoding="utf-8")


def chunk_fixed(text: str, chunk_size: int = 320, overlap: int = 60) -> list[dict]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    step = max(1, chunk_size - overlap)
    chunks = []
    for idx, start in enumerate(range(0, len(cleaned), step)):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append({"text": piece, "section": "general", "chunk_index": idx})
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def chunk_by_structure(text: str, max_chars: int = 400, overlap: int = 50) -> list[dict]:
    sections: list[tuple[str, str]] = []
    current_section = "General"
    current_lines: list[str] = []

    header_pattern = re.compile(r"^\[.*?\s*\|\s*(.*?)\]$|^#+\s*(.+)$")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = header_pattern.match(line)
        if match:
            if current_lines:
                sections.append((current_section, "\n".join(current_lines)))
                current_lines = []
            current_section = (match.group(1) or match.group(2) or "Section").strip()
            current_lines.append(line)
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, "\n".join(current_lines)))

    chunks: list[dict] = []
    step = max(1, max_chars - overlap)
    for sec_title, sec_body in sections:
        if len(sec_body) <= max_chars:
            chunks.append(
                {
                    "text": sec_body,
                    "section": sec_title,
                    "chunk_index": len(chunks),
                }
            )
        else:
            for start in range(0, len(sec_body), step):
                part = sec_body[start : start + max_chars].strip()
                if part:
                    chunks.append(
                        {
                            "text": part,
                            "section": sec_title,
                            "chunk_index": len(chunks),
                        }
                    )
                if start + max_chars >= len(sec_body):
                    break
    return chunks


def build_collection(chunks: list[dict], source_name: str, collection_name: str):
    db_client = chromadb.EphemeralClient()
    collection = db_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [f"{collection_name}_{c['chunk_index']}" for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "source": source_name,
            "section": c["section"],
            "chunk_index": c["chunk_index"],
        }
        for c in chunks
    ]
    collection.add(documents=documents, ids=ids, metadatas=metadatas)
    return collection


def retrieve_vector_only(collection, question: str, top_k: int = 3) -> list[dict]:
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        sim = round(1.0 - float(dist), 4)
        hits.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "section": meta.get("section", "General"),
                "chunk_index": meta.get("chunk_index", -1),
                "cosine_similarity": sim,
                "score": sim,
            }
        )
    return hits


def _tokenize(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[a-zA-Z0-9_]+", text) if len(w) > 2}


def retrieve_hybrid(collection, all_chunks: list[dict], question: str, top_k: int = 3) -> list[dict]:
    candidate_k = min(len(all_chunks), max(top_k * 2, 5))
    results = collection.query(
        query_texts=[question],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    q_tokens = _tokenize(question)
    scored: dict[int, dict] = {}

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        idx = int(meta.get("chunk_index", -1))
        cos_sim = 1.0 - float(dist)
        c_tokens = _tokenize(doc)
        kw_overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
        hybrid_score = round((0.75 * cos_sim) + (0.25 * kw_overlap), 4)
        scored[idx] = {
            "text": doc,
            "source": meta.get("source", "unknown"),
            "section": meta.get("section", "General"),
            "chunk_index": idx,
            "cosine_similarity": round(cos_sim, 4),
            "keyword_overlap": round(kw_overlap, 4),
            "score": hybrid_score,
        }

    ranked = sorted(scored.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def generate_answer(question: str, chunks: list[dict]) -> str:
    context_block = "\n\n---\n\n".join(
        f"[Chunk #{c['chunk_index']} | Section: {c['section']} | Source: {c['source']} | Sim: {c['cosine_similarity']}]\n{c['text']}"
        for c in chunks
    )
    system_instruction = (
        "You are a strict document-grounded assistant. "
        "Answer ONLY using the provided CONTEXT chunks. "
        "If the answer is not clearly supported by the CONTEXT, reply with: \"I don't know based on the provided documents.\" "
        "Do not use outside knowledge or guess. "
        "Cite the source and section for each claim."
    )
    prompt = f"CONTEXT:\n{context_block}\n\nQUESTION:\n{question}"

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
        ),
    )
    return (response.text or "").strip()


def compare_before_after(file_path: str | Path, questions: list[str], top_k: int = 3) -> None:
    source_name = Path(file_path).name
    raw_text = load_document(file_path)

    base_chunks = chunk_fixed(raw_text, chunk_size=320, overlap=60)
    base_col = build_collection(base_chunks, source_name, "day4_baseline")

    adv_chunks = chunk_by_structure(raw_text, max_chars=400, overlap=50)
    adv_col = build_collection(adv_chunks, source_name, "day5_advanced")

    print(f"Document: {source_name} | Baseline chunks: {len(base_chunks)} | Advanced chunks: {len(adv_chunks)}")

    for q in questions:
        print(f"\nQUESTION: {q}")

        base_hits = retrieve_vector_only(base_col, q, top_k=top_k)
        base_ans = generate_answer(q, base_hits)
        print(f"  [BEFORE - Day 4] Top sim: {base_hits[0]['cosine_similarity'] if base_hits else 'N/A'} | Answer: {base_ans}")

        adv_hits = retrieve_hybrid(adv_col, adv_chunks, q, top_k=top_k)
        adv_ans = generate_answer(q, adv_hits)
        print(f"  [AFTER  - Day 5] Top sim: {adv_hits[0]['cosine_similarity'] if adv_hits else 'N/A'} (hybrid={adv_hits[0]['score'] if adv_hits else 'N/A'}) | Answer: {adv_ans}")


if __name__ == "__main__":
    eval_questions = [
        "How many paid leave days do interns get and how far ahead must they apply?",
        "What is the daily meal allowance limit for business travel and how soon must receipts be uploaded?",
        "What are the core collaboration hours and are home broadband bills reimbursable?",
        "What is the company policy on parental leave or stock options?",
    ]
    compare_before_after(DOC_FILE, eval_questions, top_k=3)