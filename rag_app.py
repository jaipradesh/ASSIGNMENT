import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

CHAT_MODEL = "gemini-3.5-flash-lite"
DOC_FILE = "company_handbook.txt"  # <-- Change this filename whenever you swap documents

SYSTEM_INSTRUCTION = (
    "You are a strict document-grounded assistant. "
    "Answer ONLY using the provided CONTEXT chunks. "
    "If the answer is not clearly supported by the CONTEXT, reply with: \"I don't know based on the provided documents.\" "
    "Do not use outside knowledge or guess. "
    "Cite the source label from each chunk you use."
)


def load_document(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path.resolve()}")
    return path.read_text(encoding="utf-8")


def chunk_text(text: str, chunk_size: int = 320, overlap: int = 60) -> list[str]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def build_vector_db(chunks: list[str], source_name: str, collection_name: str = "day4_rag_docs"):
    db_client = chromadb.EphemeralClient()
    collection = db_client.get_or_create_collection(name=collection_name)

    ids = [f"{source_name}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]

    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    return collection


def retrieve_chunks(collection, question: str, top_k: int = 3) -> list[dict]:
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", -1),
                "distance": round(float(dist), 4),
            }
        )
    return retrieved


def generate_grounded_answer(question: str, chunks: list[dict]) -> str:
    context_block = "\n\n---\n\n".join(
        f"[Chunk #{c['chunk_index']} | Source: {c['source']} | Distance: {c['distance']}]\n{c['text']}"
        for c in chunks
    )
    prompt = f"CONTEXT:\n{context_block}\n\nQUESTION:\n{question}"

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
        ),
    )
    return (response.text or "").strip()


def run_rag_from_file(file_path: str | Path, questions: list[str], top_k: int = 3) -> None:
    source_name = Path(file_path).name

    # Phase 1: Indexing (Load -> Chunk -> Embed & Store in Vector DB)
    raw_text = load_document(file_path)
    doc_chunks = chunk_text(raw_text, chunk_size=320, overlap=60)
    collection = build_vector_db(doc_chunks, source_name=source_name)
    print(f"Loaded '{source_name}' and indexed {len(doc_chunks)} chunks.")

    # Phase 2: Querying (Retrieve -> Augment -> Generate)
    for question in questions:
        print(f"\nQUESTION: {question}")
        hits = retrieve_chunks(collection, question=question, top_k=top_k)
        print(f"[RETRIEVE] Top {len(hits)} chunks:")
        for h in hits:
            print(f"  - Chunk #{h['chunk_index']} (dist={h['distance']}): {h['text'][:90]}...")

        answer = generate_grounded_answer(question, hits)
        print(f"[ANSWER] {answer}")


if __name__ == "__main__":
    test_questions = [
        "How many paid leave days do interns get and how far ahead must they apply?",
        "What is the daily meal allowance limit for business travel?",
        "What is the company policy on parental leave or stock options?",
    ]
    run_rag_from_file(DOC_FILE, test_questions, top_k=3)