import re
from app.rag.ingest import load_and_chunk_text


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_+-]+", text.lower()))


def retrieve_context(
    query: str,
    knowledge_path: str = "data/role_rubric.txt",
    top_k: int = 3,
) -> list[dict]:
    chunks = load_and_chunk_text(knowledge_path)
    if not chunks:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return chunks[:top_k]

    scored: list[tuple[int, dict]] = []
    for chunk in chunks:
        chunk_tokens = _tokenize(chunk["text"])
        overlap_score = len(query_tokens & chunk_tokens)
        scored.append((overlap_score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    matched = [item[1] for item in scored if item[0] > 0]
    return matched[:top_k] if matched else chunks[:top_k]
