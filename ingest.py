from pathlib import Path


def load_and_chunk_text(
    file_path: str | Path,
    chunk_size: int = 450,
    overlap: int = 80,
) -> list[dict]:
    path = Path(file_path)
    if not path.exists():
        return []

    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    normalized = " ".join(raw_text.split())
    chunks: list[dict] = []
    step = max(1, chunk_size - overlap)
    start = 0
    idx = 0

    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(
                {
                    "id": f"{path.name}#chunk_{idx}",
                    "source": str(path),
                    "text": piece,
                }
            )
            idx += 1
        if end >= len(normalized):
            break
        start += step

    return chunks
