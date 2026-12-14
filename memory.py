import json
from datetime import datetime, timezone
from pathlib import Path


def record_practice_turn(
    role: str,
    topic: str,
    score: int,
    weak_areas: list[str],
    memory_path: str | Path = "data/session_memory.json",
) -> dict:
    path = Path(memory_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {"history": []}
    else:
        data = {"history": []}

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "topic": topic,
        "score": score,
        "weak_areas": weak_areas or [],
    }
    data.setdefault("history", []).append(entry)

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return get_weak_area_summary(memory_path=path)


def get_weak_area_summary(memory_path: str | Path = "data/session_memory.json") -> dict:
    path = Path(memory_path)
    if not path.exists():
        return {"total_turns": 0, "top_weak_areas": []}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"total_turns": 0, "top_weak_areas": []}

    history = data.get("history", [])
    counts: dict[str, int] = {}
    for item in history:
        for area in item.get("weak_areas", []):
            key = str(area).strip()
            if key:
                counts[key] = counts.get(key, 0) + 1

    ranked = sorted(counts.items(), key=lambda pair: pair[1], reverse=True)
    return {
        "total_turns": len(history),
        "top_weak_areas": [{"area": k, "count": v} for k, v in ranked[:5]],
    }
