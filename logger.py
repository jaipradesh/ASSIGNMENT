import json
from datetime import datetime, timezone
from pathlib import Path


def log_practice_turn(
    role: str,
    topic: str,
    score: int,
    guardrail_blocked: bool,
    retrieved_sources: list[str],
    weak_areas: list[str] | None = None,
    log_path: str | Path = "data/run_logs.jsonl",
) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "topic": topic,
        "score": score,
        "guardrail_blocked": guardrail_blocked,
        "retrieved_sources": retrieved_sources or [],
        "weak_areas": weak_areas or [],
    }

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
