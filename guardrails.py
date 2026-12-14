def validate_practice_inputs(
    role: str,
    topic: str,
    candidate_answer: str,
) -> tuple[bool, str, dict]:
    clean_role = (role or "").strip()
    clean_topic = (topic or "").strip()
    clean_answer = (candidate_answer or "").strip()

    cleaned = {
        "role": clean_role or "Junior AI Engineer",
        "topic": clean_topic or "General AI Engineering",
        "candidate_answer": clean_answer,
    }

    if not clean_answer:
        return (
            False,
            "Candidate answer is empty. Provide a response before evaluating.",
            cleaned,
        )

    if len(clean_answer) < 10:
        return (
            False,
            "Candidate answer is too short to evaluate meaningfully (minimum 10 characters).",
            cleaned,
        )

    return True, "", cleaned


def sanitize_evaluation_output(evaluation: object, fallback_topic: str) -> dict:
    if not isinstance(evaluation, dict):
        return {
            "score": 0,
            "topic": fallback_topic,
            "strengths": [],
            "weak_areas": [fallback_topic],
            "feedback": "Invalid evaluation format returned by evaluator.",
        }

    raw_score = evaluation.get("score", 0)
    try:
        score = int(raw_score)
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(10, score))

    topic = str(evaluation.get("topic") or fallback_topic).strip() or fallback_topic

    strengths_raw = evaluation.get("strengths", [])
    strengths = (
        [str(s).strip() for s in strengths_raw if str(s).strip()]
        if isinstance(strengths_raw, list)
        else []
    )

    weak_raw = evaluation.get("weak_areas", [])
    weak_areas = (
        [str(w).strip() for w in weak_raw if str(w).strip()]
        if isinstance(weak_raw, list)
        else []
    )

    feedback = str(evaluation.get("feedback") or "").strip()
    if not feedback:
        feedback = "No feedback provided."

    return {
        "score": score,
        "topic": topic,
        "strengths": strengths,
        "weak_areas": weak_areas,
        "feedback": feedback,
    }
