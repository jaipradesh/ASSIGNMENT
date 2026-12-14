from google import genai
from app.agents.evaluator_agent import evaluate_answer
from app.agents.question_agent import generate_question
from app.guardrails import sanitize_evaluation_output, validate_practice_inputs
from app.logger import log_practice_turn
from app.memory import record_practice_turn
from app.rag.retriever import retrieve_context


def run_practice_turn(
    client: genai.Client,
    model: str,
    role: str,
    topic: str,
    candidate_answer: str,
    previous_question: str = "",
    knowledge_path: str = "data/role_rubric.txt",
    memory_path: str = "data/session_memory.json",
    log_path: str = "data/run_logs.jsonl",
) -> dict:
    is_valid, reason, cleaned = validate_practice_inputs(
        role=role,
        topic=topic,
        candidate_answer=candidate_answer,
    )
    clean_role = cleaned["role"]
    clean_topic = cleaned["topic"]
    clean_answer = cleaned["candidate_answer"]

    if not is_valid:
        evaluation = {
            "score": 0,
            "topic": clean_topic,
            "strengths": [],
            "weak_areas": [clean_topic],
            "feedback": reason,
        }
        log_practice_turn(
            role=clean_role,
            topic=clean_topic,
            score=0,
            guardrail_blocked=True,
            retrieved_sources=[],
            weak_areas=evaluation["weak_areas"],
            log_path=log_path,
        )
        return {
            "role": clean_role,
            "topic": clean_topic,
            "retrieved_sources": [],
            "question": "",
            "answer": clean_answer,
            "guardrail_blocked": True,
            "guardrail_reason": reason,
            "evaluation": evaluation,
        }

    retrieved = retrieve_context(
        query=f"{clean_role} {clean_topic} {clean_answer}",
        knowledge_path=knowledge_path,
        top_k=3,
    )
    context_text = "\n\n".join(item["text"] for item in retrieved)
    retrieved_ids = [item["id"] for item in retrieved]

    question = generate_question(
        client=client,
        model=model,
        role=clean_role,
        topic=clean_topic,
        context=context_text,
        previous_question=previous_question,
    )
    raw_evaluation = evaluate_answer(
        client=client,
        model=model,
        role=clean_role,
        topic=clean_topic,
        question=question,
        answer=clean_answer,
        context=context_text,
    )
    evaluation = sanitize_evaluation_output(raw_evaluation, fallback_topic=clean_topic)

    memory_summary = record_practice_turn(
        role=clean_role,
        topic=clean_topic,
        score=evaluation["score"],
        weak_areas=evaluation["weak_areas"],
        memory_path=memory_path,
    )

    log_practice_turn(
        role=clean_role,
        topic=clean_topic,
        score=evaluation["score"],
        guardrail_blocked=False,
        retrieved_sources=retrieved_ids,
        weak_areas=evaluation["weak_areas"],
        log_path=log_path,
    )

    return {
        "role": clean_role,
        "topic": clean_topic,
        "retrieved_sources": retrieved_ids,
        "question": question,
        "answer": clean_answer,
        "guardrail_blocked": False,
        "evaluation": evaluation,
        "memory_summary": memory_summary,
    }
