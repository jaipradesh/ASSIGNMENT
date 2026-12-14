import json
from google import genai
from google.genai import types


def evaluate_answer(
    client: genai.Client,
    model: str,
    role: str,
    topic: str,
    question: str,
    answer: str,
    context: str = "",
) -> dict:
    prompt = f"""
You are a strict, constructive technical/behavioral interviewer for a {role} role.
Topic: {topic}
Question: {question}
Candidate Answer: {answer}

Reference Rubric / Expectations:
{context or "No external rubric provided."}

Score the answer from 1 to 10 against the rubric expectations and provide concise, actionable feedback.
Return ONLY valid JSON with this exact schema:
{{
  "score": <int from 1 to 10>,
  "topic": "{topic}",
  "strengths": ["<short point>"],
  "weak_areas": ["<short concept or gap if any>"],
  "feedback": "<2-3 sentences of constructive feedback grounded in the rubric>"
}}
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    raw = (response.text or "{}").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "score": 0,
            "topic": topic,
            "strengths": [],
            "weak_areas": [topic],
            "feedback": f"Could not parse structured evaluation. Raw output: {raw}",
        }
