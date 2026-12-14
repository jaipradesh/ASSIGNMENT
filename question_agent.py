from google import genai
from google.genai import types


def generate_question(
    client: genai.Client,
    model: str,
    role: str,
    topic: str,
    context: str = "",
    previous_question: str = "",
) -> str:
    prompt = f"""
You are an interview coach preparing a candidate for a {role} role.
Focus topic: {topic}
Previous question (avoid repeating): {previous_question or "None"}

Reference Job Description & Rubric Context:
{context or "No external rubric provided."}

Ask ONE clear, practical interview question aligned with the role and reference context.
Keep it concise and direct.
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.4),
    )
    return (response.text or "").strip()
