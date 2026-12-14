import json
import os
from dotenv import load_dotenv
from google import genai
from app.workflow import run_practice_turn


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)

    result = run_practice_turn(
        client=client,
        model=model,
        role="Junior AI Engineer",
        topic="RAG & Chunking",
        candidate_answer=(
            "I split documents into chunks with overlap so context isn't cut off "
            "at boundaries, embed them, and retrieve top-k chunks before prompting the LLM."
        ),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()