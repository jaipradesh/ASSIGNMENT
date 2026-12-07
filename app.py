import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Missing GEMINI_API_KEY in .env file!")

client = genai.Client(api_key=api_key)
chat_history = []

print("AI Assistant Ready! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break
    if not user_input:
        continue

    chat_history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_input)]))

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=chat_history,
            config=types.GenerateContentConfig(
                system_instruction="You are a concise, helpful AI tutor. Answer in 2-3 clear sentences.",
                temperature=0.2,
                max_output_tokens=300,
            ),
        )

        reply = response.text
        usage = response.usage_metadata

        chat_history.append(types.Content(role="model", parts=[types.Part.from_text(text=reply)]))

        print(f"\nAI: {reply}")
        print(f"[Tokens] Input: {usage.prompt_token_count} | "
              f"Output: {usage.candidates_token_count} | "
              f"Total: {usage.total_token_count}\n")

    except Exception as e:
        print(f"\n[Error] API request failed: {e}\n")
        chat_history.pop()
