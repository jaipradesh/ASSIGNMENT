import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


def ask_llm(prompt: str, json_mode: bool = False) -> str:
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if json_mode else "text/plain"
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=config,
    )
    return (response.text or "").strip()


print("=== PART 1: BASIC VS STRUCTURED PROMPTS ===\n")

review = (
    "The laptop battery lasts 12 hours and the screen is bright, "
    "but the keyboard feels mushy and delivery was 3 days late."
)
print("--- PROMPT 1 (SUMMARISE) ---")
print("BASIC:\n", ask_llm(f"Summarise this review: {review}"))
print(
    "\nSTRUCTURED (JSON):\n",
    ask_llm(
        f'ROLE: Product Analyst. TASK: Summarise the review. '
        f'FORMAT: JSON with keys "sentiment" (positive|mixed|negative), '
        f'"pros" (list), "cons" (list), "summary" (max 15 words). '
        f'REVIEW: """{review}"""',
        json_mode=True,
    ),
)

ticket = "My payment failed twice but Rs 2500 got deducted from my UPI account!"
print("\n--- PROMPT 2 (CLASSIFY) ---")
print("BASIC:\n", ask_llm(f"Classify this support ticket: {ticket}"))
print(
    "\nSTRUCTURED (JSON):\n",
    ask_llm(
        f'ROLE: Senior Support Agent. TASK: Classify urgency and category. '
        f'FORMAT: JSON with keys "category" (billing|technical|account), '
        f'"urgency" (low|medium|high), "action" (max 10 words). '
        f'TICKET: """{ticket}"""',
        json_mode=True,
    ),
)

email = (
    "Hi, I am Rahul Sharma. Please schedule a demo for TechCorp on 15 Dec 2026. "
    "Reach me at rahul@techcorp.in."
)
print("\n--- PROMPT 3 (EXTRACT) ---")
print("BASIC:\n", ask_llm(f"Extract details from this email: {email}"))
print(
    "\nSTRUCTURED (JSON):\n",
    ask_llm(
        f'ROLE: CRM Data Extractor. TASK: Extract lead details. '
        f'FORMAT: JSON with keys "name", "company", "date", "email". '
        f'EMAIL: """{email}"""',
        json_mode=True,
    ),
)

print("\n=== PART 2: TOOL CALLING ===\n")


def get_weather(city: str) -> dict:
    weather_db = {
        "bengaluru": {"city": "Bengaluru", "temp_c": 24, "condition": "light rain"},
        "hyderabad": {"city": "Hyderabad", "temp_c": 31, "condition": "sunny"},
    }
    return weather_db.get(
        city.lower(),
        {"city": city, "temp_c": 28, "condition": "clear"},
    )


weather_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_weather",
            description="Get the current weather for a given city.",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        )
    ]
)

tool_config = types.GenerateContentConfig(tools=[weather_tool])

user_query = "Do I need an umbrella in Bengaluru today?"
print(f"1. User Question: {user_query}")

messages = [
    types.Content(role="user", parts=[types.Part.from_text(text=user_query)])
]

response_1 = client.models.generate_content(
    model=MODEL,
    contents=messages,
    config=tool_config,
)

if response_1.function_calls:
    fc = response_1.function_calls[0]
    func_name = fc.name
    func_args = dict(fc.args or {})
    print(f"2. Model Requested Tool: {func_name}({func_args})")

    tool_result = get_weather(**func_args)
    print(f"3. Python Code Executed Tool -> Result: {tool_result}")

    messages.append(response_1.candidates[0].content)
    messages.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(
                    name=func_name,
                    response={"result": tool_result},
                )
            ],
        )
    )

    response_2 = client.models.generate_content(
        model=MODEL,
        contents=messages,
        config=tool_config,
    )
    print(f"4. Final AI Answer: {(response_2.text or '').strip()}")
else:
    print(f"Direct Answer (no tool called): {(response_1.text or '').strip()}")