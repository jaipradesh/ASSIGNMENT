import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "You are a helpful agent. "
    "Use `get_weather` ONLY when asked about weather or temperature in a city. "
    "Use `calculate_bill` ONLY when asked to calculate a total or tax/GST on an amount. "
    "If no tool is needed, answer directly and clearly. "
    "Never guess numbers or facts that a tool can compute or look up."
)


def get_weather(city: str) -> dict:
    if not city or not city.strip():
        raise ValueError("City name cannot be empty.")
    weather_db = {
        "bengaluru": {"city": "Bengaluru", "temp_c": 24, "condition": "light rain"},
        "hyderabad": {"city": "Hyderabad", "temp_c": 31, "condition": "sunny"},
        "mumbai": {"city": "Mumbai", "temp_c": 29, "condition": "humid breeze"},
    }
    key = city.strip().lower()
    if key not in weather_db:
        raise KeyError(f"Weather data not available for '{city}'.")
    return weather_db[key]


def calculate_bill(amount: float, tax_percent: float) -> dict:
    if amount < 0:
        raise ValueError("Amount must be non-negative.")
    if tax_percent < 0:
        raise ValueError("Tax percentage must be non-negative.")
    tax_amount = round(amount * (tax_percent / 100.0), 2)
    total = round(amount + tax_amount, 2)
    return {
        "base_amount": amount,
        "tax_percent": tax_percent,
        "tax_amount": tax_amount,
        "total": total,
    }


TOOLS_MAP = {
    "get_weather": get_weather,
    "calculate_bill": calculate_bill,
}

agent_tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_weather",
            description="Get current temperature and weather condition for a city.",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Name of the city"}
                },
                "required": ["city"],
            },
        ),
        types.FunctionDeclaration(
            name="calculate_bill",
            description="Calculate tax amount and total bill given a base amount and tax percentage.",
            parameters={
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Base amount before tax"},
                    "tax_percent": {"type": "number", "description": "Tax rate in percent, e.g. 18 for 18%"},
                },
                "required": ["amount", "tax_percent"],
            },
        ),
    ]
)

agent_config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=[agent_tools],
)


def run_agent(user_query: str, max_steps: int = 5) -> str:
    print(f"\n{'=' * 60}")
    print(f"GOAL: {user_query}")
    print(f"{'=' * 60}")

    messages: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_query)])
    ]

    for step in range(1, max_steps + 1):
        print(f"[Step {step} | THINK] Calling model with current history...")
        response = client.models.generate_content(
            model=MODEL,
            contents=messages,
            config=agent_config,
        )

        if response.function_calls:
            candidate_content = response.candidates[0].content
            messages.append(candidate_content)

            function_response_parts = []
            for fc in response.function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args or {})
                print(f"[Step {step} | ACT] Model requested tool `{fn_name}` with args={fn_args}")

                fn = TOOLS_MAP.get(fn_name)
                if not fn:
                    observation = {"error": f"Unknown tool '{fn_name}'"}
                else:
                    try:
                        observation = fn(**fn_args)
                    except Exception as exc:
                        observation = {"error": str(exc)}

                print(f"[Step {step} | OBSERVE] Tool output -> {observation}")
                function_response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": observation},
                    )
                )

            messages.append(types.Content(role="user", parts=function_response_parts))
        else:
            final_answer = (response.text or "").strip()
            print(f"[Step {step} | ACT -> DONE] No more tool calls needed.")
            print(f"FINAL ANSWER: {final_answer}")
            return final_answer

    stop_msg = f"Stopped: reached max_steps ({max_steps}) without a final answer."
    print(f"[GUARDRAIL] {stop_msg}")
    return stop_msg


if __name__ == "__main__":
    # 1. Weather tool path
    run_agent("Do I need an umbrella in Bengaluru today?")

    # 2. Calculator tool path
    run_agent("What is the total for a Rs 2450 item with 18% GST?")

    # 3. Direct answer path (no tool needed)
    run_agent("Explain the difference between a chatbot and an agent in two sentences.")

    # 4. Error handling path (city not in local DB)
    run_agent("What's the weather like in Jaipur right now?")