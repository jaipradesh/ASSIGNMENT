import asyncio
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
SERVER_SCRIPT = str(Path(__file__).with_name("server.py"))


def _clean_schema(schema: dict | None) -> dict:
    """Strip JSON-schema keys that can cause strict schema validation issues."""
    if not isinstance(schema, dict):
        return {"type": "OBJECT", "properties": {}}

    cleaned: dict = {}
    schema_type = str(schema.get("type", "object")).upper()
    cleaned["type"] = schema_type

    if "description" in schema:
        cleaned["description"] = schema["description"]

    if "enum" in schema:
        cleaned["enum"] = schema["enum"]

    if schema_type == "OBJECT":
        props = schema.get("properties", {})
        cleaned["properties"] = {
            k: _clean_schema(v) for k, v in props.items()
        }
        if "required" in schema and isinstance(schema["required"], list):
            cleaned["required"] = schema["required"]
    elif schema_type == "ARRAY" and "items" in schema:
        cleaned["items"] = _clean_schema(schema["items"])

    return cleaned


def _mcp_tools_to_gemini_declarations(mcp_tools) -> list[types.FunctionDeclaration]:
    declarations: list[types.FunctionDeclaration] = []
    for tool in mcp_tools:
        declarations.append(
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description or "",
                parameters=_clean_schema(getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)),
            )
        )
    return declarations


async def run_agent_turn(
    gemini_client: genai.Client,
    session: ClientSession,
    gemini_tools: list[types.Tool],
    user_prompt: str,
    max_steps: int = 5,
) -> str:
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
    ]

    system_instruction = (
        "You are a helpful assistant connected to MCP tools. "
        "Use the available tools whenever you need company policy details or order status. "
        "Base factual answers on tool outputs and never guess missing values."
    )

    for _ in range(max_steps):
        response = gemini_client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=gemini_tools,
                temperature=0.1,
            ),
        )

        candidate = response.candidates[0] if response.candidates else None
        if not candidate or not candidate.content or not candidate.content.parts:
            return (response.text or "No response generated.").strip()

        model_content = candidate.content
        contents.append(model_content)

        function_calls = [
            part.function_call
            for part in model_content.parts
            if getattr(part, "function_call", None) is not None
        ]

        if not function_calls:
            return (response.text or "").strip()

        tool_response_parts: list[types.Part] = []
        for call in function_calls:
            tool_name = call.name
            tool_args = dict(call.args) if call.args else {}
            print(f"  [MCP Tool Call] {tool_name}({json.dumps(tool_args)})")

            mcp_result = await session.call_tool(tool_name, tool_args)
            text_chunks = [
                getattr(item, "text", str(item))
                for item in (mcp_result.content or [])
            ]
            tool_output_text = "\n".join(text_chunks).strip() or "Empty tool response."
            print(f"  [MCP Tool Result] {tool_output_text}")

            tool_response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response={"result": tool_output_text},
                )
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    return "Reached maximum tool-calling steps without a final response."


async def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env file.")

    gemini_client = genai.Client(api_key=api_key)
    server_params = StdioServerParameters(command="python", args=[SERVER_SCRIPT])

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            discovered = await session.list_tools()
            tool_names = [t.name for t in discovered.tools]
            print(f"Connected to MCP server. Discovered tools: {tool_names}\n")

            declarations = _mcp_tools_to_gemini_declarations(discovered.tools)
            gemini_tools = [types.Tool(function_declarations=declarations)]

            sample_prompts = [
                "How many paid leave days do interns get and how far ahead must they apply?",
                "What is the status of order ORD-102?",
                "Check order ORD-999 and tell me if home broadband bills are reimbursable.",
            ]

            for prompt in sample_prompts:
                print(f"USER: {prompt}")
                answer = await run_agent_turn(gemini_client, session, gemini_tools, prompt)
                print(f"AGENT: {answer}\n" + "-" * 60)


if __name__ == "__main__":
    asyncio.run(main())