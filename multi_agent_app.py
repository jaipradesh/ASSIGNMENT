import json
import os
import time
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
    return genai.Client(api_key=api_key)


def call_llm(
    system_instruction: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_attempts: int = 3,
) -> str:
    """Call Gemini with retry + backoff so transient hiccups don't crash the run."""
    client = get_client()
    last_error: Exception | None = None

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            text = (response.text or "").strip()
            if not text:
                raise ValueError("Empty response received from model.")
            return text
        except Exception as exc:
            last_error = exc
            if attempt < max_attempts - 1:
                time.sleep(2**attempt)

    raise RuntimeError(f"LLM failed after {max_attempts} attempts: {last_error}")


def parse_json_dict(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely even if wrapped in ```json fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object.")
    return data


def researcher_agent(topic: str) -> dict[str, Any]:
    """Agent 1: Gathers structured facts and source labels."""
    system = (
        "You are the Researcher agent. Return ONLY valid JSON with key 'facts' "
        "(a list of 5 items, each with 'claim' and 'source'). "
        "Do not invent unverified numbers; note source labels clearly."
    )
    prompt = f"Topic: {topic}\nProvide 5 key facts with sources as JSON."
    raw = call_llm(system, prompt, temperature=0.2)
    try:
        parsed = parse_json_dict(raw)
        facts = parsed.get("facts")
        if isinstance(facts, list) and facts:
            return {"facts": facts}
    except Exception:
        pass
    return {"facts": [{"claim": raw, "source": "Researcher text fallback"}]}


def analyst_agent(topic: str, facts: list[dict[str, Any]], feedback: str = "") -> dict[str, Any]:
    """Agent 2: Turns facts into structured trends, risks, and opportunities."""
    system = (
        "You are the Analyst agent. Using ONLY the supplied facts, return valid JSON "
        "with three lists: 'trends', 'risks', and 'opportunities'. Do not invent outside facts."
    )
    prompt = (
        f"Topic: {topic}\n"
        f"Facts:\n{json.dumps(facts, indent=2)}\n"
        f"Reviewer Feedback: {feedback or 'None'}"
    )
    raw = call_llm(system, prompt, temperature=0.2)
    try:
        parsed = parse_json_dict(raw)
        return {
            "trends": list(parsed.get("trends") or []),
            "risks": list(parsed.get("risks") or []),
            "opportunities": list(parsed.get("opportunities") or []),
        }
    except Exception:
        return {
            "trends": [],
            "risks": ["Analyst fallback used due to JSON parse issue."],
            "opportunities": [],
        }


def reviewer_agent(topic: str, facts: list[dict[str, Any]], analysis: dict[str, Any]) -> dict[str, str]:
    """Agent 3: Checks that analysis covers trends, risks, and opportunities."""
    system = (
        "You are the Reviewer agent. Verify that the analysis has trends, risks, and "
        "opportunities aligned with the facts. Return ONLY valid JSON: "
        '{"status": "PASS" or "FAIL", "feedback": "brief reason"}.'
    )
    prompt = (
        f"Topic: {topic}\n"
        f"Facts: {json.dumps(facts)}\n"
        f"Analysis: {json.dumps(analysis)}"
    )
    raw = call_llm(system, prompt, temperature=0.0)
    try:
        parsed = parse_json_dict(raw)
        status = str(parsed.get("status", "PASS")).upper()
        if status not in ("PASS", "FAIL"):
            status = "PASS"
        feedback = str(parsed.get("feedback", "")).strip() or "Looks good."
        return {"status": status, "feedback": feedback}
    except Exception:
        return {"status": "PASS", "feedback": "Defaulted to PASS after parse fallback."}


def writer_agent(topic: str, analysis: dict[str, Any], review_note: str) -> str:
    """Agent 4: Writes a ~200-word executive summary for a manager."""
    system = (
        "You are the Writer agent. Write a clear, concise ~200-word executive summary "
        "for a manager based on the structured analysis."
    )
    prompt = (
        f"Topic: {topic}\n"
        f"Analysis:\n{json.dumps(analysis, indent=2)}\n"
        f"Review Note: {review_note}\n"
        "Aim for roughly 180-220 words."
    )
    return call_llm(system, prompt, temperature=0.3)


def run_team(topic: str, max_retries: int = 2, max_steps: int = 8) -> dict[str, Any]:
    steps = 0
    logs: list[str] = []

    def log(agent: str, msg: str) -> None:
        nonlocal steps
        steps += 1
        line = f"[Step {steps}/{max_steps}] {agent}: {msg}"
        logs.append(line)
        print(line)

    research = researcher_agent(topic)
    facts = research["facts"]
    log("Researcher", f"Returned {len(facts)} fact item(s).")

    feedback = ""
    analysis: dict[str, Any] = {}
    status = "FAIL"

    for attempt in range(max_retries + 1):
        if steps >= max_steps:
            log("Orchestrator", "Step limit reached; moving to Writer.")
            break

        analysis = analyst_agent(topic, facts, feedback=feedback)
        log(
            "Analyst",
            f"Run {attempt + 1}: {len(analysis['trends'])} trends, "
            f"{len(analysis['risks'])} risks, {len(analysis['opportunities'])} opportunities.",
        )

        if steps >= max_steps:
            log("Orchestrator", "Step limit reached before review; moving to Writer.")
            break

        review = reviewer_agent(topic, facts, analysis)
        status = review["status"]
        feedback = review["feedback"]
        log("Reviewer", f"{status} - {feedback}")

        if status == "PASS":
            break

    if steps < max_steps:
        summary = writer_agent(topic, analysis, f"{status}: {feedback}")
        log("Writer", "Executive summary ready.")
    else:
        summary = "Stopped at max_steps limit before final summary."
        log("Writer", "Skipped due to step limit.")

    return {"summary": summary, "logs": logs}


if __name__ == "__main__":
    output = run_team("EV adoption in India", max_retries=2, max_steps=8)
    print("\n--- EXECUTIVE SUMMARY ---\n")
    print(output["summary"])