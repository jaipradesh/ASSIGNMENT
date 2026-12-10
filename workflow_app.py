import json
import os
import time
from pathlib import Path
from typing import Literal, TypedDict
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
HANDBOOK_FILE = Path(__file__).with_name("company_handbook.txt")

ORDERS: dict[str, dict[str, str]] = {
    "ORD-101": {
        "status": "Delivered",
        "item": "Ergonomic Laptop Stand",
        "eta": "Delivered on Dec 02, 2026",
    },
    "ORD-102": {
        "status": "Out for delivery",
        "item": "Wireless Mechanical Keyboard",
        "eta": "Expected today before 6:00 PM IST",
    },
    "ORD-103": {
        "status": "Processing",
        "item": "USB-C Docking Station",
        "eta": "Ships within 2 business days",
    },
}


class TicketState(TypedDict, total=False):
    ticket: str
    category: str
    lookup_result: str
    error: str
    draft: str
    review_feedback: str
    decision: str
    retries: int
    max_retries: int
    final_response: str
    trace: list[str]


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env or environment.")
    return genai.Client(api_key=api_key)


def _call_gemini_with_retry(
    prompt: str,
    system_instruction: str = "",
    temperature: float = 0.1,
    max_attempts: int = 3,
) -> str:
    """Retry transient API/network errors with exponential backoff (1s, 2s, 4s)."""
    client = _get_client()
    last_exc: Exception | None = None

    for attempt in range(max_attempts):
        try:
            config = types.GenerateContentConfig(
                system_instruction=system_instruction or None,
                temperature=temperature,
            )
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=config,
            )
            text = (resp.text or "").strip()
            if not text:
                raise ValueError("Empty response returned by Gemini.")
            return text
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(2**attempt)

    raise RuntimeError(f"Gemini call failed after {max_attempts} attempts: {last_exc}")


def classify_ticket(state: TicketState) -> dict:
    """Node 1: Classify ticket into 'order', 'policy', or 'other' with validation."""
    ticket = (state.get("ticket") or "").strip()
    trace = list(state.get("trace") or [])
    if not ticket:
        trace.append("classify: empty ticket -> escalate")
        return {"category": "other", "error": "Empty ticket input.", "trace": trace}

    prompt = (
        "Classify the support ticket into ONLY ONE word from this list: order, policy, other.\n"
        "- Use 'order' if the user asks about an order ID, shipment, or delivery.\n"
        "- Use 'policy' if the user asks about company rules, leave, working hours, or expenses.\n"
        "- Use 'other' for anything else (refunds, account lockouts, legal/billing disputes, unclear asks).\n\n"
        f"Ticket: {ticket}"
    )

    try:
        raw_label = _call_gemini_with_retry(
            prompt=prompt,
            system_instruction="Return only one lowercase word: order, policy, or other.",
            temperature=0.0,
        ).lower()
        label = next((opt for opt in ("order", "policy", "other") if opt in raw_label), "other")
        trace.append(f"classify -> {label}")
        return {"category": label, "error": "", "trace": trace}
    except Exception as exc:
        trace.append(f"classify failed ({exc}) -> other")
        return {"category": "other", "error": str(exc), "trace": trace}


def lookup_order(state: TicketState) -> dict:
    """Node 2A: Look up order ID; set helpful message or fallback error if missing."""
    ticket = state.get("ticket", "")
    trace = list(state.get("trace") or [])

    # Extract an ORD-xxx style token if present
    order_id = ""
    for token in ticket.replace(",", " ").replace(".", " ").replace("?", " ").split():
        upper_tok = token.upper()
        if upper_tok.startswith("ORD-"):
            order_id = upper_tok
            break

    if not order_id:
        msg = "No order ID (e.g., ORD-102) was found in the ticket."
        trace.append("lookup_order: missing order ID")
        return {"lookup_result": msg, "error": msg, "trace": trace}

    record = ORDERS.get(order_id)
    if not record:
        known = ", ".join(sorted(ORDERS.keys()))
        msg = f"Order {order_id} was not found. Known sample IDs: {known}."
        trace.append(f"lookup_order: {order_id} not found")
        return {"lookup_result": msg, "error": msg, "trace": trace}

    info = (
        f"Order ID: {order_id} | Status: {record['status']} | "
        f"Item: {record['item']} | ETA: {record['eta']}"
    )
    trace.append(f"lookup_order: found {order_id}")
    return {"lookup_result": info, "error": "", "trace": trace}


def lookup_policy(state: TicketState) -> dict:
    """Node 2B: Load company_handbook.txt with safe fallback if missing."""
    trace = list(state.get("trace") or [])
    if not HANDBOOK_FILE.exists():
        fallback = "Handbook file is unavailable; use safe fallback response."
        trace.append("lookup_policy: handbook missing -> fallback")
        return {"lookup_result": fallback, "error": "Handbook file missing.", "trace": trace}

    content = HANDBOOK_FILE.read_text(encoding="utf-8").strip()
    trace.append("lookup_policy: loaded company_handbook.txt")
    return {"lookup_result": content, "error": "", "trace": trace}


def draft_reply(state: TicketState) -> dict:
    """Node 3: Draft a response grounded in lookup_result and prior review feedback."""
    ticket = state.get("ticket", "")
    category = state.get("category", "other")
    context = state.get("lookup_result", "")
    feedback = state.get("review_feedback", "")
    retries = state.get("retries", 0)
    trace = list(state.get("trace") or [])

    prompt = (
        f"Customer Ticket: {ticket}\n"
        f"Category: {category}\n"
        f"Reference Data:\n{context or 'None'}\n"
        f"Previous Reviewer Feedback (if any): {feedback or 'None'}\n\n"
        "Write a clear, concise, polite support reply using ONLY the Reference Data. "
        "Do not invent facts or order statuses."
    )

    try:
        draft = _call_gemini_with_retry(
            prompt=prompt,
            system_instruction="You are a careful customer support drafter. Stay strictly grounded in Reference Data.",
            temperature=0.2,
        )
        trace.append(f"draft_reply (attempt {retries + 1})")
        return {"draft": draft, "error": "", "trace": trace}
    except Exception as exc:
        trace.append(f"draft_reply error: {exc}")
        return {"draft": "", "error": str(exc), "trace": trace}


def review_reply(state: TicketState) -> dict:
    """Node 4: Evaluator node checking grounding and clarity; returns pass/retry/escalate."""
    ticket = state.get("ticket", "")
    context = state.get("lookup_result", "")
    draft = state.get("draft", "")
    retries = int(state.get("retries", 0))
    max_retries = int(state.get("max_retries", 2))
    trace = list(state.get("trace") or [])

    if not draft.strip():
        next_retries = retries + 1
        decision = "escalate" if next_retries > max_retries else "retry"
        trace.append(f"review_reply: empty draft -> {decision}")
        return {
            "decision": decision,
            "retries": next_retries,
            "review_feedback": "Draft was empty; write a complete grounded response.",
            "trace": trace,
        }

    eval_prompt = (
        "Evaluate the draft support reply against the ticket and reference data.\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        '{"decision": "pass" or "retry", "feedback": "short reason"}\n\n'
        f"Ticket: {ticket}\n"
        f"Reference Data: {context or 'None'}\n"
        f"Draft Reply: {draft}"
    )

    try:
        raw = _call_gemini_with_retry(
            prompt=eval_prompt,
            system_instruction="Output strictly valid JSON with keys 'decision' and 'feedback'.",
            temperature=0.0,
        )
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(cleaned)
        verdict = str(parsed.get("decision", "pass")).lower()
        feedback = str(parsed.get("feedback", "")).strip()
    except Exception:
        verdict = "pass"
        feedback = "Defaulted to pass after reviewer parse fallback."

    if verdict == "pass":
        trace.append("review_reply -> pass")
        return {
            "decision": "pass",
            "review_feedback": feedback,
            "final_response": draft,
            "trace": trace,
        }

    next_retries = retries + 1
    if next_retries > max_retries:
        trace.append(f"review_reply -> escalate (max retries {max_retries} reached)")
        return {
            "decision": "escalate",
            "retries": next_retries,
            "review_feedback": feedback or "Max retries exceeded.",
            "trace": trace,
        }

    trace.append(f"review_reply -> retry #{next_retries} ({feedback})")
    return {
        "decision": "retry",
        "retries": next_retries,
        "review_feedback": feedback or "Improve clarity and grounding.",
        "trace": trace,
    }


def escalate_to_human(state: TicketState) -> dict:
    """Node 5: Safe fallback / human handoff when out of retries or outside scope."""
    ticket = state.get("ticket", "")
    reason = state.get("review_feedback") or state.get("error") or "Requires human specialist review."
    trace = list(state.get("trace") or [])
    trace.append("escalate_to_human -> END")

    handoff_msg = (
        f"Escalated to a human support specialist for ticket: '{ticket}'. "
        f"Reason: {reason}"
    )
    return {"decision": "escalate", "final_response": handoff_msg, "trace": trace}


def route_after_classify(state: TicketState) -> Literal["lookup_order", "lookup_policy", "escalate"]:
    category = state.get("category", "other")
    if category == "order":
        return "lookup_order"
    if category == "policy":
        return "lookup_policy"
    return "escalate"


def route_after_review(state: TicketState) -> Literal["pass", "retry", "escalate"]:
    decision = state.get("decision", "escalate")
    if decision == "pass":
        return "pass"
    if decision == "retry":
        return "retry"
    return "escalate"


def build_workflow():
    graph = StateGraph(TicketState)

    graph.add_node("classify", classify_ticket)
    graph.add_node("lookup_order", lookup_order)
    graph.add_node("lookup_policy", lookup_policy)
    graph.add_node("draft_reply", draft_reply)
    graph.add_node("review_reply", review_reply)
    graph.add_node("escalate", escalate_to_human)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "lookup_order": "lookup_order",
            "lookup_policy": "lookup_policy",
            "escalate": "escalate",
        },
    )
    graph.add_edge("lookup_order", "draft_reply")
    graph.add_edge("lookup_policy", "draft_reply")
    graph.add_edge("draft_reply", "review_reply")

    graph.add_conditional_edges(
        "review_reply",
        route_after_review,
        {
            "pass": END,
            "retry": "draft_reply",
            "escalate": "escalate",
        },
    )
    graph.add_edge("escalate", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_workflow()

    test_tickets = [
        "Where is my order ORD-102?",
        "How many paid leave days do interns get?",
        "My account is locked and I need a manual refund processed.",
    ]

    for idx, t in enumerate(test_tickets, start=1):
        print(f"=== Run {idx}: {t} ===")
        result = app.invoke({"ticket": t, "retries": 0, "max_retries": 2, "trace": []})
        print("Path / Trace :", " -> ".join(result.get("trace", [])))
        print("Final Output :", result.get("final_response", ""))
        print()