from pathlib import Path
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("handbook-and-orders")

HANDBOOK_PATH = Path(__file__).with_name("company_handbook.txt")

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


def _load_sections() -> list[tuple[str, str]]:
    if not HANDBOOK_PATH.exists():
        return []
    text = HANDBOOK_PATH.read_text(encoding="utf-8")
    sections: list[tuple[str, str]] = []
    current_title = "General"
    current_lines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("section "):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines)))
                current_lines = []
            current_title = line
        current_lines.append(line)

    if current_lines:
        sections.append((current_title, "\n".join(current_lines)))
    return sections


@mcp.tool()
def search_handbook(query: str, max_results: int = 2) -> str:
    """Search company_handbook.txt for policies on leave, remote work, hours, and expenses."""
    clean_query = (query or "").strip().lower()
    if not clean_query:
        return "Please provide a non-empty search query (for example: 'intern leave' or 'broadband')."

    sections = _load_sections()
    if not sections:
        return "Handbook file (company_handbook.txt) was not found on the server."

    terms = [w for w in clean_query.split() if len(w) > 2] or [clean_query]
    scored: list[tuple[int, str, str]] = []

    for title, body in sections:
        haystack = f"{title}\n{body}".lower()
        score = sum(haystack.count(term) for term in terms)
        if score > 0:
            scored.append((score, title, body))

    if not scored:
        return f"No matching policy section found for '{query}'."

    scored.sort(key=lambda item: item[0], reverse=True)
    top_matches = scored[: max(1, min(max_results, 5))]
    return "\n\n---\n\n".join(f"[{title}]\n{body}" for _, title, body in top_matches)


@mcp.tool()
def get_order_status(order_id: str) -> str:
    """Look up current delivery status and ETA for an order ID such as ORD-101 or ORD-102."""
    code = (order_id or "").strip().upper()
    if not code:
        return "Please provide a valid order ID (for example: ORD-102)."

    order = ORDERS.get(code)
    if not order:
        known = ", ".join(sorted(ORDERS.keys()))
        return f"Order '{code}' not found. Known sample order IDs: {known}."

    return (
        f"Order {code}: {order['status']} | Item: {order['item']} | {order['eta']}."
    )


if __name__ == "__main__":
    mcp.run()