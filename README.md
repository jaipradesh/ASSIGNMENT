# Day 6: Model Context Protocol (MCP) & Tool Connectivity

An end-to-end **Model Context Protocol (MCP)** server and **Gemini (`gemini-3.5-flash-lite`)** agent client communicating over `stdio`. Tools are discovered dynamically at runtime (`initialize` -> `tools/list` -> `tools/call`) rather than hard-coded inside the agent.

---

## Architecture

```text
+-----------------------+      stdio (JSON-RPC)      +-------------------------+
|   agent_client.py     | <========================> |       server.py         |
|  (MCP Client + Agent) |   1. initialize            |   (MCPServer: orders &  |
|  Gemini 3.5 Flash-Lite|   2. list_tools()          |    handbook search)     |
+-----------------------+   3. call_tool(name, args) +------------+------------+
                                                                 |
                                                                 v
                                                     company_handbook.txt /
                                                     Orders Store



Exposed MCP Tools & Design Choices
 1. search_handbook(query: str, max_results: int = 2) -> str

Purpose: Searches company_handbook.txt across policy sections (Section 1: Leave Policy, Section 2: Remote Work & Hours, Section 3: Expenses & Reimbursements).

Design & Safety: Read-only lookup with typed parameters, a descriptive docstring, and graceful fallback messages when no policy matches.

 2. get_order_status(order_id: str) -> str

Purpose: Returns the delivery status, item name, and ETA for order IDs (ORD-101, ORD-102, ORD-103).

Design & Safety: Normalizes input (strip().upper()) and returns a helpful message listing valid sample order IDs instead of crashing on unknown IDs.


SAMPLE OUTPUT:
Connected to MCP server. Discovered tools: ['search_handbook', 'get_order_status']

USER: How many paid leave days do interns get and how far ahead must they apply?
  [MCP Tool Call] search_handbook({"query": "intern paid leave days apply ahead"})
AGENT: Interns receive 12 days of paid leave per year and must submit their leave requests at least 3 days in advance.

USER: What is the status of order ORD-102?
  [MCP Tool Call] get_order_status({"order_id": "ORD-102"})
AGENT: The status of order ORD-102 is Out for delivery (Wireless Mechanical Keyboard, expected today before 6:00 PM IST).

USER: Check order ORD-999 and tell me if home broadband bills are reimbursable.
  [MCP Tool Call] get_order_status({"order_id": "ORD-999"})
  [MCP Tool Call] search_handbook({"query": "home broadband bills reimbursable"})
AGENT: Order ORD-999 was not found in the system (known sample IDs: ORD-101, ORD-102, ORD-103). Per Section 3 of the company handbook, home broadband bills are not reimbursable.