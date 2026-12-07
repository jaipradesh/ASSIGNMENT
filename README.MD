# Day 3 Assignment: Agentic AI Fundamentals & Intelligent Agents

## Overview
This project implements a step-limited AI agent in Python using `google-genai` and `gemini-3.5-flash-lite`. The agent follows a **Think → Act → Observe** loop with two tools (`get_weather` and `calculate_bill`), decides dynamically when to call a tool or answer directly, and handles tool errors without crashing.

## Project Structure
```text
day 3 ai/
├── agent.py
├── README.md
├── .env              # Not committed (contains GEMINI_API_KEY)
└── screenshots/
    ├── run_1_weather.png
    ├── run_2_calculator.png
    ├── run_3_no_tool.png
    └── run_4_error_handling.png
```

## Setup & Run
1. Install dependencies:
   ```bash
   pip install google-genai python-dotenv
   ```
2. Create a `.env` file with your API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Run the agent:
   ```bash
   python agent.py
   ```

## Execution Runs & Output

### 1. Tool Path — `get_weather` (Bengaluru)
* **Goal:** `Do I need an umbrella in Bengaluru today?`
* **Output:**
  ```text
  ============================================================
  GOAL: Do I need an umbrella in Bengaluru today?
  ============================================================
  [Step 1 | THINK] Calling model with current history...
  [Step 1 | ACT] Model requested tool `get_weather` with args={'city': 'Bengaluru'}
  [Step 1 | OBSERVE] Tool output -> {'city': 'Bengaluru', 'temp_c': 24, 'condition': 'light rain'}
  [Step 2 | THINK] Calling model with current history...
  [Step 2 | ACT -> DONE] No more tool calls needed.
  FINAL ANSWER: Yes, you will need an umbrella in Bengaluru today as there is light rain and the temperature is around 24°C.
  ```
* **Screenshot:**
  ![Weather Tool Run](screenshots/run_1_weather.png)

### 2. Tool Path — `calculate_bill` (18% GST)
* **Goal:** `What is the total for a Rs 2450 item with 18% GST?`
* **Output:**
  ```text
  ============================================================
  GOAL: What is the total for a Rs 2450 item with 18% GST?
  ============================================================
  [Step 1 | THINK] Calling model with current history...
  [Step 1 | ACT] Model requested tool `calculate_bill` with args={'amount': 2450, 'tax_percent': 18}
  [Step 1 | OBSERVE] Tool output -> {'base_amount': 2450, 'tax_percent': 18, 'tax_amount': 441.0, 'total': 2891.0}
  [Step 2 | THINK] Calling model with current history...
  [Step 2 | ACT -> DONE] No more tool calls needed.
  FINAL ANSWER: For a Rs 2450 item with 18% GST:
  - **Tax Amount:** Rs 441
  - **Total:** Rs 2891
  ```
* **Screenshot:**
  ![Calculator Tool Run](screenshots/run_2_calculator.png)

### 3. No-Tool Path — Direct Answer
* **Goal:** `Explain the difference between a chatbot and an agent in two sentences.`
* **Output:**
  ```text
  ============================================================
  GOAL: Explain the difference between a chatbot and an agent in two sentences.
  ============================================================
  [Step 1 | THINK] Calling model with current history...
  [Step 1 | ACT -> DONE] No more tool calls needed.
  FINAL ANSWER: A chatbot is a conversational program designed to respond to user inputs based on pre-set rules or simple text patterns. In contrast, an agent is an autonomous system capable of perceiving its environment, reasoning, and executing actions using tools to achieve specific goals.
  ```
* **Screenshot:**
  ![No-Tool Direct Answer Run](screenshots/run_3_no_tool.png)

### 4. Error Handling Path — Unknown City (`Jaipur`)
* **Goal:** `What's the weather like in Jaipur right now?`
* **Output:**
  ```text
  ============================================================
  GOAL: What's the weather like in Jaipur right now?
  ============================================================
  [Step 1 | THINK] Calling model with current history...
  [Step 1 | ACT] Model requested tool `get_weather` with args={'city': 'Jaipur'}
  [Step 1 | OBSERVE] Tool output -> {'error': '"Weather data not available for \'Jaipur\'."'}
  [Step 2 | THINK] Calling model with current history...
  [Step 2 | ACT -> DONE] No more tool calls needed.
  FINAL ANSWER: I'm sorry, but weather data is currently not available for Jaipur.
  ```
* **Screenshot:**
  ![Error Handling Run](screenshots/run_4_error_handling.png)

## Explanation

1. **Agent Loop & Step Guardrail:**
   `run_agent()` loops up to `max_steps` (`5`), appending both the model's function-call turn and the tool response turn into `messages` so the model has full context on each pass. If the model returns no `function_calls`, it exits cleanly with the final answer; if `max_steps` is reached without completion, it stops with a guardrail message instead of looping infinitely.

2. **Tool Selection & Error Handling:**
   System instructions and clear tool schemas guide the model to call `get_weather` for city weather queries, `calculate_bill` for tax/total calculations, or skip tools altogether for general questions like comparing chatbots and agents. Tool executions are wrapped in `try/except` so errors (such as a missing city) are returned as structured `{"error": ...}` observations, allowing the agent to give a polite response rather than crashing.

3. **Think → Act → Observe Flow:**
   Each iteration logs `[THINK]` before calling the model, `[ACT]` when the model requests a tool or finishes, and `[OBSERVE]` when the Python tool output is captured and fed back into the conversation history.