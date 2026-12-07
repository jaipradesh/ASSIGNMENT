# Day 01: LLM Conversational Assistant

A simple Python terminal chatbot built using the Google Gemini API (`gemini-3.5-flash-lite`) with multi-turn memory, error handling, and token logging.

## Setup & Run Instructions
1. **Install dependencies:**
   ```bash
   pip install google-genai python-dotenv
   ```
2. **Add API key:**
   Copy `.env.example` to `.env` and paste your Gemini API key:
   ```text
   GEMINI_API_KEY=your_actual_api_key_here
   ```
3. **Run the script:**
   ```bash
   python app.py
   ```

## What I Learned & Design Choices
* **Tokens:** The model splits text into small chunks (~¾ of a word) rather than full words to process text and count usage.
* **Roles:** `system_instruction` gives the AI its rules, `user` is my input message, and `model` stores the AI's previous reply.
* **Temperature (`0.2`):** Kept low so the AI gives focused, factual answers instead of random creative ones.
* **Stateless API:** The Gemini API does not remember past messages on its own. To make it remember my name and internship role, I stored all messages in a `chat_history` list and re-sent the full list on every turn.

## My Test Run Token Log
* **Turn 1 ("Hi, my name is Jaipradesh..."):** `Input: 40 | Output: 42 | Total: 82`
* **Turn 2 ("What is my name and where do I intern?"):** `Input: 94 | Output: 30 | Total: 124`
* *Takeaway:* Input tokens jumped from 40 to 94 on Turn 2 because the entire chat history was sent back to the stateless API.

## Architecture Diagram

```mermaid
flowchart LR
    A[User Terminal UI] -->|1. User Input| B[Python Backend: app.py]
    C[.env File: GEMINI_API_KEY] -->|2. Loads API Key| B
    B -->|3. System + History + Query| D[Prompt Payload]
    D -->|4. HTTPS Request| E[Google Gemini API: gemini-3.5-flash-lite]
    E -->|5. JSON Response + Token Usage| B
    B -->|6. Prints Reply & Token Logs| A
```

