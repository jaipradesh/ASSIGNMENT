## Overview
This project demonstrates how **structured prompts** improve consistency over **basic prompts** across three tasks (Summarise, Classify, Extract) and implements a **two-step function-calling loop** using the Gemini API (`google-genai`).

## Setup & Run
 Install dependencies:

   pip install google-genai python-dotenv

Add your Gemini API key in .env:

  GEMINI_API_KEY=your_api_key_here

Run the script:

  python app.py

Part 1: Basic vs. Structured Prompts
Prompt 1 — Summarise
Input: "The laptop battery lasts 12 hours and the screen is bright, but the keyboard feels mushy and delivery was 3 days late."

Basic Prompt: Summarise this review: {review}

Structured Prompt: ROLE: Product Analyst. TASK: Summarise the review. FORMAT: JSON with keys "sentiment" (positive|mixed|negative), "pros" (list), "cons" (list), "summary" (max 15 words). REVIEW: """{review}"""

Output Comparison:

Basic Output: 
  The laptop has great battery life and a bright screen, but suffers from a mushy keyboard and late delivery.

Structured Output: 
   {
  "sentiment": "mixed",
  "pros": [
    "long 12-hour battery life",
    "bright screen"
  ],
  "cons": [
    "mushy keyboard",
    "delivery was 3 days late"
  ],
  "summary": "Great battery and screen, but hindered by a mushy keyboard and late delivery."
}

Prompt 2 — Classify
Input: "My payment failed twice but Rs 2500 got deducted from my UPI account!"

Basic Prompt: Classify this support ticket: {ticket}

Structured Prompt: ROLE: Senior Support Agent. TASK: Classify urgency and category. FORMAT: JSON with keys "category" (billing|technical|account), "urgency" (low|medium|high), "action" (max 10 words). TICKET: """{ticket}"""

Output Comparison:

Basic Output: 
  BASIC:
 Here is the classification of the support ticket:

* **Primary Category:** Billing & Payments
* **Sub-Category:** Failed Transactions / Money Deducted but not Credited
* **Urgency/Priority:** High (involves financial loss and customer frustration)
* **Sentiment:** Negative / Frustrated
* **Keywords/Tags:** Payment failed, money deducted, Rs 2500, UPI, double charge.

**Recommended Automated Action:** 
Route immediately to the Tier-2 Billing Support queue and initiate an automated payment gateway reconciliation check for the user's UPI ID.

Structured Output: 
   {
  "category": "billing",
  "urgency": "high",
  "action": "Verify UPI transaction, confirm failure, and initiate instant refund."
}
Prompt 3 — Extract
Input: "Hi, I am Rahul Sharma. Please schedule a demo for TechCorp on 15 Dec 2026. Reach me at rahul@techcorp.in."

Basic Prompt: Extract details from this email: {email}

Structured Prompt: ROLE: CRM Data Extractor. TASK: Extract lead details. FORMAT: JSON with keys "name", "company", "date", "email". EMAIL: """{email}"""

Output Comparison:

Basic Output: 
 BASIC:
 Here are the extracted details from the email:

* **Name:** Rahul Sharma
* **Company:** TechCorp
* **Event/Request:** Schedule a demo
* **Date:** 15 Dec 2026
* **Email Address:** rahul@techcorp.in

Structured Output:  
{
  "name": "Rahul Sharma",
  "company": "TechCorp",
  "date": "15 Dec 2026",
  "email": "rahul@techcorp.in"
}

Part 2: Tool Calling (get_weather)
User Question: Do I need an umbrella in Bengaluru today?

Model Requested Tool: 
 get_weather({'city': 'Bengaluru'})

Python Code Executed Tool: 
  Result: {'city': 'Bengaluru', 'temp_c': 24, 'condition': 'light rain'}

Final AI Answer: 
  Yes, you will need an umbrella in Bengaluru today as there is light rain.
  
Explanation
Why Structured Prompts Win:
Basic prompts return free-form prose whose length, tone, and layout vary on every run, making it fragile for application code to parse. Structured prompts define an explicit role, task, """ delimiters around input data, and JSON format keys, producing consistent, machine-readable outputs every time.

How the Tool-Call Loop Works:
The model never runs Python functions directly. First, we send the user question along with the get_weather tool declaration; the model decides a tool is needed and returns the function name and arguments ({"city": "Bengaluru"}). Our Python code executes get_weather, appends both the model's call turn and the function response back into messages, and calls the model a second time so it can write the final natural-language answer using the returned data.