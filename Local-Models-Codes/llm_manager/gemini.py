"""
Module to interface with Google Gemini API (gemini-2.5-pro-preview-03-25)
"""

import os
import time
import json
import re
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment and initialize client
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

MODEL_NAME = "gemini-2.5-pro-preview-03-25"

MAX_TOTAL_TOKENS = 1000000
RESERVED_RESPONSE_TOKENS = 16000

def trim_prompt(prompt: str) -> str:
    return prompt[:MAX_TOTAL_TOKENS - RESERVED_RESPONSE_TOKENS]

def extract_json_response(output: str) -> dict:
    match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
    if not match:
        match = re.search(r"({.*})", output, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    return {
        "score": "N/A",
        "reasoning": "Failed to parse JSON from Gemini response."
    }

def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
    prompt = trim_prompt(prompt)
    model = genai.GenerativeModel(MODEL_NAME)
    max_retries = 30

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_output_tokens": RESERVED_RESPONSE_TOKENS
                }
            )
            output = response.text.strip()
            return extract_json_response(output)

        except Exception as e:
            print(f"[Gemini] Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)
            else:
                raise RuntimeError(f"Gemini API failed after {max_retries} retries.") from e

