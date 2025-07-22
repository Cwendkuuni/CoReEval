"""
Module to interface with Mistral API (mistral-large-2407)
"""

import os
import time
import json
import re
from dotenv import load_dotenv
from mistralai import Mistral

# Load environment and initialize client
load_dotenv()
client = Mistral(api_key=os.getenv("MISTRAL_API_KEY-1"))
MODEL_NAME = "mistral-large-2407"

# Token limits
MAX_TOTAL_TOKENS = 128000
RESERVED_RESPONSE_TOKENS = 16000


def trim_prompt(prompt: str) -> str:
    """
    Trim prompt string if it exceeds max length.
    """
    return prompt[:MAX_TOTAL_TOKENS - RESERVED_RESPONSE_TOKENS]


def extract_json_response(output: str) -> dict:
    """
    Extract JSON block between triple backticks or fallback raw JSON.
    """
    match = re.search(r"```\\s*({.*?})\\s*```", output, re.DOTALL)
    if not match:
        match = re.search(r"({.*})", output, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    return {
        "score": "N/A",
        "reasoning": "Failed to parse JSON from model response."
    }


def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
    """
    Query Mistral API and return parsed JSON response with score and reasoning.
    """
    prompt = trim_prompt(prompt)
    max_retries = 30

    for attempt in range(max_retries):
        try:
            response = client.chat.complete(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
                max_tokens=RESERVED_RESPONSE_TOKENS
            )
            output = response.choices[0].message.content.strip()
            return extract_json_response(output)

        except Exception as e:
            print(f"[Mistral] Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)
            else:
                raise RuntimeError(f"Mistral API failed after {max_retries} retries.") from e

