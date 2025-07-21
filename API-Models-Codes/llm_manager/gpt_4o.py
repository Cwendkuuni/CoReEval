"""
Module to interface with OpenAI GPT-4o API
"""

import os
import time
import json
import re
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

# Load API key and model
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))
MODEL_NAME = "gpt-4o"

# Token management
MAX_TOTAL_TOKENS = 128000
RESERVED_RESPONSE_TOKENS = 16000
encoding = tiktoken.encoding_for_model(MODEL_NAME)


def trim_prompt(prompt: str) -> str:
    """
    Ensure the prompt does not exceed token limits by trimming if necessary.
    """
    max_prompt_tokens = MAX_TOTAL_TOKENS - RESERVED_RESPONSE_TOKENS
    tokens = encoding.encode(prompt)
    return encoding.decode(tokens[:max_prompt_tokens]) if len(tokens) > max_prompt_tokens else prompt


def extract_json_response(output: str) -> dict:
    """
    Extract JSON block between triple backticks or parse fallback raw JSON.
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
    Query OpenAI GPT-4o API and return parsed JSON response with score and reasoning.
    """
    prompt = trim_prompt(prompt)
    max_retries = 30

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=RESERVED_RESPONSE_TOKENS,
                temperature=temperature,
                top_p=top_p
            )
            output = response.choices[0].message.content.strip()
            return extract_json_response(output)

        except Exception as e:
            print(f"[GPT-4o] Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)
            else:
                raise RuntimeError(f"GPT-4o failed after {max_retries} retries.") from e

