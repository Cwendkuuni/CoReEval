"""
Module to interface with Llama 3.1 via LlmAPI (llama3.1-70b)
"""

import os
import time
import json
import re
from dotenv import load_dotenv
from llamaapi import LlamaAPI

# Load API key from .env
load_dotenv()
llama = LlamaAPI(os.getenv("LLMAPI_API_KEY"))
MODEL_NAME = "llama3.1-70b"

# Token management (no official limit published — conservative settings)
MAX_TOTAL_TOKENS = 32000
RESERVED_RESPONSE_TOKENS = 4000

def trim_prompt(prompt: str) -> str:
    return prompt[:MAX_TOTAL_TOKENS - RESERVED_RESPONSE_TOKENS]

def extract_json_response(output_text: str) -> dict:
    match = re.search(r"```(?:json)?\s*({.*?})\s*```", output_text, re.DOTALL)
    if not match:
        match = re.search(r"({.*})", output_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    return {
        "score": "N/A",
        "reasoning": "Failed to parse JSON from Llama output."
    }

def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
    prompt = trim_prompt(prompt)
    max_retries = 30

    request_payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_token": RESERVED_RESPONSE_TOKENS,
        "stream": False
    }

    for attempt in range(max_retries):
        try:
            response = llama.run(request_payload)
            output = response.json()["choices"][0]["message"]["content"].strip()
            return extract_json_response(output)

        except Exception as e:
            print(f"[Llama] Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)
            else:
                raise RuntimeError("Llama API failed after 30 attempts.") from e
