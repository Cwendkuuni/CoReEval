"""
Module to interface with DeepSeek Chat API (deepseek-chat = DeepSeek-V3)
"""

import os
import time
import json
import re
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

# Load env
load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"  # OpenAI-compatible format
)

MODEL_NAME = "deepseek-chat"

# Token limits
MAX_TOTAL_TOKENS = 64000
RESERVED_RESPONSE_TOKENS = 8000
encoding = tiktoken.get_encoding("cl100k_base")  # compatible encoding

def trim_prompt(prompt: str) -> str:
    max_prompt_tokens = MAX_TOTAL_TOKENS - RESERVED_RESPONSE_TOKENS
    tokens = encoding.encode(prompt)
    return encoding.decode(tokens[:max_prompt_tokens]) if len(tokens) > max_prompt_tokens else prompt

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
        "reasoning": "Failed to parse JSON from DeepSeek response."
    }

def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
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
            print(f"[DeepSeek] Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)
            else:
                raise RuntimeError("DeepSeek failed after 30 attempts.") from e
