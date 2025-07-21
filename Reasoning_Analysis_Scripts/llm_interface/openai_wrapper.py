# reasoning_analysis/llm_interface/openai_wrapper.py

import os
import time
import json
import re
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))
MODEL_NAME = "gpt-4o"
MAX_TOTAL_TOKENS = 128000
RESERVED_RESPONSE_TOKENS = 16000
encoding = tiktoken.encoding_for_model(MODEL_NAME)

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
    return {"label": "unknown", "justification": "Failed to parse GPT-4o response."}

def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
    prompt = trim_prompt(prompt)
    for attempt in range(30):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
                max_tokens=RESERVED_RESPONSE_TOKENS
            )
            output = response.choices[0].message.content.strip()
            return extract_json_response(output)
        except Exception as e:
            print(f"[GPT-4o] Retry {attempt+1}/30 failed: {e}")
            time.sleep(10)
    raise RuntimeError("GPT-4o failed after 30 attempts.")
