# reasoning_analysis/llm_interface/deepseek_wrapper.py

import os
from openai import OpenAI
from dotenv import load_dotenv
from .base_llm_client import BaseLLMClient

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)
MODEL_NAME = "deepseek-chat"
MAX_TOTAL_TOKENS = 64000
RESERVED_RESPONSE_TOKENS = 8000

llm = BaseLLMClient(MODEL_NAME, MAX_TOTAL_TOKENS, RESERVED_RESPONSE_TOKENS)

def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
    def make_request(prompt, temperature, top_p):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            top_p=top_p,
            max_tokens=RESERVED_RESPONSE_TOKENS
        )
        return response.choices[0].message.content.strip()

    return llm.query_with_retry(prompt, temperature, top_p, make_request, label="DeepSeek")

