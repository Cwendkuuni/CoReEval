# reasoning_analysis/llm_interface/base_llm_client.py

import re
import json
import time
import logging
import tiktoken

logging.basicConfig(level=logging.INFO)

class BaseLLMClient:
    def __init__(self, model_name, max_tokens, reserved_tokens):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.reserved_tokens = reserved_tokens
        self.encoding = tiktoken.encoding_for_model(model_name)

    def trim_prompt(self, prompt: str) -> str:
        max_prompt_tokens = self.max_tokens - self.reserved_tokens
        tokens = self.encoding.encode(prompt)
        return self.encoding.decode(tokens[:max_prompt_tokens]) if len(tokens) > max_prompt_tokens else prompt

    def extract_json_response(self, output: str) -> dict:
        match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
        if not match:
            match = re.search(r"({.*})", output, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass
        return {"label": "unknown", "justification": "Failed to parse model response."}

    def query_with_retry(self, prompt: str, temperature: float, top_p: float, request_fn, label="LLM"):
        prompt = self.trim_prompt(prompt)
        for attempt in range(30):
            try:
                output = request_fn(prompt, temperature, top_p)
                return self.extract_json_response(output)
            except Exception as e:
                logging.warning(f"[{label}] Retry {attempt+1}/30 failed: {e}")
                time.sleep(10)
        raise RuntimeError(f"{label} failed after 30 attempts.")

