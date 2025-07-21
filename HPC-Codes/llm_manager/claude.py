"""
Module to interface with Claude 3.7 Sonnet (via Anthropic API)
"""

import os
import time
import json
import re
from dotenv import load_dotenv
from anthropic import Anthropic

# === Chargement de l'API Key ===
load_dotenv()
client = Anthropic(api_key=os.getenv("CLAUDE_API_KEY_1"))
MODEL_NAME = "claude-3-7-sonnet-20250219"

# === Gestion des tokens ===
MAX_TOTAL_TOKENS = 200_000          # Limite Claude standard
RESERVED_RESPONSE_TOKENS = 16_000   # Ce qu'on laisse pour la réponse


def trim_prompt(prompt: str) -> str:
    """
    Trim le prompt si la longueur dépasse la limite Claude.
    """
    return prompt[:MAX_TOTAL_TOKENS - RESERVED_RESPONSE_TOKENS]


def extract_json_response(output: str) -> dict:
    """
    Extrait un bloc JSON bien formé entre triple backticks ``` ou fallback brut.
    """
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
        "reasoning": "Failed to parse JSON from model response."
    }


def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
    """
    Interroge Claude Sonnet 3.7 avec prompt, température et top_p,
    retourne un dictionnaire {"score": ..., "reasoning": ...}
    """
    prompt = trim_prompt(prompt)
    max_retries = 30

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=MODEL_NAME,
                max_tokens=RESERVED_RESPONSE_TOKENS,
                temperature=temperature,
                top_p=top_p,
                messages=[{"role": "user", "content": prompt}]
            )
            output = response.content[0].text.strip()
            return extract_json_response(output)

        except Exception as e:
            print(f"[Claude] Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)
            else:
                raise RuntimeError(f"Claude API failed after {max_retries} retries.") from e
