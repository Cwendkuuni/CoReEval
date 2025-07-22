# reasoning_analysis/utils.py

import os
import re
import json
from pathlib import Path

def collect_result_files(input_dir: str) -> list:
    """Recursively collects all .json files containing 'output' in their name."""
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files

def extract_metadata(path: Path) -> dict:
    """Extracts metadata from path based on expected structure."""
    parts = path.parts
    metadata = {
        "profile": None, "dataset": None, "language": None,
        "code_type": None, "model": None, "prompt": None,
        "top_p": None, "temperature": None
    }

    for idx, part in enumerate(parts):
        if part in ["JUNIOR", "SENIOR"]:
            metadata["profile"] = part
        elif part in ["Buse", "Dorn", "Scalabrino"]:
            metadata["dataset"] = part
        elif part in ["java", "python", "cuda"]:
            metadata["language"] = part
        elif part.lower() in ["code", "test"]:
            metadata["code_type"] = part.lower()
        elif part in ["ZSL", "FSL", "COT", "TOT"]:
            metadata["prompt"] = part
        elif part in ["0.5", "0.75", "1.0"]:
            if metadata["top_p"] is None:
                metadata["top_p"] = part
            else:
                metadata["temperature"] = part
        elif part.startswith("Iteration-"):
            metadata["model"] = parts[idx - 4] if idx >= 4 else "unknown"

    return metadata

def build_sentiment_prompt(reasoning: str) -> str:
    """Constructs a prompt for LLM-based sentiment analysis."""
    return f"""
Is the following feedback overall positive, neutral, or negative?

Return a JSON object with:
{{"label": "positive|neutral|negative", "justification": "..."}}

Feedback:
{reasoning}

Return only the JSON object inside triple backticks.
```json
{{ "label": "...", "justification": "..." }}
""".strip()

