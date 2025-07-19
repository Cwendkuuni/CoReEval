# reasoning_analysis/extraction.py

import os
import json
import csv
import re
import argparse
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from openai import OpenAI

# === Init ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))

ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# === Utils ===
def collect_result_files(input_dir):
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files

def extract_json_block(text):
    match = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    else:
        try:
            return json.loads(text.strip())
        except Exception:
            raise ValueError("JSON block not found in response")

def build_extraction_prompt(reasoning):
    return f"""
You are a software engineering researcher.

Analyze the following test readability reasoning and identify whether the author explicitly **mentions** each of the following aspects:

- naming
- comments
- indentation
- structure
- complexity
- clarity

Return a JSON object like this, where 1 means "explicitly mentioned", 0 means "not mentioned":
```json
{{ "naming": 0 or 1, "comments": 0 or 1, "indentation": 0 or 1, "structure": 0 or 1, "complexity": 0 or 1, "clarity": 0 or 1 }}
Reasoning:
{reasoning}
""".strip()

# === Main logic ===
def run_extraction(input_dir, output_dir):
    files = collect_result_files(input_dir)
    rows = []
    for path in tqdm(files, desc="[EXTRACTION] Detecting explicit aspect mentions"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue

            prompt = build_extraction_prompt(reasoning)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300
            )
            result = extract_json_block(response.choices[0].message.content)

            row = {"file_path": str(path), "score": score}
            row.update({aspect: result.get(aspect, 0) for aspect in ASPECTS})
            rows.append(row)
        except Exception as e:
            print(f"❌ Error: {path} — {e}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "aspect_mentions.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file_path", "score"] + ASPECTS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ Aspect extraction saved to {out_path}")


# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_extraction(args.input, args.output)