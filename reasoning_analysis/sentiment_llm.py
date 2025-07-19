# reasoning_analysis/sentiment_llm.py

import os
import json
import csv
import argparse
import re
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from openai import OpenAI

# === Init ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))

# === Helpers ===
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

def build_sentiment_prompt(reasoning):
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

# === Main Logic ===
def run_llm_sentiment(input_dir, output_dir):
    files = collect_result_files(input_dir)
    rows = []
    for path in tqdm(files, desc="[SENTIMENT-LLM] Processing"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue

            prompt = build_sentiment_prompt(reasoning)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300
            )
            parsed = extract_json_block(response.choices[0].message.content)
            label = parsed.get("label", "unknown")
            justification = parsed.get("justification", "")
            rows.append({
                "file_path": str(path),
                "score": score,
                "sentiment_label": label,
                "sentiment_justification": justification
            })
        except Exception as e:
            print(f"❌ Error: {path} — {e}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "sentiment_scores_llm.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ LLM sentiment results saved to {out_path}")


# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_llm_sentiment(args.input, args.output)