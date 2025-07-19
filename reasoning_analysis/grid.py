# reasoning_analysis/grid.py

import os
import json
import csv
import re
import argparse
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from openai import OpenAI

# === Setup ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))

ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# === Utilities ===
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

def build_grid_prompt(reasoning):
    return f"""
You are a senior software engineering researcher.
Analyze the following readability evaluation and determine whether it addresses each of the following six aspects:
- naming
- comments
- indentation
- structure
- complexity
- clarity

For each aspect, assign:
- 0 = not mentioned
- 1 = mentioned briefly
- 2 = discussed in depth

Return ONLY the following JSON format (inside triple backticks):
```json
{{ "naming": 0-2, "comments": 0-2, "indentation": 0-2, "structure": 0-2, "complexity": 0-2, "clarity": 0-2 }}
Now evaluate this reasoning:
{reasoning}
""".strip()

# === Main Logic ===
def run_grid_analysis(input_dir, output_dir):
    files = collect_result_files(input_dir)
    rows = []
    
    for path in tqdm(files, desc="[GRID] Evaluating reasonings"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            groundtruth = float(data.get("groundtruth_score", -1))
            if not reasoning or score < 0:
                continue

            prompt = build_grid_prompt(reasoning)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300
            )
            grid_scores = extract_json_block(response.choices[0].message.content)

            normalized = round((score / 20) * 4 + 1, 2)
            category = "readable" if normalized >= 3.5 else "neutral" if normalized >= 2.5 else "unreadable"

            row = {
                "file_path": str(path),
                "score": score,
                "groundtruth_score": groundtruth,
                "normalized_score": normalized,
                "likert_category": category
            }
            row.update({aspect: grid_scores.get(aspect, "") for aspect in ASPECTS})
            rows.append(row)
        except Exception as e:
            print(f"❌ Error: {path} — {e}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "grid_scores.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ Grid analysis results saved to {out_path}")


# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_grid_analysis(args.input, args.output)
