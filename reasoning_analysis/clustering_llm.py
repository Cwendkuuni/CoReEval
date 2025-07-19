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

# === Utils ===
def collect_result_files(input_dir):
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files

def extract_label_from_response(text):
    match = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    else:
        try:
            return json.loads(text.strip())
        except Exception:
            raise ValueError("JSON block not found in response")

def build_labeling_prompt(reasoning):
    return f"""
You are a software engineering researcher.
Given the following readability evaluation reasoning, summarize it into a short label or theme (max 5 words) capturing its main idea.

Return JSON: {{ "label": "..." }}

Reasoning:
{reasoning}

Return only the JSON object inside triple backticks.
```json
{{ "label": "..." }}
""".strip()

# === Main Logic ===
def run_llm_labeling(input_dir, output_dir):
    files = collect_result_files(input_dir)
    rows = []

    for path in tqdm(files, desc="[LLM-CLUSTERING] Generating labels"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue
            prompt = build_labeling_prompt(reasoning)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=100
            )
            parsed = extract_label_from_response(response.choices[0].message.content)
            label = parsed.get("label", "unknown")
            rows.append({
                "file_path": str(path),
                "score": score,
                "label": label
            })
        except Exception as e:
            print(f"❌ Error: {path} — {e}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "clustering_result_llm.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file_path", "score", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ LLM-based clustering results saved to {out_path}")

# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_llm_labeling(args.input, args.output)

