# reasoning_analysis/clustering_llm.py

import os
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm

from utils import collect_result_files
from llm_interface import get_llm_client

def build_labeling_prompt(reasoning: str) -> str:
    return f"""
You are a software engineering researcher.
Given the following readability evaluation reasoning, summarize it into a short label or theme (max 5 words) capturing its main idea.

Return a JSON object like: {{ "label": "..." }}

Reasoning:
{reasoning}

Return only the JSON object inside triple backticks:
```json
{{ "label": "..." }}
""".strip()

def load_already_processed(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    processed = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            processed.add(row["file_path"])
    return processed

def run_llm_clustering(input_dir: str, output_dir: str, llm_name: str, resume: bool = False):
    llm = get_llm_client(llm_name)
    result_files = collect_result_files(input_dir)
    print(f"📁 Found {len(result_files)} reasoning files in {input_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / f"clustering_result_{llm_name}.csv"
    mode = "a" if output_path.exists() and resume else "w"

    processed = load_already_processed(output_path) if resume else set()
    total_skipped = 0
    total_written = 0

    with open(output_path, mode, newline="", encoding="utf-8") as f_out:
        writer = None
        for path in tqdm(result_files, desc=f"[CLUSTERING-LLM-{llm_name.upper()}]"):
            str_path = str(path)
            if str_path in processed:
                continue

            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                reasoning = data.get("reasoning", "")
                score = float(data.get("score", -1))
                if not reasoning or score < 0:
                    total_skipped += 1
                    continue

                prompt = build_labeling_prompt(reasoning)
                response = llm.query_llm(prompt, temperature=0.0, top_p=1.0)
                label = response.get("label", "unknown")

                row = {
                    "file_path": str_path,
                    "score": score,
                    "label": label
                }

                if writer is None:
                    writer = csv.DictWriter(f_out, fieldnames=row.keys())
                    if mode == "w":
                        writer.writeheader()
                writer.writerow(row)
                total_written += 1

            except Exception as e:
                print(f"❌ Error processing {path}: {e}")

    print(f"\n✅ LLM clustering done. {total_written} written — {total_skipped} skipped")
    print(f"📄 Output: {output_path}")

# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder with reasoning JSONs")
    parser.add_argument("--output", required=True, help="Output folder for clustering results")
    parser.add_argument("--llm", required=True, choices=["openai", "deepseek"], help="LLM backend to use")
    parser.add_argument("--resume", action="store_true", help="Resume from existing CSV")
    args = parser.parse_args()

    run_llm_clustering(args.input, args.output, args.llm, resume=args.resume)
