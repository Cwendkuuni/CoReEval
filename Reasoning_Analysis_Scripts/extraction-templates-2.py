# reasoning_analysis/extraction-templates-2.py

import os
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm

from utils import collect_result_files, extract_metadata
from llm_interface import get_llm_client

# ✅ 12 readability aspects combinant code et test
ASPECTS = [
    "structure", "nesting", "goal", "length", "inline", "flow",       # functional code
    "naming", "assertions", "code_size", "purpose", "fixture"         # unit test code
]

def build_extraction_prompt(reasoning: str) -> str:
    return f"""
You are a software engineering researcher.

Analyze the following readability reasoning and identify whether the author explicitly **mentions** each of the following aspects:

- structure
- nesting
- goal
- length
- inline
- flow
- naming
- assertions
- code_size
- purpose
- fixture

Return a JSON object like this, where 1 means "explicitly mentioned", 0 means "not mentioned":

```json
{{
  "structure": 1,
  "nesting": 0,
  "goal": 1,
  "length": 1,
  "inline": 0,
  "flow": 1,
  "naming": 1,
  "assertions": 0,
  "code_size": 1,
  "purpose": 1,
  "fixture": 0
}}
Reasoning:
{reasoning}
""".strip()

def load_already_processed(csv_path: Path) -> set:
    processed = set()
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed.add(row["file_path"])
    return processed

def run_extraction(input_dir, output_dir, llm_name, resume=False):
    llm = get_llm_client(llm_name)
    result_files = collect_result_files(input_dir)
    print(f"📁 Found {len(result_files)} JSON files in {input_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_csv = Path(output_dir) / f"aspect_mentions_{llm_name}.csv"

    skipped = 0
    written = 0
    writer = None

    processed_files = load_already_processed(out_csv) if resume else set()
    mode = "a" if out_csv.exists() and resume else "w"

    with open(out_csv, mode, newline="", encoding="utf-8") as f_out:
        for path in tqdm(result_files, desc=f"[EXTRACTION-{llm_name.upper()}]"):
            str_path = str(path)
            if str_path in processed_files:
                continue

            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                reasoning = data.get("reasoning", "")
                score = float(data.get("score", -1))
                if not reasoning or score < 0:
                    skipped += 1
                    continue

                prompt = build_extraction_prompt(reasoning)
                response = llm.query_llm(prompt, temperature=0.0, top_p=1.0)

                row = {
                    "file_path": str_path,
                    "score": score,
                    **extract_metadata(path)
                }

                # Remplir les aspects, mettre 0 si absent
                for aspect in ASPECTS:
                    row[aspect] = int(response.get(aspect, 0))

                if writer is None:
                    writer = csv.DictWriter(f_out, fieldnames=row.keys())
                    if mode == "w":
                        writer.writeheader()
                writer.writerow(row)
                written += 1

            except Exception as e:
                print(f"❌ Error: {path} — {e}")

    print(f"\n✅ Done. {written} results written to {out_csv}")
    print(f"📊 Skipped files (no valid reasoning or score < 0): {skipped}/{len(result_files)}")


# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder with reasoning JSONs")
    parser.add_argument("--output", required=True, help="Output folder for CSV")
    parser.add_argument("--llm", required=True, choices=["openai", "deepseek"], help="LLM backend to use")
    parser.add_argument("--resume", action="store_true", help="Resume from existing CSV")
    args = parser.parse_args()

    run_extraction(args.input, args.output, args.llm, resume=args.resume)
