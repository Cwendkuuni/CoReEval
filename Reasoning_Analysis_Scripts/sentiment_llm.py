# reasoning_analysis/sentiment_llm.py

import json
import csv
import argparse
import logging
from pathlib import Path
from tqdm import tqdm

from utils import collect_result_files, extract_metadata, build_sentiment_prompt
from llm_interface import get_llm_client

logging.basicConfig(level=logging.INFO)

def load_already_processed(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    with open(csv_path, "r", encoding="utf-8") as f:
        return {row["file_path"] for row in csv.DictReader(f)}

def extract_iteration_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("Iteration-"):
            return part
    return "unknown"

def run_sentiment_analysis(input_dir: str, output_dir: str, llm_name: str, resume: bool = False):
    logging.info(f"Starting sentiment analysis with model: {llm_name}")
    llm = get_llm_client(llm_name)
    result_files = collect_result_files(input_dir)
    logging.info(f"Found {len(result_files)} files in {input_dir}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / f"sentiment_{llm_name}.csv"
    mode = "a" if out_csv.exists() and resume else "w"
    processed = load_already_processed(out_csv) if resume else set()

    skipped = 0
    written = 0

    with open(out_csv, mode, newline="", encoding="utf-8") as f_out:
        writer = None
        for path in tqdm(result_files, desc=f"[SENTIMENT-{llm_name.upper()}]"):
            str_path = str(path)
            if str_path in processed:
                continue

            try:
                with open(path, "r", encoding="utf-8") as f_in:
                    data = json.load(f_in)

                reasoning = data.get("reasoning", "")
                score = float(data.get("score", -1))
                if not reasoning or score < 0:
                    skipped += 1
                    continue

                prompt = build_sentiment_prompt(reasoning)
                response = llm.query_llm(prompt, temperature=0.0, top_p=1.0)
                label = response.get("label", "unknown")
                justification = response.get("justification", "")

                metadata = extract_metadata(path)
                row = {
                    "file_path": str_path,
                    "iteration": extract_iteration_from_path(path),
                    "score": score,
                    "sentiment_label": label,
                    "sentiment_justification": justification,
                    **metadata
                }

                if writer is None:
                    writer = csv.DictWriter(f_out, fieldnames=row.keys())
                    if mode == "w":
                        writer.writeheader()
                writer.writerow(row)
                written += 1

            except Exception as e:
                logging.warning(f"Error processing {path}: {e}")

    logging.info(f"Sentiment analysis completed. {written} written, {skipped} skipped.")
    logging.info(f"Results saved to: {out_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder with LLM outputs")
    parser.add_argument("--output", required=True, help="Output folder for sentiment results")
    parser.add_argument("--llm", required=True, choices=["openai", "deepseek"], help="LLM backend to use")
    parser.add_argument("--resume", action="store_true", help="Resume and skip already processed files")
    args = parser.parse_args()
    run_sentiment_analysis(args.input, args.output, args.llm, args.resume)

