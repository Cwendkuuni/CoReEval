# reasoning_analysis/sentiment_local.py

import json
import csv
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline

from utils import collect_result_files, extract_metadata

logging.basicConfig(level=logging.INFO)

LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive"
}

def load_already_processed(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "file_path" not in reader.fieldnames:
            raise ValueError(f"The CSV file {csv_path} does not contain a 'file_path' column.")
        return {row["file_path"] for row in reader}

def extract_iteration_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("Iteration-"):
            return part
    return "unknown"

def run_local_sentiment(input_dir: str, output_dir: str, resume: bool = False):
    result_files = collect_result_files(input_dir)
    logging.info(f"Found {len(result_files)} reasoning files in {input_dir}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "sentiment_local.csv"

    processed_files = load_already_processed(out_csv) if resume else set()
    classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")

    mode = "a" if out_csv.exists() and resume else "w"
    skipped = 0

    with open(out_csv, mode, newline="", encoding="utf-8") as f_out:
        writer = None
        for path in tqdm(result_files, desc="Sentiment analysis"):
            str_path = str(path)
            if str_path in processed_files:
                skipped += 1
                continue

            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                reasoning = data.get("reasoning", "")
                score = float(data.get("score", -1))
                if not reasoning or score < 0:
                    skipped += 1
                    continue

                result = classifier(reasoning)[0]
                label = LABEL_MAP.get(result["label"], "unknown")

                metadata = extract_metadata(path)
                row = {
                    "file_path": str_path,
                    "iteration": extract_iteration_from_path(path),
                    "score": score,
                    "sentiment_label": label,
                    "sentiment_justification": "Local model classification",
                    **metadata
                }

                if writer is None:
                    writer = csv.DictWriter(f_out, fieldnames=row.keys())
                    if mode == "w":
                        writer.writeheader()

                writer.writerow(row)

            except Exception as e:
                logging.warning(f"Error while processing {path}: {e}")

    logging.info(f"Sentiment analysis complete. Results saved to {out_csv}")
    logging.info(f"Skipped {skipped} files (missing or invalid content)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory with reasoning JSON files")
    parser.add_argument("--output", required=True, help="Directory to save sentiment CSV")
    parser.add_argument("--resume", action="store_true", help="Resume from existing results")
    args = parser.parse_args()
    run_local_sentiment(args.input, args.output, resume=args.resume)

