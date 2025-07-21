import os
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline

from utils import collect_result_files, extract_metadata

# LABEL_MAP = {
#     "LABEL_0": "negative",
#     "LABEL_1": "neutral",
#     "LABEL_2": "positive"
# }

LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive"
}


def load_already_processed(csv_path):
    processed = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "file_path" not in reader.fieldnames:
            raise ValueError(f"❌ The CSV file {csv_path} does not contain a 'file_path' column.")
        for row in reader:
            processed.add(row["file_path"])
    return processed


def run_local_sentiment(input_dir, output_dir, resume=False):
    result_files = collect_result_files(input_dir)
    print(f"📁 Found {len(result_files)} JSON files in {input_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_csv = Path(output_dir) / "sentiment_local.csv"

    processed_files = load_already_processed(out_csv) if resume and out_csv.exists() else set()
    n_skipped = 0
    classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")

    mode = "a" if resume and out_csv.exists() else "w"
    with open(out_csv, mode, newline="", encoding="utf-8") as f_out:
        writer = None

        for path in tqdm(result_files, desc="[SENTIMENT-LOCAL]"):
            str_path = str(path)

            if str_path in processed_files:
                n_skipped += 1
                continue

            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                reasoning = data.get("reasoning", "")
                score = float(data.get("score", -1))
                if not reasoning or score < 0:
                    n_skipped += 1
                    continue

                result = classifier(reasoning)[0]
                label = LABEL_MAP.get(result["label"], "unknown")

                metadata = extract_metadata(path)
                row = {
                    "file_path": str_path,
                    "score": score,
                    "sentiment_label": label,
                    "sentiment_justification": "Local model classification",
                    "profile": metadata.get("profile", ""),
                    "dataset": metadata.get("dataset", ""),
                    "language": metadata.get("language", ""),
                    "code_type": metadata.get("code_type", ""),
                    "model": metadata.get("model", ""),
                    "prompt": metadata.get("prompt", ""),
                    "top_p": metadata.get("top_p", ""),
                    "temperature": metadata.get("temperature", "")
                }

                if writer is None:
                    writer = csv.DictWriter(f_out, fieldnames=row.keys())
                    if mode == "w":
                        writer.writeheader()

                writer.writerow(row)

            except Exception as e:
                print(f"❌ Error while processing {path}: {e}")

    print(f"\n✅ Local sentiment results saved to {out_csv}")
    print(f"📊 Skipped files (no reasoning, score < 0, or already processed): {n_skipped}/{len(result_files)}")


# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder with LLM outputs")
    parser.add_argument("--output", required=True, help="Output folder for sentiment CSV")
    parser.add_argument("--resume", action="store_true", help="Skip already processed files")
    args = parser.parse_args()

    run_local_sentiment(args.input, args.output, resume=args.resume)


#####################FIRST GOOD WITHOUT CONTROL EXIST

# reasoning_analysis/sentiment_local.py

# import os
# import json
# import csv
# import argparse
# from pathlib import Path
# from tqdm import tqdm
# from transformers import pipeline

# from utils import collect_result_files, extract_metadata

# LABEL_MAP = {
#     "LABEL_0": "negative",
#     "LABEL_1": "neutral",
#     "LABEL_2": "positive"
# }


# def load_already_processed(csv_path):
#     processed = set()
#     if csv_path.exists():
#         with open(csv_path, "r", encoding="utf-8") as f:
#             reader = csv.DictReader(f)
#             for row in reader:
#                 processed.add(row["file_path"])
#     return processed


# def run_local_sentiment(input_dir, output_dir, resume=False):
#     result_files = collect_result_files(input_dir)
#     print(f"📁 Found {len(result_files)} JSON files in {input_dir}")

#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     out_csv = Path(output_dir) / "sentiment_local.csv"

#     processed_files = load_already_processed(out_csv) if resume else set()
#     n_skipped = 0
#     classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")

#     with open(out_csv, "a" if resume else "w", newline="", encoding="utf-8") as f_out:
#         writer = None

#         for path in tqdm(result_files, desc="[SENTIMENT-LOCAL]"):
#             str_path = str(path)

#             if str_path in processed_files:
#                 n_skipped += 1
#                 continue

#             try:
#                 with open(path, "r", encoding="utf-8") as f:
#                     data = json.load(f)

#                 reasoning = data.get("reasoning", "")
#                 score = float(data.get("score", -1))
#                 if not reasoning or score < 0:
#                     n_skipped += 1
#                     continue

#                 result = classifier(reasoning)[0]
#                 label = LABEL_MAP.get(result["label"], "unknown")

#                 metadata = extract_metadata(path)
#                 row = {
#                     "file_path": str_path,
#                     "score": score,
#                     "sentiment_label": label,
#                     "sentiment_justification": "Local model classification",
#                     "profile": metadata.get("profile", ""),
#                     "dataset": metadata.get("dataset", ""),
#                     "language": metadata.get("language", ""),
#                     "code_type": metadata.get("code_type", ""),
#                     "model": metadata.get("model", ""),
#                     "prompt": metadata.get("prompt", ""),
#                     "top_p": metadata.get("top_p", ""),
#                     "temperature": metadata.get("temperature", "")
#                 }


#                 if writer is None:
#                     writer = csv.DictWriter(f_out, fieldnames=row.keys())
#                     if not resume:
#                         writer.writeheader()

#                 writer.writerow(row)

#             except Exception as e:
#                 print(f"❌ Error: {path} — {e}")

#     print(f"\n✅ Local sentiment results saved to {out_csv}")
#     print(f"📊 Skipped files (no reasoning, score < 0, or already processed): {n_skipped}/{len(result_files)}")


# # === CLI ===
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input", required=True, help="Folder with LLM outputs")
#     parser.add_argument("--output", required=True, help="Output folder for sentiment CSV")
#     parser.add_argument("--resume", action="store_true", help="Skip already processed files")
#     args = parser.parse_args()

#     run_local_sentiment(args.input, args.output, resume=args.resume)

