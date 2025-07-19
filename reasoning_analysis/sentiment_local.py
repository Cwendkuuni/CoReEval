# reasoning_analysis/sentiment_local.py

import os
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline

# Mapping des labels du modèle local
LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive"
}

# Collecte des fichiers de reasoning JSON
def collect_result_files(input_dir):
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files

# Analyse du sentiment
def run_local_sentiment(input_dir, output_dir):
    files = collect_result_files(input_dir)
    #classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")
    classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
    results = []

    for path in tqdm(files, desc="[SENTIMENT-LOCAL] Processing"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue

            result = classifier(reasoning)[0]
            label = LABEL_MAP.get(result["label"], result["label"])
            results.append({
                "file_path": str(path),
                "score": score,
                "sentiment_label": label,
                "sentiment_justification": "Local model classification"
            })
        except Exception as e:
            print(f"❌ Error: {path} — {e}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "sentiment_scores_local.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✅ Local sentiment results saved to {out_path}")

# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_local_sentiment(args.input, args.output)
