import os
import json
import csv
import argparse
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

# Optional imports
try:
    from transformers import pipeline
except ImportError:
    pipeline = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# === Setup ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1")) if os.getenv("OPENAI_API_KEY-1") else None

SENTIMENT_LABELS = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}


def collect_result_files(input_dir):
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files


def extract_json_block(text):
    import re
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

Return a JSON object with the fields:
{{"label": "positive|neutral|negative", "justification": "..."}}

Feedback:
{reasoning}
"""


def run_sentiment_analysis(input_dir, output_dir, method="local"):
    files = collect_result_files(input_dir)
    rows = []

    if method == "local":
        if pipeline is None:
            raise ImportError("Transformers not available. Please install 'transformers' package.")
        classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")

    for path in tqdm(files, desc="[SENTIMENT] Processing files"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue

            if method == "local":
                result = classifier(reasoning)[0]
                label = SENTIMENT_LABELS.get(result["label"], result["label"])
                justification = "Local model classification"

            elif method == "llm":
                if client is None:
                    raise EnvironmentError("OpenAI client not configured.")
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

            else:
                raise ValueError("Invalid method")

            rows.append({
                "file_path": str(path),
                "score": score,
                "sentiment_label": label,
                "sentiment_justification": justification
            })

        except Exception as e:
            print(f"❌ Error: {path} — {e}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_csv = Path(output_dir) / f"sentiment_scores_{method}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Sentiment analysis saved to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input directory with JSON result files")
    parser.add_argument("--output", required=True, help="Output directory for sentiment results")
    parser.add_argument("--method", choices=["local", "llm"], default="local")
    args = parser.parse_args()

    run_sentiment_analysis(args.input, args.output, args.method)
