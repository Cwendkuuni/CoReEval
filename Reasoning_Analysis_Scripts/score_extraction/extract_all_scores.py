# score_extraction/extract_all_scores.py

import os
import json
import logging
import pandas as pd
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)

RESULTS_ROOT = "../Results_Outputs"
SCALABRINO_DIR = os.path.join(RESULTS_ROOT, "scalabrino_direct")
OUTPUT_CSV = "aggregated_stats/all_readability_scores.csv"
Path("aggregated_stats").mkdir(exist_ok=True)

BLOCKED_MODELS = {"GEMINI", "LLAMA", "LLAMA3-LOCAL"}

def classify_likert(score: float) -> str:
    if not (1 <= score <= 5):
        return "unknown"
    if score < 2.5:
        return "unreadable"
    elif score < 3.5:
        return "neutral"
    return "readable"

def extract_info_from_path(path: str):
    parts = Path(path).parts
    try:
        idx = parts.index("Results_Outputs") + 1
        return (
            parts[idx], parts[idx+1], parts[idx+2], parts[idx+3],
            parts[idx+4], parts[idx+5].upper(), parts[idx+6],
            float(parts[idx+7]), float(parts[idx+8])
        )
    except Exception:
        return ("unknown",) * 9

def process_json(path: str, source: str, model: str, code_type: str, language: str, meta: dict, rows: list):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logging.warning(f"Failed to load {path}: {e}")
        return

    snippet_id = Path(path).stem.replace("_output-it-", "-")

    # Human
    if "groundtruth_score" in data:
        try:
            score = float(data["groundtruth_score"])
            likert = classify_likert(score)
            rows.append({
                "snippet_id": snippet_id,
                "score": score,
                "normalized_score": score,
                "likert": likert,
                "source": "HUMAN",
                "model": "HUMAN",
                "code_type": code_type,
                "language": language,
                **meta
            })
        except:
            pass

    # LLM or Scalabrino
    if "normalized_score" in data:
        try:
            score = float(data["normalized_score"])
            likert = data.get("likert_category", classify_likert(score))
            rows.append({
                "snippet_id": snippet_id,
                "score": score,
                "normalized_score": score,
                "likert": likert,
                "source": source,
                "model": model,
                "code_type": code_type,
                "language": language,
                **meta
            })
        except:
            pass

def load_all_entries() -> list:
    rows = []

    for group in ["templates", "templates-2"]:
        root = os.path.join(RESULTS_ROOT, group)
        for dirpath, _, filenames in os.walk(root):
            for f in filenames:
                if not f.endswith(".json"):
                    continue
                full_path = os.path.join(dirpath, f)
                group, persona, dataset, language, code_type, model, prompt, top_p, temperature = extract_info_from_path(full_path)
                if model in BLOCKED_MODELS:
                    continue
                source = "LLM" if "output-it-" in f else "HUMAN"
                meta = {
                    "group": group,
                    "persona": persona,
                    "dataset": dataset,
                    "prompt": prompt,
                    "top_p": top_p,
                    "temperature": temperature
                }
                process_json(full_path, source, model, code_type, language, meta, rows)

    for dataset in os.listdir(SCALABRINO_DIR):
        for language in os.listdir(os.path.join(SCALABRINO_DIR, dataset)):
            for code_type in os.listdir(os.path.join(SCALABRINO_DIR, dataset, language)):
                base_path = os.path.join(SCALABRINO_DIR, dataset, language, code_type, "SCALABRINO", "Iteration-1")
                if not os.path.exists(base_path):
                    continue
                for f in os.listdir(base_path):
                    if not f.endswith(".json"):
                        continue
                    full_path = os.path.join(base_path, f)
                    meta = {
                        "group": "scalabrino_direct",
                        "persona": "unknown",
                        "dataset": dataset,
                        "prompt": "none",
                        "top_p": -1,
                        "temperature": -1
                    }
                    process_json(full_path, "SCALABRINO", "SCALABRINO", code_type, language, meta, rows)

    return rows

def main():
    logging.info("Extracting all scores with metadata...")
    rows = load_all_entries()
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    logging.info(f"Scores extracted: {len(df)}")
    logging.info(f"Saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()

