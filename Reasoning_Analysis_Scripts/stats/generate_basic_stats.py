# stats/generate_basic_stats.py

import os
import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO)

INPUT_FILE = "../aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = Path("../aggregated_stats")
OUTPUT_DIR.mkdir(exist_ok=True)

def generate_stats():
    df = pd.read_csv(INPUT_FILE)
    df["code_type"] = df["code_type"].str.strip().str.lower()

    # Statistiques globales par source
    df.groupby("source")["score"].agg(["mean", "std", "count"]).reset_index().to_csv(
        OUTPUT_DIR / "score_comparison_by_source.csv", index=False
    )

    # Statistiques globales par modèle
    df.groupby("model")["score"].agg(["mean", "std", "count"]).reset_index().to_csv(
        OUTPUT_DIR / "score_comparison_by_model.csv", index=False
    )

    # Statistiques par source + type de code (Java uniquement)
    df_java = df[df["language"] == "java"]
    df_java.groupby(["source", "code_type"])["score"].agg(["mean", "std", "count"]).reset_index().to_csv(
        OUTPUT_DIR / "score_comparison_by_source_and_code_type.csv", index=False
    )

    logging.info("Basic readability statistics generated successfully.")

if __name__ == "__main__":
    generate_stats()

