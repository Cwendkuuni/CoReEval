# stats/rq2_2_prompting_impact.py

import pandas as pd
import logging
from pathlib import Path

INPUT_FILE = Path("aggregated_stats/all_readability_scores.csv")
OUTPUT_FILE = Path("rq2_results/prompting_comparison.csv")
OUTPUT_FILE.parent.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO)

def main():
    logging.info("Loading readability data...")
    df = pd.read_csv(INPUT_FILE)

    df_llm = df[df["source"] == "LLM"]
    df_human = df[df["source"] == "HUMAN"][["snippet_id", "score"]].drop_duplicates("snippet_id")
    df_human = df_human.rename(columns={"score": "score_human"})

    df_merged = df_llm.merge(df_human, on="snippet_id", how="inner")
    df_merged["mae"] = (df_merged["score"] - df_merged["score_human"]).abs()

    summary = df_merged.groupby("prompt").agg(
        score_mean=("score", "mean"),
        score_std=("score", "std"),
        count=("score", "count"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std")
    ).reset_index().sort_values("prompt")

    summary.to_csv(OUTPUT_FILE, index=False)
    logging.info(f"Prompting comparison saved to: {OUTPUT_FILE}")
    logging.info("\n" + summary.to_string(index=False))

if __name__ == "__main__":
    main()

