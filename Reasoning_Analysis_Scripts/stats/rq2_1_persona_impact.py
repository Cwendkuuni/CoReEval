# stats/rq2_1_persona_impact.py

import pandas as pd
import numpy as np
import logging
from pathlib import Path

INPUT_CSV = Path("aggregated_stats/all_readability_scores.csv")
OUTPUT_CSV = Path("rq2_results/persona_comparison.csv")
OUTPUT_CSV.parent.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO)

def main():
    logging.info("Loading readability data...")
    df = pd.read_csv(INPUT_CSV)

    df_human = df[df["source"] == "HUMAN"][["snippet_id", "score"]].drop_duplicates()
    df_human = df_human.groupby("snippet_id", as_index=False)["score"].mean()
    df_human = df_human.rename(columns={"score": "groundtruth"})

    df_llm = df[(df["source"] == "LLM") & (df["persona"].notnull())]
    df_merged = df_llm.merge(df_human, on="snippet_id", how="inner")

    if df_merged.empty:
        logging.warning("No LLM-HUMAN overlap found.")
        return

    results = []
    for persona in df_merged["persona"].unique():
        df_p = df_merged[df_merged["persona"] == persona]
        mae = np.abs(df_p["score"] - df_p["groundtruth"])
        results.append({
            "persona": persona.lower(),
            "score_mean": df_p["score"].mean(),
            "score_std": df_p["score"].std(),
            "count": len(df_p),
            "mae_mean": mae.mean(),
            "mae_std": mae.std()
        })

    summary = pd.DataFrame(results)
    summary.to_csv(OUTPUT_CSV, index=False)
    logging.info(f"Persona comparison saved to: {OUTPUT_CSV}")
    logging.info("\n" + summary.to_string(index=False))

if __name__ == "__main__":
    main()

