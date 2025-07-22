# stats/rq2_3_decoding_impact.py

import pandas as pd
import logging
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

INPUT_FILE = Path("aggregated_stats/all_readability_scores.csv")
OUTPUT_FILE = Path("rq2_results/decoding_correlation.csv")
OUTPUT_FILE.parent.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO)

def compute_correlations(df: pd.DataFrame, param: str) -> dict:
    subset = df[(df["source"] == "LLM") & (~df[param].isna())].copy()
    x = subset[param].astype(float)
    y = subset["score"].astype(float)
    pearson_r, pearson_p = pearsonr(x, y)
    spearman_rho, spearman_p = spearmanr(x, y)
    return {
        "parameter": param,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p
    }

def main():
    logging.info("Loading readability data...")
    df = pd.read_csv(INPUT_FILE)

    results = [compute_correlations(df, param) for param in ["temperature", "top_p"]]
    df_out = pd.DataFrame(results)
    df_out.to_csv(OUTPUT_FILE, index=False)

    logging.info(f"Decoding correlations saved to: {OUTPUT_FILE}")
    logging.info("\n" + df_out.to_string(index=False))

if __name__ == "__main__":
    main()

