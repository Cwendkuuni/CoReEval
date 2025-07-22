# stats/compute_correlations.py

import pandas as pd
import logging
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

logging.basicConfig(level=logging.INFO)

INPUT_CSV = "../aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = Path("../correlation_results")
OUTPUT_DIR.mkdir(exist_ok=True)

LANGUAGES = ["java", "python", "cuda"]
SOURCE_PAIRS = [("LLM", "HUMAN"), ("LLM", "SCALABRINO"), ("HUMAN", "SCALABRINO")]

def compute_pairwise_corr(df, lang, src1, src2):
    df_lang = df[df["language"] == lang]
    if src1 not in df_lang["source"].unique() or src2 not in df_lang["source"].unique():
        return {
            "language": lang, "source_1": src1, "source_2": src2,
            "count": 0, "pearson": None, "spearman": None,
        }

    pivot = df_lang[df_lang["source"].isin([src1, src2])].pivot_table(
        index="snippet_id", columns="source", values="score", aggfunc="first"
    ).dropna()

    if len(pivot) < 2:
        return {
            "language": lang, "source_1": src1, "source_2": src2,
            "count": len(pivot), "pearson": None, "spearman": None,
        }

    pearson_corr, _ = pearsonr(pivot[src1], pivot[src2])
    spearman_corr, _ = spearmanr(pivot[src1], pivot[src2])
    return {
        "language": lang, "source_1": src1, "source_2": src2,
        "count": len(pivot),
        "pearson": round(pearson_corr, 4),
        "spearman": round(spearman_corr, 4),
    }

def main():
    logging.info("Loading input CSV...")
    df = pd.read_csv(INPUT_CSV)

    results = []
    for lang in LANGUAGES:
        for src1, src2 in SOURCE_PAIRS:
            result = compute_pairwise_corr(df, lang, src1, src2)
            if result["count"] == 0:
                logging.warning(f"Skipping {src1} vs {src2} for {lang} (insufficient data)")
            results.append(result)

    df_results = pd.DataFrame(results)
    for lang in LANGUAGES:
        df_results[df_results["language"] == lang].to_csv(
            OUTPUT_DIR / f"correlations_{lang}.csv", index=False
        )
    logging.info("Correlations saved.")

if __name__ == "__main__":
    main()

