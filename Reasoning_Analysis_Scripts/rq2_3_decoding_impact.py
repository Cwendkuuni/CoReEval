# rq2_3_decoding_impact.py

import pandas as pd
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

INPUT_FILE = "aggregated_stats/all_readability_scores.csv"
OUTPUT_FILE = Path("rq2_results/decoding_correlation.csv")

def compute_correlations(df: pd.DataFrame, param: str) -> dict:
    # Filtrage : uniquement les prédictions LLM avec paramètre non nul
    subset = df[(df["source"] == "LLM") & (~df[param].isna())]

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
    print("📥 Loading data...")
    df = pd.read_csv(INPUT_FILE)

    results = []
    for param in ["temperature", "top_p"]:
        print(f"📊 Computing correlations for {param}...")
        results.append(compute_correlations(df, param))

    df_out = pd.DataFrame(results)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\n✅ Decoding correlation saved to: {OUTPUT_FILE}\n")
    print("📊 Résumé :")
    print(df_out)

if __name__ == "__main__":
    main()

