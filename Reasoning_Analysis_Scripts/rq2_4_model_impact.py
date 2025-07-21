# rq2_4_model_impact.py

import pandas as pd
from pathlib import Path

INPUT_FILE = "aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = Path("rq2_results")
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "model_family_comparison.csv"

def main():
    print("📥 Loading data...")
    df = pd.read_csv(INPUT_FILE)

    # Ne garder que les scores LLM
    df_llm = df[df["source"] == "LLM"].copy()

    # Charger les scores humains pour le calcul de MAE
    df_human = df[df["source"] == "HUMAN"][["snippet_id", "score"]].rename(columns={"score": "score_human"})

    # ⚠️ On vérifie qu'on a bien un score unique humain par snippet
    duplicates = df_human["snippet_id"].duplicated().sum()
    if duplicates > 0:
        df_human = df_human.groupby("snippet_id")["score_human"].mean().reset_index()

    # Fusion pour calculer l'erreur entre LLM et HUMAIN
    df_merged = df_llm.merge(df_human, on="snippet_id", how="inner")
    df_merged["abs_error"] = (df_merged["score"] - df_merged["score_human"]).abs()

    # Calcul des métriques
    summary = df_merged.groupby("model").agg(
        score_mean=("score", "mean"),
        score_std=("score", "std"),
        count=("score", "count"),
        mae_mean=("abs_error", "mean"),
        mae_std=("abs_error", "std")
    ).reset_index().sort_values("score_mean", ascending=False)

    summary.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Model comparison saved to: {OUTPUT_FILE}\n")
    print("📊 Résumé :")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()

