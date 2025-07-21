# rq2_2_prompting_impact.py

import pandas as pd
from pathlib import Path

def main():
    print("📥 Loading data...")

    input_file = Path("aggregated_stats/all_readability_scores.csv")
    output_file = Path("rq2_results/prompting_comparison.csv")
    output_file.parent.mkdir(exist_ok=True)

    # Chargement
    df = pd.read_csv(input_file)

    # Filtrage LLM uniquement
    df_llm = df[df["source"] == "LLM"].copy()
    df_human = df[df["source"] == "HUMAN"].copy()

    # Préparation des scores humains par snippet
    df_human = df_human[["snippet_id", "score"]].rename(columns={"score": "score_human"})
    df_human = df_human.drop_duplicates("snippet_id")

    # Fusion pour MAE
    df_merged = df_llm.merge(df_human, on="snippet_id", how="inner")
    df_merged["mae"] = (df_merged["score"] - df_merged["score_human"]).abs()

    # Agrégation par prompt
    summary = df_merged.groupby("prompt").agg(
        score_mean=("score", "mean"),
        score_std=("score", "std"),
        count=("score", "count"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std")
    ).reset_index().sort_values("prompt")

    # Sauvegarde
    summary.to_csv(output_file, index=False)
    print(f"\n✅ Prompting comparison saved to: {output_file}")

    # Affichage résumé
    print("\n📊 Résumé :")
    print(summary)

if __name__ == "__main__":
    main()

