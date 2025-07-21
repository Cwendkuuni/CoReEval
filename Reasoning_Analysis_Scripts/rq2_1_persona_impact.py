import pandas as pd
import numpy as np
from pathlib import Path

INPUT_CSV = "aggregated_stats/all_readability_scores.csv"
OUTPUT_CSV = "rq2_results/persona_comparison.csv"
Path("rq2_results").mkdir(exist_ok=True)

def main():
    print("📥 Loading data...")
    df = pd.read_csv(INPUT_CSV)

    # === Étape 1 : Scores humains uniques (ground truth)
    df_human = df[df["source"] == "HUMAN"][["snippet_id", "score"]]
    df_human = df_human.drop_duplicates()

    # S’il y a plusieurs scores différents par snippet_id, on prend la moyenne
    df_human = df_human.groupby("snippet_id", as_index=False)["score"].mean()
    df_human = df_human.rename(columns={"score": "groundtruth"})

    # === Étape 2 : Sélectionner les scores LLM avec persona
    df_llm = df[(df["source"] == "LLM") & (df["persona"].notnull())]

    # === Étape 3 : Jointure
    df_merged = df_llm.merge(df_human, on="snippet_id", how="inner")

    if df_merged.empty:
        print("❌ Aucune correspondance LLM/HUMAN trouvée.")
        return

    # === Étape 4 : Calcul des métriques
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

    print(f"\n✅ Persona comparison saved to: {OUTPUT_CSV}\n")
    print("📊 Résumé :")
    print(summary)

if __name__ == "__main__":
    main()

