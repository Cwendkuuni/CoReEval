# generate_basic_stats.py

import pandas as pd
import os
from pathlib import Path

# === Répertoires ===
INPUT_FILE = "aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = "aggregated_stats"
Path(OUTPUT_DIR).mkdir(exist_ok=True)

# === Chargement des données ===
df = pd.read_csv(INPUT_FILE)

# 🔧 Normalisation des valeurs "code_type"
df["code_type"] = df["code_type"].str.lower()

# === Statistiques globales par source (LLM, HUMAN, SCALABRINO) ===
df.groupby("source")["score"].agg(["mean", "std", "count"]).reset_index().to_csv(
    os.path.join(OUTPUT_DIR, "score_comparison_by_source.csv"), index=False)

# === Statistiques globales par modèle (GPT-4O, MISTRAL, etc.) ===
df.groupby("model")["score"].agg(["mean", "std", "count"]).reset_index().to_csv(
    os.path.join(OUTPUT_DIR, "score_comparison_by_model.csv"), index=False)

# ✅ Statistiques par source et type de code (seulement pour Java, avec code_type en minuscule)
df_java = df[df["language"] == "java"]
df_java.groupby(["source", "code_type"])["score"].agg(["mean", "std", "count"]).reset_index().to_csv(
    os.path.join(OUTPUT_DIR, "score_comparison_by_source_and_code_type.csv"), index=False)

print("✅ Basic stats generated.")




# ##################################################################################""
# import pandas as pd
# import os
# from pathlib import Path

# INPUT_CSV = "aggregated_stats/all_readability_scores.csv"
# OUTPUT_DIR = "aggregated_stats"
# Path(OUTPUT_DIR).mkdir(exist_ok=True)

# def main():
#     print("📊 Chargement des scores...")
#     df = pd.read_csv(INPUT_CSV)

#     print("📁 Génération des statistiques globales...")

#     # Moyennes par source (LLM, HUMAN, SCALABRINO)
#     by_source = df.groupby("source")["score"].agg(["mean", "std", "count"])
#     by_source.to_csv(os.path.join(OUTPUT_DIR, "score_comparison_by_source.csv"))
#     print("✅ score_comparison_by_source.csv généré")

#     # Moyennes par modèle (GPT-4O, CLAUDE, etc.)
#     by_model = df.groupby("model")["score"].agg(["mean", "std", "count"])
#     by_model.to_csv(os.path.join(OUTPUT_DIR, "score_comparison_by_model.csv"))
#     print("✅ score_comparison_by_model.csv généré")

#     # Moyennes par type de code (code / test)
#     by_code_type = df.groupby("code_type")["score"].agg(["mean", "std", "count"])
#     by_code_type.to_csv(os.path.join(OUTPUT_DIR, "score_comparison_by_code_type.csv"))
#     print("✅ score_comparison_by_code_type.csv généré")

#     print("🎉 Statistiques de base générées avec succès.")

# if __name__ == "__main__":
#     main()

