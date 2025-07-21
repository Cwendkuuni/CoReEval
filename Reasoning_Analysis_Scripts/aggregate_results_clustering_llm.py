import pandas as pd
import plotly.express as px
import plotly.io as pio
import os

from pathlib import Path


# Désactivation MathJax pour les exports Kaleido
pio.kaleido.scope.mathjax = None

# === Configuration ===
INPUT_FILE = "clustering_results/clustering_result_openai.csv"
OUTPUT_STATS_CSV = "aggregated_stats/clustering_llm_stats.csv"
OUTPUT_PLOT_PDF = "plots/clustering_llm_labels_distribution.pdf"
os.makedirs("aggregated_stats", exist_ok=True)
os.makedirs("plots", exist_ok=True)

def extract_metadata(df):
    """Parse metadata from file_path and enrich dataframe."""
    def parse_path(path):
        parts = Path(path).parts
        try:
            idx = parts.index("templates")
            profile = parts[idx + 1]
            dataset = parts[idx + 2]
            language = parts[idx + 3]
            code_type = parts[idx + 4]
            model = parts[idx + 5]
            prompt = parts[idx + 6]
            top_p = parts[idx + 7]
            temperature = parts[idx + 8]
        except (ValueError, IndexError):
            profile = dataset = language = code_type = model = prompt = top_p = temperature = "UNKNOWN"
        return pd.Series([profile, dataset, language, code_type, model, prompt, top_p, temperature])

    df[["profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"]] = df["file_path"].apply(parse_path)
    return df

def analyze_clustering_llm():
    # Load CSV
    df = pd.read_csv(INPUT_FILE)
    df = extract_metadata(df)

    # === Statistiques par label ===
    label_counts = df["label"].value_counts().reset_index()
    label_counts.columns = ["label", "count"]

    # Moyenne des scores par cluster
    label_means = df.groupby("label")["score"].mean().reset_index()
    label_means.columns = ["label", "mean_score"]

    # Merge
    stats_df = pd.merge(label_counts, label_means, on="label")

    # Ajout des pourcentages
    total = stats_df["count"].sum()
    stats_df["percentage"] = (stats_df["count"] / total * 100).round(2)

    # Sauvegarde CSV
    stats_df = stats_df.sort_values("count", ascending=False)
    stats_df.to_csv(OUTPUT_STATS_CSV, index=False)
    print(f"✅ Statistiques sauvegardées dans {OUTPUT_STATS_CSV}")

    # === Barplot Plotly (Top 10 par fréquence) ===
    fig = px.bar(
        stats_df.head(10),
        x="label",
        y="percentage",
        text=stats_df.head(10)["percentage"].astype(str) + '%',
        #title="Top 10 Clustering Labels (LLM)",
        title="",
        labels={"label": "Cluster Label", "percentage": "Percentage"}
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(xaxis_tickangle=-45, height=600)

    # Export PDF
    fig.write_image(OUTPUT_PLOT_PDF)
    print(f"📊 Diagramme exporté dans {OUTPUT_PLOT_PDF}")

if __name__ == "__main__":
    analyze_clustering_llm()


#############################GOOD BUT NOT IN PERCENTAGES
# import pandas as pd
# import plotly.express as px
# import os
# from pathlib import Path

# # === Configuration ===
# INPUT_FILE = "clustering_results/clustering_result_openai.csv"
# OUTPUT_STATS_CSV = "aggregated_stats/clustering_llm_stats.csv"
# OUTPUT_PLOT_PDF = "plots/clustering_llm_labels_distribution.pdf"

# def extract_metadata(df):
#     """Parse metadata from file_path and enrich dataframe."""
#     def parse_path(path):
#         parts = Path(path).parts
#         try:
#             idx = parts.index("templates")
#             profile = parts[idx + 1]
#             dataset = parts[idx + 2]
#             language = parts[idx + 3]
#             code_type = parts[idx + 4]
#             model = parts[idx + 5]
#             prompt = parts[idx + 6]
#             top_p = parts[idx + 7]
#             temperature = parts[idx + 8]
#         except (ValueError, IndexError):
#             profile = dataset = language = code_type = model = prompt = top_p = temperature = "UNKNOWN"
#         return pd.Series([profile, dataset, language, code_type, model, prompt, top_p, temperature])

#     df[["profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"]] = df["file_path"].apply(parse_path)
#     return df

# def analyze_clustering_llm():
#     # Load CSV
#     df = pd.read_csv(INPUT_FILE)
#     df = extract_metadata(df)

#     # === Statistiques par label ===
#     label_counts = df["label"].value_counts().reset_index()
#     label_counts.columns = ["label", "count"]

#     # Moyenne des scores par label
#     label_means = df.groupby("label")["score"].mean().reset_index()
#     label_means.columns = ["label", "mean_score"]

#     # Merge stats
#     stats_df = pd.merge(label_counts, label_means, on="label")

#     # Sauvegarder les stats
#     stats_df.to_csv(OUTPUT_STATS_CSV, index=False)
#     print(f"✅ Statistiques sauvegardées dans {OUTPUT_STATS_CSV}")

#     # === Barplot Plotly ===
#     fig = px.bar(stats_df.sort_values("count", ascending=False).head(10),
#                  x="label", y="count",
#                  title="Top 10 Clustering Labels (LLM)",
#                  labels={"count": "Occurrences", "label": "Cluster Label"},
#                  text="count")
#     fig.update_traces(textposition='outside')
#     fig.update_layout(xaxis_tickangle=-45, height=600)

#     # Export PDF
#     fig.write_image(OUTPUT_PLOT_PDF)
#     print(f"📊 Diagramme exporté dans {OUTPUT_PLOT_PDF}")

# if __name__ == "__main__":
#     analyze_clustering_llm()

