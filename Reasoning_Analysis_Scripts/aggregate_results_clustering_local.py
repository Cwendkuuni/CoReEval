import pandas as pd
import plotly.express as px
import os
from pathlib import Path

# === Configuration ===
INPUT_FILE = "clustering_results/clustering_result_local.csv"
OUTPUT_STATS_CSV = "aggregated_stats/clustering_local_stats.csv"
OUTPUT_PLOT_PDF = "plots/clustering_local_clusters_distribution.pdf"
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

def analyze_clustering_local():
    # Load CSV
    df = pd.read_csv(INPUT_FILE)
    df = extract_metadata(df)

    # Convert cluster_id to string
    df["cluster_id"] = df["cluster_id"].astype(str)

    # === Statistiques par cluster ===
    cluster_counts = df["cluster_id"].value_counts().reset_index()
    cluster_counts.columns = ["cluster_id", "count"]

    cluster_means = df.groupby("cluster_id")["score"].mean().reset_index()
    cluster_means.columns = ["cluster_id", "mean_score"]

    stats_df = pd.merge(cluster_counts, cluster_means, on="cluster_id")

    # Ajout des pourcentages
    total = stats_df["count"].sum()
    stats_df["percentage"] = (stats_df["count"] / total * 100).round(2)

    # Tri par count
    stats_df = stats_df.sort_values(by="count", ascending=False)

    # Sauvegarde CSV
    stats_df.to_csv(OUTPUT_STATS_CSV, index=False)
    print(f"✅ Statistiques sauvegardées dans {OUTPUT_STATS_CSV}")

    # === Barplot Plotly (Top 20) ===
    fig = px.bar(
        stats_df.head(20),
        x="cluster_id",
        y="percentage",
        text=stats_df.head(20)["percentage"].astype(str) + '%',
        title="Top 20 Clusters (Local KMeans)",
        labels={"percentage": "Percentage", "cluster_id": "Cluster ID"}
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(xaxis_tickangle=-45, height=600)

    # Export PDF
    fig.write_image(OUTPUT_PLOT_PDF)
    print(f"📊 Diagramme exporté dans {OUTPUT_PLOT_PDF}")

if __name__ == "__main__":
    analyze_clustering_local()



#############################GOOD BUT NOT IN PERCENTAGES
# import pandas as pd
# import plotly.express as px
# import os
# from pathlib import Path

# # === Configuration ===
# INPUT_FILE = "clustering_results/clustering_result_local.csv"
# OUTPUT_STATS_CSV = "aggregated_stats/clustering_local_stats.csv"
# OUTPUT_PLOT_PDF = "plots/clustering_local_clusters_distribution.pdf"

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

# def analyze_clustering_local():
#     # Load CSV
#     df = pd.read_csv(INPUT_FILE)
#     df = extract_metadata(df)

#     # Convert cluster_id to string for better plotting
#     df["cluster_id"] = df["cluster_id"].astype(str)

#     # === Statistiques par cluster ===
#     cluster_counts = df["cluster_id"].value_counts().reset_index()
#     cluster_counts.columns = ["cluster_id", "count"]

#     cluster_means = df.groupby("cluster_id")["score"].mean().reset_index()
#     cluster_means.columns = ["cluster_id", "mean_score"]

#     stats_df = pd.merge(cluster_counts, cluster_means, on="cluster_id")
#     stats_df = stats_df.sort_values(by="count", ascending=False)

#     # Sauvegarder les stats
#     stats_df.to_csv(OUTPUT_STATS_CSV, index=False)
#     print(f"✅ Statistiques sauvegardées dans {OUTPUT_STATS_CSV}")

#     # === Barplot Plotly ===
#     fig = px.bar(stats_df.head(20),
#                  x="cluster_id", y="count",
#                  title="Top 20 Clusters (Local KMeans)",
#                  labels={"count": "Occurrences", "cluster_id": "Cluster ID"},
#                  text="count")
#     fig.update_traces(textposition='outside')
#     fig.update_layout(xaxis_tickangle=-45, height=600)

#     # Export PDF
#     fig.write_image(OUTPUT_PLOT_PDF)
#     print(f"📊 Diagramme exporté dans {OUTPUT_PLOT_PDF}")

# if __name__ == "__main__":
#     analyze_clustering_local()

