# semantic_clustering_pipeline.py

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.io as pio

# === Configuration ===
INPUT_CSV = Path("reasoning_analysis/aggregated_stats/clustering_llm_stats.csv")
CLUSTER_OUTPUT = Path("reasoning_analysis/aggregated_stats/semantic_clusters.csv")
SUMMARY_CSV = Path("reasoning_analysis/aggregated_stats/semantic_clusters_summary.csv")
TOP10_CSV = Path("reasoning_analysis/aggregated_stats/top10_semantic_clusters.csv")
TOP10_PLOT = Path("reasoning_analysis/aggregated_stats/top10_semantic_clusters.pdf")

N_CLUSTERS = 100
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
pio.kaleido.scope.mathjax = None  # Disable MathJax for PDF export


def encode_and_cluster():
    # Load unique labels
    df = pd.read_csv(INPUT_CSV)
    labels = df["label"].tolist()
    print(f"Total unique labels: {len(labels)}")

    # Generate embeddings
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(labels, batch_size=32, show_progress_bar=True)

    # Compute cosine distance matrix
    cosine_sim = cosine_similarity(embeddings)
    distance_matrix = 1 - cosine_sim

    # Agglomerative clustering
    clustering = AgglomerativeClustering(
        n_clusters=N_CLUSTERS,
        metric='precomputed',
        linkage='average'
    )
    cluster_ids = clustering.fit_predict(distance_matrix)
    df["cluster_id"] = cluster_ids

    print(f"Number of semantic clusters found: {df['cluster_id'].nunique()}")

    # Select canonical names (best mean score per cluster)
    canonical_names = (
        df.loc[df.groupby("cluster_id")["mean_score"].idxmax()]
        .set_index("cluster_id")["label"]
        .to_dict()
    )
    df["canonical_name"] = df["cluster_id"].map(canonical_names)

    df.to_csv(CLUSTER_OUTPUT, index=False)
    print(f"Clustered data saved to {CLUSTER_OUTPUT}")


def summarize_clusters():
    df = pd.read_csv(CLUSTER_OUTPUT)
    cluster_summary = (
        df.groupby(["cluster_id", "canonical_name"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    cluster_summary["percentage"] = (cluster_summary["count"] / cluster_summary["count"].sum() * 100).round(2)

    cluster_summary.to_csv(SUMMARY_CSV, index=False)
    print(f"Cluster summary saved to {SUMMARY_CSV}")

    # Save top 10 clusters
    top10 = cluster_summary.head(10)
    top10.to_csv(TOP10_CSV, index=False)
    print(f"Top-10 clusters saved to {TOP10_CSV}")

    return top10


def plot_top10_clusters(top10_df):
    fig = px.bar(
        top10_df,
        x="percentage",
        y="canonical_name",
        orientation="h",
        text=top10_df["percentage"].astype(str) + "%",
        labels={"canonical_name": "Cluster Name", "percentage": "Percentage"}
    )

    fig.update_traces(
        textposition="auto",
        textfont_size=24
    )

    fig.update_layout(
        font=dict(size=22),
        height=600,
        width=900,
        margin=dict(t=60, b=50, l=200, r=40),
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(
            title=dict(text="Percentage (%)", font=dict(size=20)),
            tickfont=dict(size=24),
            showgrid=False
        ),
        yaxis=dict(
            title=dict(text="Cluster Name", font=dict(size=20)),
            tickfont=dict(size=24),
            showgrid=False
        ),
        title_text="Top-10 Semantic Clusters",
        title_x=0.5,
    )

    fig.write_image(str(TOP10_PLOT), scale=6)
    print(f"Top-10 barplot exported to {TOP10_PLOT}")


def main():
    encode_and_cluster()
    top10 = summarize_clusters()
    plot_top10_clusters(top10)


if __name__ == "__main__":
    main()
