# reasoning_analysis/aggregators/aggregate_results_clustering_llm.py

import os
import pandas as pd
import plotly.express as px
import plotly.io as pio
import logging
from pathlib import Path

pio.kaleido.scope.mathjax = None
logging.basicConfig(level=logging.INFO)

INPUT_FILE = "clustering_results/clustering_result_openai.csv"
OUTPUT_STATS_CSV = "aggregated_stats/clustering_llm_stats.csv"
OUTPUT_PLOT_PDF = "plots/clustering_llm_labels_distribution.pdf"

os.makedirs("aggregated_stats", exist_ok=True)
os.makedirs("plots", exist_ok=True)

def extract_metadata_from_path(path: str) -> pd.Series:
    parts = Path(path).parts
    try:
        idx = parts.index("templates")
        return pd.Series({
            "profile": parts[idx + 1],
            "dataset": parts[idx + 2],
            "language": parts[idx + 3],
            "code_type": parts[idx + 4],
            "model": parts[idx + 5],
            "prompt": parts[idx + 6],
            "top_p": parts[idx + 7],
            "temperature": parts[idx + 8],
        })
    except (ValueError, IndexError):
        return pd.Series({key: "UNKNOWN" for key in [
            "profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"
        ]})

def analyze_clustering_results():
    df = pd.read_csv(INPUT_FILE)
    df = df.join(df["file_path"].apply(extract_metadata_from_path))

    label_stats = (
        df.groupby("label")
        .agg(count=("label", "size"), mean_score=("score", "mean"))
        .reset_index()
        .sort_values("count", ascending=False)
    )
    label_stats["percentage"] = (label_stats["count"] / label_stats["count"].sum() * 100).round(2)
    label_stats.to_csv(OUTPUT_STATS_CSV, index=False)
    logging.info(f"Saved clustering stats to {OUTPUT_STATS_CSV}")

    fig = px.bar(
        label_stats.head(10),
        x="label",
        y="percentage",
        text=label_stats.head(10)["percentage"].astype(str) + '%',
        title="",
        labels={"label": "Cluster Label", "percentage": "Percentage (%)"}
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(xaxis_tickangle=-45, height=600)
    fig.write_image(OUTPUT_PLOT_PDF)
    logging.info(f"PDF saved to {OUTPUT_PLOT_PDF}")

if __name__ == "__main__":
    analyze_clustering_results()

