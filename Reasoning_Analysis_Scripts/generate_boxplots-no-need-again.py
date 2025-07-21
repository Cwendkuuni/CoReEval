#######Plus besoin de ça!
# generate_boxplots.py

import pandas as pd
import plotly.express as px
from pathlib import Path

# === CONFIGURATION ===
INPUT_CSV = "aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)

def generate_boxplot_by_model(df):
    """Boxplot des scores par modèle (LLM uniquement)"""
    df_llm = df[df["source"] == "LLM"]
    fig = px.box(df_llm, x="model", y="score", points="outliers", color="model",
                 title="Score distribution per LLM model")
    fig.update_layout(xaxis_title="LLM Model", yaxis_title="Readability Score")
    fig.write_image(str(OUTPUT_DIR / "boxplot_by_model.pdf"))
    print("📦 boxplot_by_model.pdf generated.")

def generate_boxplot_by_source(df):
    """Boxplot des scores par source (LLM, HUMAN, SCALABRINO)"""
    df_filtered = df[df["source"].isin(["LLM", "HUMAN", "SCALABRINO"])]
    fig = px.box(df_filtered, x="source", y="score", points="outliers", color="source",
                 title="Score distribution by Source")
    fig.update_layout(xaxis_title="Source", yaxis_title="Readability Score")
    fig.write_image(str(OUTPUT_DIR / "boxplot_by_source.pdf"))
    print("📦 boxplot_by_source.pdf generated.")

def main():
    print("📥 Loading input data...")
    df = pd.read_csv(INPUT_CSV)

    print("📊 Generating boxplots...")
    generate_boxplot_by_model(df)
    generate_boxplot_by_source(df)
    print("✅ All boxplots generated and saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()

