# stats/generate_likert_distributions.py

import logging
import pandas as pd
import plotly.express as px
import plotly.io as pio
from pathlib import Path

logging.basicConfig(level=logging.INFO)
pio.kaleido.scope.mathjax = None

INPUT_CSV = "../aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = Path("../aggregated_stats")
OUTPUT_DIR.mkdir(exist_ok=True)

LANGUAGES = ["java", "python", "cuda"]
LIKERT_COLORS = {
    "readable": "#2ca02c",     # green
    "neutral": "#1f77b4",      # blue
    "unreadable": "#d62728"    # red
}

def compute_likert_distribution(df: pd.DataFrame, language: str) -> pd.DataFrame:
    df_lang = df[df["language"] == language].copy()
    df_lang = df_lang[df_lang["likert"] != "unknown"]

    counts = df_lang.groupby(["source", "likert"]).size().reset_index(name="count")
    total_counts = counts.groupby("source")["count"].transform("sum")
    counts["percentage"] = (counts["count"] / total_counts * 100).round(2)

    return counts

def save_likert_csv(counts_df: pd.DataFrame, language: str):
    output_path = OUTPUT_DIR / f"likert_distribution_{language}.csv"
    counts_df.to_csv(output_path, index=False)

def save_likert_barplot(counts_df: pd.DataFrame, language: str):
    fig = px.bar(
        counts_df,
        x="source",
        y="percentage",
        color="likert",
        text=counts_df["percentage"].astype(str) + '%',
        color_discrete_map=LIKERT_COLORS,
        category_orders={"likert": ["readable", "neutral", "unreadable"]},
        barmode="stack",
        title=""
    )
    fig.update_traces(textposition='outside', textfont_size=16)
    fig.update_layout(
        font=dict(size=18),
        yaxis_title="Percentage (%)",
        xaxis_title="Source",
        legend_title="Likert Category",
        xaxis_tickangle=-25,
        width=1000,
        height=600,
        margin=dict(t=50, b=120, l=80, r=80),
        bargap=0.15,
        plot_bgcolor="white",
        paper_bgcolor="white"
    )
    fig.update_xaxes(tickfont=dict(size=16))
    fig.update_yaxes(tickfont=dict(size=16))

    output_path = OUTPUT_DIR / f"likert_boxplot_{language}.pdf"
    fig.write_image(str(output_path), format="pdf", scale=12)

def save_java_code_type_boxplot(df: pd.DataFrame):
    df_java = df[(df["language"] == "java") & (df["likert"] != "unknown")].copy()
    df_java["code_type"] = df_java["code_type"].str.strip().str.lower()

    fig = px.box(
        df_java,
        x="code_type",
        y="score",
        color="source",
        points="outliers",
        category_orders={"code_type": ["code", "test"]},
        title=""
    )
    fig.update_layout(
        font=dict(size=18),
        yaxis_title="Score (Likert 1–5)",
        xaxis_title="Code Type",
        legend_title="Source",
        width=1000,
        height=600,
        margin=dict(t=40, b=120, l=80, r=80),
        boxmode="group",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )
    fig.update_xaxes(tickfont=dict(size=16))
    fig.update_yaxes(tickfont=dict(size=16))

    output_path = OUTPUT_DIR / "boxplot_by_code_type_likert.pdf"
    fig.write_image(str(output_path), format="pdf", scale=3)

def main():
    logging.info("Loading readability score data...")
    df = pd.read_csv(INPUT_CSV)

    for lang in LANGUAGES:
        logging.info(f"Processing Likert distribution for language: {lang}")
        counts_df = compute_likert_distribution(df, lang)
        save_likert_csv(counts_df, lang)
        save_likert_barplot(counts_df, lang)

    logging.info("Generating code_type comparison for Java...")
    save_java_code_type_boxplot(df)

    logging.info("All Likert visualizations and CSVs have been saved.")

if __name__ == "__main__":
    main()

