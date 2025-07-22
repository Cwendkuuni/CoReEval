# reasoning_analysis/aggregators/aggregate_results_sentiment_openai.py

import os
import logging
import pandas as pd
import plotly.express as px
import plotly.io as pio

pio.kaleido.scope.mathjax = None
logging.basicConfig(level=logging.INFO)

CSV_PATH = "../sentiment_results/sentiment_openai.csv"
OUTPUT_DIR = "../sentiment_stats_openai"
COLOR_MAP = {"positive": "green", "neutral": "blue", "negative": "red"}
os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_dataframe(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["sentiment_label"] = df["sentiment_label"].str.strip().str.lower()
    return df[df["sentiment_label"].isin(COLOR_MAP)]

def export_summary(df: pd.DataFrame, group_cols: list, output_name: str, x: str):
    summary = (
        df.groupby(group_cols)
        .agg(count=("sentiment_label", "size"), mean_score=("score", "mean"))
        .reset_index()
    )
    total = summary.groupby(group_cols[0])["count"].transform("sum")
    summary["percentage"] = (summary["count"] / total * 100).round(2)
    summary.to_csv(f"{OUTPUT_DIR}/{output_name}.csv", index=False)

    fig = px.bar(
        summary,
        x=x,
        y="percentage",
        color="sentiment_label",
        barmode="group" if len(group_cols) > 1 else "relative",
        text=summary["percentage"].astype(str) + '%',
        labels={x: x.capitalize(), "percentage": "Percentage (%)", "sentiment_label": "Sentiment"},
        color_discrete_map=COLOR_MAP
    )
    fig.update_traces(textposition='outside', textfont_size=24)
    fig.update_layout(
        font=dict(size=30),
        xaxis_tickangle=-30,
        width=1000,
        height=600,
        margin=dict(t=40, b=120, l=40, r=40),
        bargap=0.15,
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False, title=dict(text="Percentage (%)", font=dict(size=26)))
    )
    fig.update_xaxes(tickfont=dict(size=24))
    fig.update_yaxes(tickfont=dict(size=24))
    fig.write_image(f"{OUTPUT_DIR}/{output_name}.pdf", format="pdf", scale=6)

def run_sentiment_aggregation():
    df = clean_dataframe(CSV_PATH)
    export_summary(df, ["sentiment_label"], "global_summary", "sentiment_label")
    export_summary(df, ["model", "sentiment_label"], "summary_by_model", "model")
    export_summary(df, ["profile", "sentiment_label"], "summary_by_profile", "profile")
    export_summary(df, ["iteration", "sentiment_label"], "summary_by_iteration", "iteration")
    logging.info(f"All sentiment plots and statistics saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    run_sentiment_aggregation()

