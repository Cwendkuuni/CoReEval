# reasoning_analysis/aggregators/aggregate_results_aspect.py

import pandas as pd
import plotly.express as px
import plotly.io as pio
import logging
from pathlib import Path

# === CONFIGURATION ===
pio.kaleido.scope.mathjax = None
logging.basicConfig(level=logging.INFO)

CSV_PATH = "../aspect_results/aspect_mentions_openai.csv"
OUTPUT_STATS_DIR = Path("../aggregated_stats")
OUTPUT_PLOTS_DIR = Path("../plots")
ASPECT_COLUMNS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

OUTPUT_STATS_DIR.mkdir(exist_ok=True)
OUTPUT_PLOTS_DIR.mkdir(exist_ok=True)

# === UTILS ===

def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if not set(ASPECT_COLUMNS).issubset(df.columns):
        raise ValueError(f"Missing aspect columns in input file: {csv_path}")
    df_long = df.melt(
        id_vars=[col for col in df.columns if col not in ASPECT_COLUMNS],
        value_vars=ASPECT_COLUMNS,
        var_name="aspect",
        value_name="value"
    )
    df_long = df_long[df_long["value"] == 1]
    return df_long

def compute_stats(df_long: pd.DataFrame, groupby_cols: list, output_name: str) -> pd.DataFrame:
    stats = df_long.groupby(groupby_cols).size().reset_index(name="count")

    if len(groupby_cols) == 1:
        total = stats["count"].sum()
        stats["percentage"] = (stats["count"] / total * 100).round(2)
    else:
        total = stats.groupby(groupby_cols[0])["count"].transform("sum")
        stats["percentage"] = (stats["count"] / total * 100).round(2)

    csv_path = OUTPUT_STATS_DIR / f"{output_name}.csv"
    stats.to_csv(csv_path, index=False)
    logging.info(f"Stats saved to: {csv_path}")
    return stats

def plot_stats(stats_df: pd.DataFrame, x_col: str, percentage_col: str, color_col: str, title: str, output_name: str):
    fig = px.bar(
        stats_df,
        x=percentage_col,
        y=x_col,
        color=color_col if color_col else None,
        barmode="group" if color_col else "relative",
        text=stats_df[percentage_col].astype(str) + '%',
        title=title,
        orientation="h"
    )

    fig.update_traces(textposition="auto", textfont_size=24)
    fig.update_layout(
        font=dict(size=30),
        height=600,
        width=1000,
        margin=dict(t=80, b=80, l=160, r=60),
        title_x=0.5,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(
            showgrid=False,
            title=dict(text="Percentage (%)", font=dict(size=28)),
            tickfont=dict(size=24)
        ),
        yaxis=dict(
            showgrid=False,
            title=dict(text=x_col.capitalize(), font=dict(size=28)),
            tickfont=dict(size=24)
        )
    )

    pdf_path = OUTPUT_PLOTS_DIR / f"{output_name}.pdf"
    fig.write_image(str(pdf_path), scale=6)
    logging.info(f"Plot saved to: {pdf_path}")

# === MAIN ===

def main():
    logging.info(f"Loading aspect results from: {CSV_PATH}")
    df_long = load_and_prepare_data(CSV_PATH)

    if df_long.empty:
        logging.warning("No aspect detected in the input file.")
        return

    logging.info("Generating global aspect statistics...")
    stats_global = compute_stats(df_long, ["aspect"], "global_aspect_counts")
    plot_stats(stats_global, "aspect", "percentage", None, "", "global_aspect_plot")

    logging.info("Generating aspect stats by model...")
    stats_model = compute_stats(df_long, ["model", "aspect"], "aspect_counts_by_model")
    plot_stats(stats_model, "aspect", "percentage", "model", "", "aspect_by_model_plot")

    logging.info("Generating aspect stats by profile...")
    stats_profile = compute_stats(df_long, ["profile", "aspect"], "aspect_counts_by_profile")
    plot_stats(stats_profile, "aspect", "percentage", "profile", "", "aspect_by_profile_plot")

    logging.info("Generating aspect stats by prompt...")
    stats_prompt = compute_stats(df_long, ["prompt", "aspect"], "aspect_counts_by_prompt")
    plot_stats(stats_prompt, "aspect", "percentage", "prompt", "", "aspect_by_prompt_plot")

    if "iteration" in df_long.columns:
        logging.info("Generating aspect stats by iteration...")
        stats_iter = compute_stats(df_long, ["iteration", "aspect"], "aspect_counts_by_iteration")
        plot_stats(stats_iter, "aspect", "percentage", "iteration", "", "aspect_by_iteration_plot")

if __name__ == "__main__":
    main()

