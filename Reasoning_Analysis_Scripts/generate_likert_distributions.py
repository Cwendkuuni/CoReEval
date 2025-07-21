# generate_likert_distributions.py
import pandas as pd
import plotly.express as px
import plotly.io as pio
from pathlib import Path

# Désactivation MathJax pour les exports Kaleido
pio.kaleido.scope.mathjax = None

# === Configuration ===
INPUT_CSV = "aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = Path("aggregated_stats")
OUTPUT_DIR.mkdir(exist_ok=True)

LANGUAGES = ["java", "python", "cuda"]

def compute_likert_distribution(df, language):
    df_lang = df[df["language"] == language].copy()
    df_lang = df_lang[df_lang["likert"] != "unknown"]

    counts = df_lang.groupby(["source", "likert"]).size().reset_index(name="count")
    total_counts = counts.groupby("source")["count"].transform("sum")
    counts["percentage"] = (counts["count"] / total_counts * 100).round(2)

    return counts

def save_likert_csv(counts_df, language):
    output_path = OUTPUT_DIR / f"likert_distribution_{language}.csv"
    counts_df.to_csv(output_path, index=False)

def save_likert_barplot(counts_df, language):
    fig = px.bar(
        counts_df,
        x="source",
        y="percentage",
        color="likert",
        text=counts_df["percentage"].astype(str) + '%',
        color_discrete_map={
            "readable": "#2ca02c",     # green
            "neutral": "#1f77b4",      # blue
            "unreadable": "#d62728"    # red
        },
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
        bargap=0.15
    )
    fig.update_xaxes(tickfont=dict(size=16))
    fig.update_yaxes(tickfont=dict(size=16))

    output_path = OUTPUT_DIR / f"likert_boxplot_{language}.pdf"
    fig.write_image(str(output_path), format="pdf", scale=12)
    print(f"📊 Barplot sauvegardé : {output_path}")

def save_java_code_type_boxplot(df):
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
        boxmode="group"
    )
    fig.update_xaxes(tickfont=dict(size=16))
    fig.update_yaxes(tickfont=dict(size=16))

    output_path = OUTPUT_DIR / "boxplot_by_code_type_likert.pdf"
    fig.write_image(str(output_path), format="pdf", scale=3)
    print(f"📦 Boxplot sauvegardé : {output_path}")

def main():
    print("📥 Loading input data...")
    df = pd.read_csv(INPUT_CSV)

    for lang in LANGUAGES:
        print(f"📊 Processing language: {lang}")
        counts_df = compute_likert_distribution(df, lang)
        save_likert_csv(counts_df, lang)
        save_likert_barplot(counts_df, lang)

    print("📦 Generating code_type comparison (Java)...")
    save_java_code_type_boxplot(df)

    print("✅ All visualizations and CSVs saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()



###########################################################################################GOOOD AVANT HD
# # generate_likert_distributions.py

# import pandas as pd
# import plotly.express as px
# from pathlib import Path
# import plotly.io as pio

# # Désactivation MathJax pour les exports Kaleido
# pio.kaleido.scope.mathjax = None

# # === Configuration ===
# INPUT_CSV = "aggregated_stats/all_readability_scores.csv"
# OUTPUT_DIR = Path("aggregated_stats")
# OUTPUT_DIR.mkdir(exist_ok=True)

# LANGUAGES = ["java", "python", "cuda"]

# def compute_likert_distribution(df, language):
#     df_lang = df[df["language"] == language].copy()
#     df_lang = df_lang[df_lang["likert"] != "unknown"]

#     # Regrouper par source et catégorie Likert
#     counts = df_lang.groupby(["source", "likert"]).size().reset_index(name="count")

#     # Calcul des totaux par source
#     total_counts = counts.groupby("source")["count"].transform("sum")
#     counts["percentage"] = (counts["count"] / total_counts * 100).round(2)

#     return counts

# def save_likert_csv(counts_df, language):
#     output_path = OUTPUT_DIR / f"likert_distribution_{language}.csv"
#     counts_df.to_csv(output_path, index=False)

# def save_likert_barplot(counts_df, language):
#     fig = px.bar(
#         counts_df,
#         x="source",
#         y="percentage",
#         color="likert",
#         title="",
#         text="percentage",
#         color_discrete_map={
#             "readable": "#2ca02c",     # green
#             "neutral": "#1f77b4",      # blue
#             "unreadable": "#d62728"    # red
#         },
#         category_orders={"likert": ["readable", "neutral", "unreadable"]},
#         barmode="stack"
#     )
#     fig.update_layout(
#         yaxis_title="Percentage (%)",
#         xaxis_title="Source",
#         legend_title="Likert Category"
#     )
#     fig.update_traces(textposition='outside', textfont_size=14)
#     fig.write_image(str(OUTPUT_DIR / f"likert_boxplot_{language}.pdf"))

# def save_java_code_type_boxplot(df):
#     df_java = df[(df["language"] == "java") & (df["likert"] != "unknown")].copy()
#     df_java["code_type"] = df_java["code_type"].str.strip().str.lower()  # 🔧 normalisation

#     fig = px.box(
#         df_java,
#         x="code_type",
#         y="score",
#         color="source",
#         points="outliers",
#         title="",
#         category_orders={"code_type": ["code", "test"]}
#     )
#     fig.update_layout(
#         yaxis_title="Score (Likert 1–5)",
#         xaxis_title="Code Type",
#         legend_title="Source",
#         boxmode="group"
#     )
#     fig.write_image(str(OUTPUT_DIR / "boxplot_by_code_type_likert.pdf"))

# def main():
#     print("📥 Loading input data...")
#     df = pd.read_csv(INPUT_CSV)

#     for lang in LANGUAGES:
#         print(f"📊 Processing language: {lang}")
#         counts_df = compute_likert_distribution(df, lang)
#         save_likert_csv(counts_df, lang)
#         save_likert_barplot(counts_df, lang)

#     print("📦 Generating code_type comparison (Java)...")
#     save_java_code_type_boxplot(df)

#     print("✅ All visualizations and CSVs saved to:", OUTPUT_DIR)

# if __name__ == "__main__":
#     main()




##############################################################################################################################################"""
# import os
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# from pathlib import Path

# INPUT_FILE = "aggregated_stats/all_readability_scores.csv"
# OUTPUT_CSV_DIR = "aggregated_stats"
# OUTPUT_PLOT_DIR = "plots_comparison"

# Path(OUTPUT_CSV_DIR).mkdir(exist_ok=True)
# Path(OUTPUT_PLOT_DIR).mkdir(exist_ok=True)

# # === Chargement et nettoyage ===
# df = pd.read_csv(INPUT_FILE)
# df["code_type"] = df["code_type"].str.lower()
# df["likert"] = df["likert"].str.lower().str.strip()

# # ✅ Ne garder que les catégories valides
# valid_likerts = ["readable", "neutral", "unreadable"]
# df = df[df["likert"].isin(valid_likerts)]

# # === Distribution globale ===
# global_dist = df.groupby(["source", "likert"]).size().reset_index(name="count")
# global_dist["percent"] = global_dist.groupby("source")["count"].transform(lambda x: x / x.sum() * 100)
# pivot_global = global_dist.pivot(index="source", columns="likert", values="percent").fillna(0).reset_index()
# pivot_global.to_csv(os.path.join(OUTPUT_CSV_DIR, "likert_distribution_global.csv"), index=False)

# # === Distribution par type de code ===
# code_dist = df.groupby(["source", "code_type", "likert"]).size().reset_index(name="count")
# code_dist["percent"] = code_dist.groupby(["source", "code_type"])["count"].transform(lambda x: x / x.sum() * 100)
# pivot_code = code_dist.pivot_table(index=["source", "code_type"], columns="likert", values="percent").fillna(0).reset_index()
# pivot_code.to_csv(os.path.join(OUTPUT_CSV_DIR, "likert_distribution_by_code_type.csv"), index=False)

# # === Plot global (PDF) ===
# fig_global = px.bar(global_dist, x="source", y="percent", color="likert", barmode="group", title="Likert Distribution (%)")
# pio.write_image(fig_global, os.path.join(OUTPUT_PLOT_DIR, "likert_distribution_global.pdf"))

# # === Boxplot par type de code (PDF) ===
# fig_code = px.box(df, x="code_type", y="score", color="source", title="Boxplot by Code Type and Source (Java only)")
# pio.write_image(fig_code, os.path.join(OUTPUT_PLOT_DIR, "boxplot_by_code_type_likert.pdf"))

# print("✅ Likert distributions and plots generated.")

