import pandas as pd
import plotly.express as px
import plotly.io as pio
from pathlib import Path

# Désactivation de MathJax pour les exports Kaleido
pio.kaleido.scope.mathjax = None

# === CONFIGURATION ===
CSV_PATH = "aspect_results/aspect_mentions_openai.csv"
OUTPUT_STATS_DIR = Path("aggregated_stats")
OUTPUT_PLOTS_DIR = Path("plots")
ASPECT_COLUMNS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# === UTILS ===
def load_and_prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    df_long = df.melt(
        id_vars=["file_path", "score", "profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"],
        value_vars=ASPECT_COLUMNS,
        var_name="aspect",
        value_name="value"
    )
    df_long = df_long[df_long["value"] == 1]
    return df_long

def compute_stats_with_percentage(df_long, groupby_cols, output_name):
    stats = df_long.groupby(groupby_cols).size().reset_index(name="count")

    if len(groupby_cols) == 1:
        total = stats["count"].sum()
        stats["percentage"] = (stats["count"] / total * 100).round(2)
    else:
        main_col = groupby_cols[0]
        totals = stats.groupby(main_col)["count"].transform("sum")
        stats["percentage"] = (stats["count"] / totals * 100).round(2)

    stats_path = OUTPUT_STATS_DIR / f"{output_name}.csv"
    stats.to_csv(stats_path, index=False)
    print(f"📄 Stats saved to: {stats_path}")
    return stats

def plot_stats_percentage(stats_df, x_col, percentage_col, color_col, title, output_name):
    fig = px.bar(
        stats_df,
        x=percentage_col,
        y=x_col,
        color=color_col if color_col else None,
        barmode="group" if color_col else "relative",
        text=stats_df[percentage_col].astype(str) + '%',
        title=title,
        orientation='h',  # barres horizontales
    )

    fig.update_traces(
        textposition='auto',
        textfont_size=24
    )
    fig.update_layout(
        font=dict(size=30),
        height=600,
        width=1000,
        margin=dict(t=80, b=80, l=160, r=60),
        title_x=0.5,
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(showgrid=False, title=dict(text="Percentage (%)", font=dict(size=28)), tickfont=dict(size=24)),
        yaxis=dict(showgrid=False, title=dict(text=x_col.capitalize(), font=dict(size=28)), tickfont=dict(size=24))
    )

    pdf_path = OUTPUT_PLOTS_DIR / f"{output_name}.pdf"
    fig.write_image(str(pdf_path), width=1000, height=600, scale=6)
    print(f"📊 Plot saved to: {pdf_path}")


# === MAIN PIPELINE ===
def main():
    print(f"🔍 Loading and transforming: {CSV_PATH}")
    df_long = load_and_prepare_data(CSV_PATH)

    if df_long.empty:
        print("❌ No aspect detected in the file.")
        return

    OUTPUT_STATS_DIR.mkdir(exist_ok=True)
    OUTPUT_PLOTS_DIR.mkdir(exist_ok=True)

    # === 1. Global aspect frequencies ===
    stats_global = compute_stats_with_percentage(df_long, ["aspect"], "global_aspect_counts")
    plot_stats_percentage(stats_global, "aspect", "percentage", None, "", "global_aspect_plot")

    # === 2. By model ===
    stats_model = compute_stats_with_percentage(df_long, ["model", "aspect"], "aspect_counts_by_model")
    plot_stats_percentage(stats_model, "aspect", "percentage", "model", "", "aspect_by_model_plot")

    # === 3. By profile ===
    stats_profile = compute_stats_with_percentage(df_long, ["profile", "aspect"], "aspect_counts_by_profile")
    plot_stats_percentage(stats_profile, "aspect", "percentage", "profile", "", "aspect_by_profile_plot")

    # === 4. By prompt ===
    stats_prompt = compute_stats_with_percentage(df_long, ["prompt", "aspect"], "aspect_counts_by_prompt")
    plot_stats_percentage(stats_prompt, "aspect", "percentage", "prompt", "", "aspect_by_prompt_plot")


if __name__ == "__main__":
    main()



# ###GODD VERSION HARMONIZE GOOOOOD
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# from pathlib import Path

# # Désactivation de MathJax pour les exports Kaleido
# pio.kaleido.scope.mathjax = None

# # === CONFIGURATION ===
# CSV_PATH = "aspect_results/aspect_mentions_openai.csv"
# OUTPUT_STATS_DIR = Path("aggregated_stats")
# OUTPUT_PLOTS_DIR = Path("plots")
# ASPECT_COLUMNS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# # === UTILS ===
# def load_and_prepare_data(csv_path):
#     df = pd.read_csv(csv_path)
#     df_long = df.melt(
#         id_vars=["file_path", "score", "profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"],
#         value_vars=ASPECT_COLUMNS,
#         var_name="aspect",
#         value_name="value"
#     )
#     df_long = df_long[df_long["value"] == 1]
#     return df_long

# def compute_stats_with_percentage(df_long, groupby_cols, output_name):
#     stats = df_long.groupby(groupby_cols).size().reset_index(name="count")
    
#     # Ajout des pourcentages par groupe principal (ex: modèle, profil, etc.)
#     if len(groupby_cols) == 1:
#         total = stats["count"].sum()
#         stats["percentage"] = (stats["count"] / total * 100).round(2)
#     else:
#         main_col = groupby_cols[0]
#         totals = stats.groupby(main_col)["count"].transform("sum")
#         stats["percentage"] = (stats["count"] / totals * 100).round(2)

#     stats_path = OUTPUT_STATS_DIR / f"{output_name}.csv"
#     stats.to_csv(stats_path, index=False)
#     print(f"📄 Stats saved to: {stats_path}")
#     return stats

# def plot_stats_percentage(stats_df, x_col, percentage_col, color_col, title, output_name):
#     fig = px.bar(
#         stats_df,
#         x=percentage_col,
#         y=x_col,
#         color=color_col if color_col else None,
#         barmode="group" if color_col else "relative",
#         text=stats_df[percentage_col].astype(str) + '%',
#         title=title,
#         orientation='h',  # 👈 barres horizontales
#     )

#     # Style pro
#     fig.update_traces(
#         textposition='outside',
#         textfont_size=14
#     )
#     fig.update_layout(
#         font=dict(size=18),
#         height=600,
#         width=900,
#         margin=dict(t=60, b=60, l=120, r=40),
#         title_x=0.5,
#         plot_bgcolor='white',
#         paper_bgcolor='white',
#         xaxis=dict(showgrid=False),
#         yaxis=dict(showgrid=False)
#     )
#     fig.update_xaxes(title_text="Percentage (%)", tickfont=dict(size=16))
#     fig.update_yaxes(title_text=x_col.capitalize(), tickfont=dict(size=16))

#     # Export PDF haute résolution
#     pdf_path = OUTPUT_PLOTS_DIR / f"{output_name}.pdf"
#     fig.write_image(str(pdf_path), width=900, height=600, scale=12)
#     print(f"📊 Plot saved to: {pdf_path}")


# # === MAIN PIPELINE ===
# def main():
#     print(f"🔍 Loading and transforming: {CSV_PATH}")
#     df_long = load_and_prepare_data(CSV_PATH)

#     if df_long.empty:
#         print("❌ No aspect detected in the file.")
#         return

#     OUTPUT_STATS_DIR.mkdir(exist_ok=True)
#     OUTPUT_PLOTS_DIR.mkdir(exist_ok=True)

#     # === 1. Global aspect frequencies ===
#     stats_global = compute_stats_with_percentage(df_long, ["aspect"], "global_aspect_counts")
#     plot_stats_percentage(stats_global, "aspect", "percentage", None, "", "global_aspect_plot")

#     # === 2. By model ===
#     stats_model = compute_stats_with_percentage(df_long, ["model", "aspect"], "aspect_counts_by_model")
#     plot_stats_percentage(stats_model, "aspect", "percentage", "model", "", "aspect_by_model_plot")

#     # === 3. By profile ===
#     stats_profile = compute_stats_with_percentage(df_long, ["profile", "aspect"], "aspect_counts_by_profile")
#     plot_stats_percentage(stats_profile, "aspect", "percentage", "profile", "", "aspect_by_profile_plot")

#     # === 4. By prompt ===
#     stats_prompt = compute_stats_with_percentage(df_long, ["prompt", "aspect"], "aspect_counts_by_prompt")
#     plot_stats_percentage(stats_prompt, "aspect", "percentage", "prompt", "", "aspect_by_prompt_plot")


# if __name__ == "__main__":
#     main()

#########################################################################################################""""GOOD AFTER HD BEFORE ANIL COMMENTS
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# from pathlib import Path

# # Désactivation de MathJax pour les exports Kaleido
# pio.kaleido.scope.mathjax = None

# # === CONFIGURATION ===
# CSV_PATH = "aspect_results/aspect_mentions_openai.csv"
# OUTPUT_STATS_DIR = Path("aggregated_stats")
# OUTPUT_PLOTS_DIR = Path("plots")
# ASPECT_COLUMNS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# # === UTILS ===
# def load_and_prepare_data(csv_path):
#     df = pd.read_csv(csv_path)
#     df_long = df.melt(
#         id_vars=["file_path", "score", "profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"],
#         value_vars=ASPECT_COLUMNS,
#         var_name="aspect",
#         value_name="value"
#     )
#     df_long = df_long[df_long["value"] == 1]
#     return df_long

# def compute_stats_with_percentage(df_long, groupby_cols, output_name):
#     stats = df_long.groupby(groupby_cols).size().reset_index(name="count")
    
#     # Ajout des pourcentages par groupe principal (ex: modèle, profil, etc.)
#     if len(groupby_cols) == 1:
#         total = stats["count"].sum()
#         stats["percentage"] = (stats["count"] / total * 100).round(2)
#     else:
#         main_col = groupby_cols[0]
#         totals = stats.groupby(main_col)["count"].transform("sum")
#         stats["percentage"] = (stats["count"] / totals * 100).round(2)

#     stats_path = OUTPUT_STATS_DIR / f"{output_name}.csv"
#     stats.to_csv(stats_path, index=False)
#     print(f"📄 Stats saved to: {stats_path}")
#     return stats

# def plot_stats_percentage(stats_df, x_col, percentage_col, color_col, title, output_name):
#     fig = px.bar(
#         stats_df,
#         x=x_col,
#         y=percentage_col,
#         color=color_col if color_col else None,
#         barmode="group" if color_col else "relative",
#         text=stats_df[percentage_col].astype(str) + '%',
#         title=title
#     )

#     # Mise en page (texte lisible + marges + taille fig)
#     fig.update_traces(
#         textposition='outside',
#         textfont_size=16
#     )
#     fig.update_layout(
#         font=dict(size=18),
#         xaxis_title=x_col.capitalize(),
#         yaxis_title="Percentage (%)",
#         xaxis_tickangle=-35,
#         height=600,
#         width=800,
#         margin=dict(t=60, b=160, l=80, r=80),
#         title_x=0.5,
#     )
#     fig.update_xaxes(tickfont=dict(size=16))
#     fig.update_yaxes(tickfont=dict(size=16))

#     # Export PDF haute résolution
#     pdf_path = OUTPUT_PLOTS_DIR / f"{output_name}.pdf"
#     fig.write_image(str(pdf_path), width=800, height=600, scale=12)
#     print(f"📊 Plot saved to: {pdf_path}")

# # === MAIN PIPELINE ===
# def main():
#     print(f"🔍 Loading and transforming: {CSV_PATH}")
#     df_long = load_and_prepare_data(CSV_PATH)

#     if df_long.empty:
#         print("❌ No aspect detected in the file.")
#         return

#     OUTPUT_STATS_DIR.mkdir(exist_ok=True)
#     OUTPUT_PLOTS_DIR.mkdir(exist_ok=True)

#     # === 1. Global aspect frequencies ===
#     stats_global = compute_stats_with_percentage(df_long, ["aspect"], "global_aspect_counts")
#     plot_stats_percentage(stats_global, "aspect", "percentage", None, "", "global_aspect_plot")

#     # === 2. By model ===
#     stats_model = compute_stats_with_percentage(df_long, ["model", "aspect"], "aspect_counts_by_model")
#     plot_stats_percentage(stats_model, "aspect", "percentage", "model", "", "aspect_by_model_plot")

#     # === 3. By profile ===
#     stats_profile = compute_stats_with_percentage(df_long, ["profile", "aspect"], "aspect_counts_by_profile")
#     plot_stats_percentage(stats_profile, "aspect", "percentage", "profile", "", "aspect_by_profile_plot")

#     # === 4. By prompt ===
#     stats_prompt = compute_stats_with_percentage(df_long, ["prompt", "aspect"], "aspect_counts_by_prompt")
#     plot_stats_percentage(stats_prompt, "aspect", "percentage", "prompt", "", "aspect_by_prompt_plot")


# if __name__ == "__main__":
#     main()

#########################################################################################################""""GOOD BEFORE HD
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# import os
# from pathlib import Path

# # Désactivation MathJax pour les exports Kaleido
# pio.kaleido.scope.mathjax = None


# # === CONFIGURATION ===
# CSV_PATH = "aspect_results/aspect_mentions_openai.csv"
# OUTPUT_STATS_DIR = Path("aggregated_stats")
# OUTPUT_PLOTS_DIR = Path("plots")
# ASPECT_COLUMNS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# # === UTILS ===
# def load_and_prepare_data(csv_path):
#     df = pd.read_csv(csv_path)
#     df_long = df.melt(
#         id_vars=["file_path", "score", "profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"],
#         value_vars=ASPECT_COLUMNS,
#         var_name="aspect",
#         value_name="value"
#     )
#     df_long = df_long[df_long["value"] == 1]
#     return df_long

# def compute_stats_with_percentage(df_long, groupby_cols, output_name):
#     stats = df_long.groupby(groupby_cols).size().reset_index(name="count")
    
#     # Ajout des pourcentages par groupe principal (ex: modèle, profil, etc.)
#     if len(groupby_cols) == 1:
#         total = stats["count"].sum()
#         stats["percentage"] = (stats["count"] / total * 100).round(2)
#     else:
#         main_col = groupby_cols[0]
#         totals = stats.groupby(main_col)["count"].transform("sum")
#         stats["percentage"] = (stats["count"] / totals * 100).round(2)

#     stats_path = OUTPUT_STATS_DIR / f"{output_name}.csv"
#     stats.to_csv(stats_path, index=False)
#     print(f"📄 Stats saved to: {stats_path}")
#     return stats

# def plot_stats_percentage(stats_df, x_col, percentage_col, color_col, title, output_name):
#     fig = px.bar(
#         stats_df,
#         x=x_col,
#         y=percentage_col,
#         color=color_col if color_col else None,
#         barmode="group" if color_col else "relative",
#         text=stats_df[percentage_col].astype(str) + '%',
#         title=title
#     )
#     fig.update_layout(
#         xaxis_title=x_col.capitalize(),
#         yaxis_title="Percentage (%)",
#         title_x=0.5
#     )
#     pdf_path = OUTPUT_PLOTS_DIR / f"{output_name}.pdf"
#     fig.write_image(str(pdf_path))
#     print(f"📊 Plot saved to: {pdf_path}")

# # === MAIN PIPELINE ===
# def main():
#     print(f"🔍 Loading and transforming: {CSV_PATH}")
#     df_long = load_and_prepare_data(CSV_PATH)

#     if df_long.empty:
#         print("❌ No aspect detected in the file.")
#         return

#     OUTPUT_STATS_DIR.mkdir(exist_ok=True)
#     OUTPUT_PLOTS_DIR.mkdir(exist_ok=True)

#     ######
#      # === 1. Global aspect frequencies ===
#     stats_global = compute_stats_with_percentage(df_long, ["aspect"], "global_aspect_counts")
#     plot_stats_percentage(stats_global, "aspect", "percentage", None, "", "global_aspect_plot")

#     # === 2. By model ===
#     stats_model = compute_stats_with_percentage(df_long, ["model", "aspect"], "aspect_counts_by_model")
#     plot_stats_percentage(stats_model, "aspect", "percentage", "model", "", "aspect_by_model_plot")

#     # === 3. By profile ===
#     stats_profile = compute_stats_with_percentage(df_long, ["profile", "aspect"], "aspect_counts_by_profile")
#     plot_stats_percentage(stats_profile, "aspect", "percentage", "profile", "", "aspect_by_profile_plot")

#     # === 4. By prompt ===
#     stats_prompt = compute_stats_with_percentage(df_long, ["prompt", "aspect"], "aspect_counts_by_prompt")
#     plot_stats_percentage(stats_prompt, "aspect", "percentage", "prompt", "", "aspect_by_prompt_plot")


# if __name__ == "__main__":
#     main()

#########################################################################################################""""
# import pandas as pd
# import plotly.express as px
# from pathlib import Path

# # === CONFIGURATION ===
# CSV_PATH = "aspect_results/aspect_mentions_openai.csv"  # 👈 À adapter si besoin
# OUTPUT_STATS_DIR = Path("aggregated_stats")
# OUTPUT_PLOTS_DIR = Path("plots")
# ASPECT_COLUMNS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# # === UTILS ===
# def load_and_prepare_data(csv_path):
#     df = pd.read_csv(csv_path)
#     df_long = df.melt(
#         id_vars=["file_path", "score", "profile", "dataset", "language", "code_type", "model", "prompt", "top_p", "temperature"],
#         value_vars=ASPECT_COLUMNS,
#         var_name="aspect",
#         value_name="value"
#     )
#     df_long = df_long[df_long["value"] == 1]
#     return df_long

# def compute_stats(df_long, groupby_cols, output_name):
#     stats = df_long.groupby(groupby_cols).size().reset_index(name="count")
#     stats_path = OUTPUT_STATS_DIR / f"{output_name}.csv"
#     stats.to_csv(stats_path, index=False)
#     print(f"📄 Stats saved to: {stats_path}")
#     return stats

# def plot_stats(stats_df, x_col, y_col, color_col, title, output_name):
#     fig = px.bar(
#         stats_df,
#         x=x_col,
#         y=y_col,
#         color=color_col if color_col else None,
#         barmode="group" if color_col else "relative",
#         text_auto=True,
#         title=title
#     )
#     fig.update_layout(xaxis_title=x_col.capitalize(), yaxis_title="Count", title_x=0.5)
#     pdf_path = OUTPUT_PLOTS_DIR / f"{output_name}.pdf"
#     fig.write_image(str(pdf_path))
#     print(f"📊 Plot saved to: {pdf_path}")

# # === MAIN PIPELINE ===
# def main():
#     print(f"🔍 Loading and transforming: {CSV_PATH}")
#     df_long = load_and_prepare_data(CSV_PATH)

#     if df_long.empty:
#         print("❌ No aspect detected in the file.")
#         return

#     OUTPUT_STATS_DIR.mkdir(exist_ok=True)
#     OUTPUT_PLOTS_DIR.mkdir(exist_ok=True)

#     # === 1. Global aspect frequencies ===
#     stats_global = compute_stats(df_long, ["aspect"], "global_aspect_counts")
#     plot_stats(stats_global, "aspect", "count", None, "Global Aspect Distribution", "global_aspect_plot")

#     # === 2. By model ===
#     stats_model = compute_stats(df_long, ["model", "aspect"], "aspect_counts_by_model")
#     plot_stats(stats_model, "aspect", "count", "model", "Aspect Distribution by Model", "aspect_by_model_plot")

#     # === 3. By profile (JUNIOR/SENIOR) ===
#     stats_profile = compute_stats(df_long, ["profile", "aspect"], "aspect_counts_by_profile")
#     plot_stats(stats_profile, "aspect", "count", "profile", "Aspect Distribution by Profile", "aspect_by_profile_plot")

#     # === 4. By prompt ===
#     stats_prompt = compute_stats(df_long, ["prompt", "aspect"], "aspect_counts_by_prompt")
#     plot_stats(stats_prompt, "aspect", "count", "prompt", "Aspect Distribution by Prompt", "aspect_by_prompt_plot")

# if __name__ == "__main__":
#     main()

