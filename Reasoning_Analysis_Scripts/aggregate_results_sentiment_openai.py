import pandas as pd
import plotly.express as px
import plotly.io as pio
import os

# Désactivation de MathJax pour Kaleido
pio.kaleido.scope.mathjax = None

# === Configuration ===
CSV_PATH = "sentiment_results/sentiment_openai.csv"
OUTPUT_DIR = "sentiment_stats_openai"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Lecture et nettoyage ===
df = pd.read_csv(CSV_PATH)
df["sentiment_label"] = df["sentiment_label"].str.strip().str.lower()
df = df[df["sentiment_label"].isin(["positive", "neutral", "negative"])]

COLOR_MAP = {"positive": "green", "neutral": "blue", "negative": "red"}

# === 1. Statistiques globales ===
summary_global = df.groupby("sentiment_label").agg(
    count=("sentiment_label", "count"),
    mean_score=("score", "mean")
).reset_index()
total_global = summary_global["count"].sum()
summary_global["percentage"] = (summary_global["count"] / total_global * 100).round(2)
summary_global.to_csv(f"{OUTPUT_DIR}/global_summary.csv", index=False)

fig_global = px.bar(
    summary_global,
    x="sentiment_label",
    y="percentage",
    color="sentiment_label",
    text=summary_global["percentage"].astype(str) + '%',
    title="",
    labels={"sentiment_label": "Sentiment", "percentage": "Percentage (%)"},
    color_discrete_map=COLOR_MAP
)
fig_global.update_traces(textposition='outside', textfont_size=21) #24
fig_global.update_layout(
    font=dict(size=30),
    xaxis_tickangle=-30,
    width=900,
    height=600,
    margin=dict(t=40, b=100, l=40, r=40),  # marge haute = 40, suffisant
    bargap=0.15,
    plot_bgcolor='white',
    paper_bgcolor='white',
    xaxis=dict(showgrid=False),
    yaxis=dict(
        showgrid=False,
        title=dict(text="Percentage (%)", font=dict(size=26))
    )
)
fig_global.update_xaxes(tickfont=dict(size=24))
fig_global.update_yaxes(tickfont=dict(size=24))
pio.write_image(fig_global, f"{OUTPUT_DIR}/global_sentiment_distribution.pdf", format="pdf", scale=6)

# === 2. Par modèle ===
summary_by_model = df.groupby(["model", "sentiment_label"]).agg(
    count=("sentiment_label", "count"),
    mean_score=("score", "mean")
).reset_index()
total_by_model = summary_by_model.groupby("model")["count"].transform("sum")
summary_by_model["percentage"] = (summary_by_model["count"] / total_by_model * 100).round(2)
summary_by_model.to_csv(f"{OUTPUT_DIR}/summary_by_model.csv", index=False)

fig_model = px.bar(
    summary_by_model,
    x="model",
    y="percentage",
    color="sentiment_label",
    barmode="group",
    text=summary_by_model["percentage"].astype(str) + '%',
    title="",
    labels={"model": "Model", "percentage": "Percentage (%)", "sentiment_label": "Sentiment"},
    color_discrete_map=COLOR_MAP
)
fig_model.update_traces(textposition='outside', textfont_size=24)
fig_model.update_layout(
    font=dict(size=30),
    xaxis_tickangle=-30,
    width=1000,
    height=600,
    margin=dict(t=40, b=120, l=40, r=40),
    bargap=0.15,
    plot_bgcolor='white',
    paper_bgcolor='white',
    xaxis=dict(showgrid=False),
    yaxis=dict(
        showgrid=False,
        title=dict(text="Percentage (%)", font=dict(size=26))
    )
)
fig_model.update_xaxes(tickfont=dict(size=24))
fig_model.update_yaxes(tickfont=dict(size=24))
pio.write_image(fig_model, f"{OUTPUT_DIR}/sentiment_by_model.pdf", format="pdf", scale=6)

# === 3. Par profil ===
summary_by_profile = df.groupby(["profile", "sentiment_label"]).agg(
    count=("sentiment_label", "count"),
    mean_score=("score", "mean")
).reset_index()
total_by_profile = summary_by_profile.groupby("profile")["count"].transform("sum")
summary_by_profile["percentage"] = (summary_by_profile["count"] / total_by_profile * 100).round(2)
summary_by_profile.to_csv(f"{OUTPUT_DIR}/summary_by_profile.csv", index=False)

fig_profile = px.bar(
    summary_by_profile,
    x="profile",
    y="percentage",
    color="sentiment_label",
    barmode="group",
    text=summary_by_profile["percentage"].astype(str) + '%',
    title="",
    labels={"profile": "Profile", "percentage": "Percentage (%)", "sentiment_label": "Sentiment"},
    color_discrete_map=COLOR_MAP
)
fig_profile.update_traces(textposition='outside', textfont_size=24)
fig_profile.update_layout(
    font=dict(size=30),
    xaxis_tickangle=-30,
    width=1000,
    height=600,
    margin=dict(t=40, b=120, l=40, r=40),
    bargap=0.15,
    plot_bgcolor='white',
    paper_bgcolor='white',
    xaxis=dict(showgrid=False),
    yaxis=dict(
        showgrid=False,
        title=dict(text="Percentage (%)", font=dict(size=26))
    )
)
fig_profile.update_xaxes(tickfont=dict(size=24))
fig_profile.update_yaxes(tickfont=dict(size=24))
pio.write_image(fig_profile, f"{OUTPUT_DIR}/sentiment_by_profile.pdf", format="pdf", scale=6)

print("✅ Export terminé dans :", OUTPUT_DIR)



# ###GODD VERSION HARMONIZE GOOOOOD
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# import os

# # Désactivation de MathJax pour Kaleido
# pio.kaleido.scope.mathjax = None

# # === Configuration ===
# CSV_PATH = "sentiment_results/sentiment_openai.csv"
# OUTPUT_DIR = "sentiment_stats_openai"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # === Lecture et nettoyage ===
# df = pd.read_csv(CSV_PATH)
# df["sentiment_label"] = df["sentiment_label"].str.strip().str.lower()
# df = df[df["sentiment_label"].isin(["positive", "neutral", "negative"])]

# COLOR_MAP = {"positive": "green", "neutral": "blue", "negative": "red"}

# # === 1. Statistiques globales ===
# summary_global = df.groupby("sentiment_label").agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_global = summary_global["count"].sum()
# summary_global["percentage"] = (summary_global["count"] / total_global * 100).round(2)
# summary_global.to_csv(f"{OUTPUT_DIR}/global_summary.csv", index=False)

# fig_global = px.bar(
#     summary_global,
#     x="sentiment_label",
#     y="percentage",
#     color="sentiment_label",
#     text=summary_global["percentage"].astype(str) + '%',
#     title="",
#     labels={"sentiment_label": "Sentiment", "percentage": ""},
#     color_discrete_map=COLOR_MAP
# )
# fig_global.update_traces(textposition='outside', textfont_size=16)
# fig_global.update_layout(
#     font=dict(size=18),
#     xaxis_tickangle=-30,
#     width=900,
#     height=600,
#     margin=dict(t=40, b=100, l=40, r=40),
#     bargap=0.15,
#     plot_bgcolor='white',
#     paper_bgcolor='white',
#     xaxis=dict(showgrid=False),
#     yaxis=dict(showgrid=False)
# )
# fig_global.update_xaxes(tickfont=dict(size=16))
# fig_global.update_yaxes(tickfont=dict(size=16))
# pio.write_image(fig_global, f"{OUTPUT_DIR}/global_sentiment_distribution.pdf", format="pdf", scale=3)

# # === 2. Par modèle ===
# summary_by_model = df.groupby(["model", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_model = summary_by_model.groupby("model")["count"].transform("sum")
# summary_by_model["percentage"] = (summary_by_model["count"] / total_by_model * 100).round(2)
# summary_by_model.to_csv(f"{OUTPUT_DIR}/summary_by_model.csv", index=False)

# fig_model = px.bar(
#     summary_by_model,
#     x="model",
#     y="percentage",
#     color="sentiment_label",
#     barmode="group",
#     text=summary_by_model["percentage"].astype(str) + '%',
#     title="",
#     labels={"model": "Model", "percentage": "", "sentiment_label": "Sentiment"},
#     color_discrete_map=COLOR_MAP
# )
# fig_model.update_traces(textposition='outside', textfont_size=16)
# fig_model.update_layout(
#     font=dict(size=18),
#     xaxis_tickangle=-30,
#     width=1000,
#     height=600,
#     margin=dict(t=40, b=120, l=40, r=40),
#     bargap=0.15,
#     plot_bgcolor='white',
#     paper_bgcolor='white',
#     xaxis=dict(showgrid=False),
#     yaxis=dict(showgrid=False)
# )
# fig_model.update_xaxes(tickfont=dict(size=16))
# fig_model.update_yaxes(tickfont=dict(size=16))
# pio.write_image(fig_model, f"{OUTPUT_DIR}/sentiment_by_model.pdf", format="pdf", scale=3)

# # === 3. Par profil ===
# summary_by_profile = df.groupby(["profile", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_profile = summary_by_profile.groupby("profile")["count"].transform("sum")
# summary_by_profile["percentage"] = (summary_by_profile["count"] / total_by_profile * 100).round(2)
# summary_by_profile.to_csv(f"{OUTPUT_DIR}/summary_by_profile.csv", index=False)

# fig_profile = px.bar(
#     summary_by_profile,
#     x="profile",
#     y="percentage",
#     color="sentiment_label",
#     barmode="group",
#     text=summary_by_profile["percentage"].astype(str) + '%',
#     title="",
#     labels={"profile": "Profile", "percentage": "", "sentiment_label": "Sentiment"},
#     color_discrete_map=COLOR_MAP
# )
# fig_profile.update_traces(textposition='outside', textfont_size=16)
# fig_profile.update_layout(
#     font=dict(size=18),
#     xaxis_tickangle=-30,
#     width=1000,
#     height=600,
#     margin=dict(t=40, b=120, l=40, r=40),
#     bargap=0.15,
#     plot_bgcolor='white',
#     paper_bgcolor='white',
#     xaxis=dict(showgrid=False),
#     yaxis=dict(showgrid=False)
# )
# fig_profile.update_xaxes(tickfont=dict(size=16))
# fig_profile.update_yaxes(tickfont=dict(size=16))
# pio.write_image(fig_profile, f"{OUTPUT_DIR}/sentiment_by_profile.pdf", format="pdf", scale=12)

# print("✅ Export terminé dans :", OUTPUT_DIR)

######################################################################################"""GOOD AFTER HD BEFORE ANIL COMMENTS
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# import os
# from pathlib import Path

# # Désactivation de MathJax pour Kaleido (PDF)
# pio.kaleido.scope.mathjax = None

# # === Configuration ===
# CSV_PATH = "sentiment_results/sentiment_openai.csv"
# OUTPUT_DIR = Path("sentiment_stats_openai")
# OUTPUT_DIR.mkdir(exist_ok=True)

# # === Lecture et nettoyage ===
# df = pd.read_csv(CSV_PATH)
# df["sentiment_label"] = df["sentiment_label"].str.strip().str.lower()
# df = df[df["sentiment_label"].isin(["positive", "neutral", "negative"])]

# # === Palette de couleurs fixe ===
# COLOR_MAP = {"positive": "green", "neutral": "blue", "negative": "red"}

# # === Fonction générique pour tracer les barplots ===
# def plot_and_export(df_plot, x_col, y_col, color_col, filename, x_label):
#     fig = px.bar(
#         df_plot,
#         x=x_col,
#         y=y_col,
#         color=color_col,
#         text=df_plot[y_col].astype(str) + '%',
#         barmode="group" if color_col else "relative",
#         labels={x_col: x_label, y_col: "Percentage", color_col: "Sentiment"},
#         color_discrete_map=COLOR_MAP,
#         title=""
#     )

#     fig.update_traces(
#         textposition='outside',
#         textfont_size=16
#     )

#     fig.update_layout(
#         font=dict(size=18),
#         xaxis_tickangle=-30,
#         width=800,
#         height=600,
#         margin=dict(t=40, b=120, l=60, r=60),
#         legend=dict(font=dict(size=16)),
#     )

#     fig.update_xaxes(tickfont=dict(size=16))
#     fig.update_yaxes(tickfont=dict(size=16))

#     fig.write_image(OUTPUT_DIR / filename, format="pdf", scale=12)
#     print(f"📊 PDF exporté : {OUTPUT_DIR / filename}")

# # === 1. Statistiques globales ===
# summary_global = df.groupby("sentiment_label").agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_global = summary_global["count"].sum()
# summary_global["percentage"] = (summary_global["count"] / total_global * 100).round(2)
# summary_global.to_csv(OUTPUT_DIR / "global_summary.csv", index=False)

# plot_and_export(
#     summary_global,
#     x_col="sentiment_label",
#     y_col="percentage",
#     color_col="sentiment_label",
#     filename="global_sentiment_distribution.pdf",
#     x_label="Sentiment"
# )

# # === 2. Par modèle ===
# summary_by_model = df.groupby(["model", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_model = summary_by_model.groupby("model")["count"].transform("sum")
# summary_by_model["percentage"] = (summary_by_model["count"] / total_by_model * 100).round(2)
# summary_by_model.to_csv(OUTPUT_DIR / "summary_by_model.csv", index=False)

# plot_and_export(
#     summary_by_model,
#     x_col="model",
#     y_col="percentage",
#     color_col="sentiment_label",
#     filename="sentiment_by_model.pdf",
#     x_label="Model"
# )

# # === 3. Par profil ===
# summary_by_profile = df.groupby(["profile", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_profile = summary_by_profile.groupby("profile")["count"].transform("sum")
# summary_by_profile["percentage"] = (summary_by_profile["count"] / total_by_profile * 100).round(2)
# summary_by_profile.to_csv(OUTPUT_DIR / "summary_by_profile.csv", index=False)

# plot_and_export(
#     summary_by_profile,
#     x_col="profile",
#     y_col="percentage",
#     color_col="sentiment_label",
#     filename="sentiment_by_profile.pdf",
#     x_label="Profile"
# )


# ###################################################################################GOOOD BEFORE HD
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# import os

# # Désactivation MathJax pour les exports Kaleido
# pio.kaleido.scope.mathjax = None

# # === Configuration ===
# CSV_PATH = "sentiment_results/sentiment_openai.csv"
# OUTPUT_DIR = "sentiment_stats_openai"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # === Lecture et nettoyage ===
# df = pd.read_csv(CSV_PATH)
# df["sentiment_label"] = df["sentiment_label"].str.strip().str.lower()
# df = df[df["sentiment_label"].isin(["positive", "neutral", "negative"])]

# # === 1. Statistiques globales ===
# summary_global = df.groupby("sentiment_label").agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_global = summary_global["count"].sum()
# summary_global["percentage"] = (summary_global["count"] / total_global * 100).round(2)
# summary_global.to_csv(f"{OUTPUT_DIR}/global_summary.csv", index=False)

# fig_global = px.bar(
#     summary_global,
#     x="sentiment_label",
#     y="percentage",
#     color="sentiment_label",
#     text=summary_global["percentage"].astype(str) + '%',
#     title="",
#     labels={"sentiment_label": "Sentiment", "percentage": "Percentage"},
#     color_discrete_map={"positive": "green", "neutral": "blue", "negative": "red"}
# )
# fig_global.update_traces(textposition='outside', textfont_size=14)
# pio.write_image(fig_global, f"{OUTPUT_DIR}/global_sentiment_distribution.pdf", format="pdf")

# # === 2. Statistiques par modèle ===
# summary_by_model = df.groupby(["model", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_model = summary_by_model.groupby("model")["count"].transform("sum")
# summary_by_model["percentage"] = (summary_by_model["count"] / total_by_model * 100).round(2)
# summary_by_model.to_csv(f"{OUTPUT_DIR}/summary_by_model.csv", index=False)

# fig_model = px.bar(
#     summary_by_model,
#     x="model",
#     y="percentage",
#     color="sentiment_label",
#     barmode="group",
#     text=summary_by_model["percentage"].astype(str) + '%',
#     title="",
#     labels={"model": "Model", "percentage": "Percentage", "sentiment_label": "Sentiment"},
#     color_discrete_map={"positive": "green", "neutral": "blue", "negative": "red"}
# )
# fig_model.update_traces(textposition='outside', textfont_size=14)
# pio.write_image(fig_model, f"{OUTPUT_DIR}/sentiment_by_model.pdf", format="pdf")

# # === 3. Statistiques par profil ===
# summary_by_profile = df.groupby(["profile", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_profile = summary_by_profile.groupby("profile")["count"].transform("sum")
# summary_by_profile["percentage"] = (summary_by_profile["count"] / total_by_profile * 100).round(2)
# summary_by_profile.to_csv(f"{OUTPUT_DIR}/summary_by_profile.csv", index=False)

# fig_profile = px.bar(
#     summary_by_profile,
#     x="profile",
#     y="percentage",
#     color="sentiment_label",
#     barmode="group",
#     text=summary_by_profile["percentage"].astype(str) + '%',
#     title="",
#     labels={"profile": "Profile", "percentage": "Percentage", "sentiment_label": "Sentiment"},
#     color_discrete_map={"positive": "green", "neutral": "blue", "negative": "red"}
# )
# fig_profile.update_traces(textposition='outside', textfont_size=14)
# pio.write_image(fig_profile, f"{OUTPUT_DIR}/sentiment_by_profile.pdf", format="pdf")

# print("✅ Tous les résultats (avec pourcentages, couleurs fixes et textes agrandis) ont été exportés dans :", OUTPUT_DIR)


#############################GOOD IN PERCENTAGES BUT PERCENTAGES AARE IN SMALL FONT SIZE AND COLOR MISMATCH BETWEEN NEUTRAL AND NEGATIVE ...
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# import os


# #import plotly.graph_objects as go
# import plotly.io as pio

# # Désactivation pour Kaleido (images)
# pio.kaleido.scope.mathjax = None

# # === Configuration ===
# CSV_PATH = "sentiment_results/sentiment_openai.csv"
# OUTPUT_DIR = "sentiment_stats_openai"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # === Lecture et nettoyage ===
# df = pd.read_csv(CSV_PATH)
# df["sentiment_label"] = df["sentiment_label"].str.strip().str.lower()
# df = df[df["sentiment_label"].isin(["positive", "neutral", "negative"])]

# # === 1. Statistiques globales ===
# summary_global = df.groupby("sentiment_label").agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_global = summary_global["count"].sum()
# summary_global["percentage"] = (summary_global["count"] / total_global * 100).round(2)
# summary_global.to_csv(f"{OUTPUT_DIR}/global_summary.csv", index=False)

# fig_global = px.bar(
#     summary_global,
#     x="sentiment_label",
#     y="percentage",
#     color="sentiment_label",
#     text=summary_global["percentage"].astype(str) + '%',
#     #title="Global Sentiment Distribution (OpenAI)",
#     title="",
#     labels={"sentiment_label": "Sentiment", "percentage": "Percentage"}
# )
# fig_global.update_traces(textposition='outside')
# pio.write_image(fig_global, f"{OUTPUT_DIR}/global_sentiment_distribution.pdf", format="pdf")

# # === 2. Statistiques par modèle ===
# summary_by_model = df.groupby(["model", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_model = summary_by_model.groupby("model")["count"].transform("sum")
# summary_by_model["percentage"] = (summary_by_model["count"] / total_by_model * 100).round(2)
# summary_by_model.to_csv(f"{OUTPUT_DIR}/summary_by_model.csv", index=False)

# fig_model = px.bar(
#     summary_by_model,
#     x="model",
#     y="percentage",
#     color="sentiment_label",
#     barmode="group",
#     text=summary_by_model["percentage"].astype(str) + '%',
#     #title="Sentiment Distribution per Model (OpenAI)",
#     title="",
#     labels={"model": "Model", "percentage": "Percentage", "sentiment_label": "Sentiment"}
# )
# fig_model.update_traces(textposition='outside')
# pio.write_image(fig_model, f"{OUTPUT_DIR}/sentiment_by_model.pdf", format="pdf")

# # === 3. Statistiques par profil ===
# summary_by_profile = df.groupby(["profile", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# total_by_profile = summary_by_profile.groupby("profile")["count"].transform("sum")
# summary_by_profile["percentage"] = (summary_by_profile["count"] / total_by_profile * 100).round(2)
# summary_by_profile.to_csv(f"{OUTPUT_DIR}/summary_by_profile.csv", index=False)

# fig_profile = px.bar(
#     summary_by_profile,
#     x="profile",
#     y="percentage",
#     color="sentiment_label",
#     barmode="group",
#     text=summary_by_profile["percentage"].astype(str) + '%',
#     #title="Sentiment Distribution per Profile (OpenAI)",
#     title="",
#     labels={"profile": "Profile", "percentage": "Percentage", "sentiment_label": "Sentiment"}
# )
# fig_profile.update_traces(textposition='outside')
# pio.write_image(fig_profile, f"{OUTPUT_DIR}/sentiment_by_profile.pdf", format="pdf")

# print("✅ Tous les résultats (avec pourcentages) ont été exportés dans :", OUTPUT_DIR)



#############################GOOD BUT NOT IN PERCENTAGES
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# import os

# # === Configuration ===
# CSV_PATH = "sentiment_results/sentiment_openai.csv"
# OUTPUT_DIR = "sentiment_stats_openai"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # === Lecture et nettoyage ===
# df = pd.read_csv(CSV_PATH)
# df["sentiment_label"] = df["sentiment_label"].str.strip().str.lower()
# df = df[df["sentiment_label"].isin(["positive", "neutral", "negative"])]

# # === 1. Statistiques globales ===
# summary_global = df.groupby("sentiment_label").agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# summary_global.to_csv(f"{OUTPUT_DIR}/global_summary.csv", index=False)

# fig_global = px.bar(
#     summary_global,
#     x="sentiment_label",
#     y="count",
#     color="sentiment_label",
#     text="count",
#     title="Global Sentiment Distribution (OpenAI)",
#     labels={"sentiment_label": "Sentiment", "count": "Count"}
# )
# fig_global.update_traces(textposition='outside')
# pio.write_image(fig_global, f"{OUTPUT_DIR}/global_sentiment_distribution.pdf", format="pdf")

# # === 2. Statistiques par modèle ===
# summary_by_model = df.groupby(["model", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# summary_by_model.to_csv(f"{OUTPUT_DIR}/summary_by_model.csv", index=False)

# fig_model = px.bar(
#     summary_by_model,
#     x="model",
#     y="count",
#     color="sentiment_label",
#     barmode="group",
#     text="count",
#     title="Sentiment Distribution per Model (OpenAI)",
#     labels={"count": "Count", "model": "Model", "sentiment_label": "Sentiment"}
# )
# fig_model.update_traces(textposition='outside')
# pio.write_image(fig_model, f"{OUTPUT_DIR}/sentiment_by_model.pdf", format="pdf")

# # === 3. Statistiques par profil ===
# summary_by_profile = df.groupby(["profile", "sentiment_label"]).agg(
#     count=("sentiment_label", "count"),
#     mean_score=("score", "mean")
# ).reset_index()
# summary_by_profile.to_csv(f"{OUTPUT_DIR}/summary_by_profile.csv", index=False)

# fig_profile = px.bar(
#     summary_by_profile,
#     x="profile",
#     y="count",
#     color="sentiment_label",
#     barmode="group",
#     text="count",
#     title="Sentiment Distribution per Profile (OpenAI)",
#     labels={"count": "Count", "profile": "Profile", "sentiment_label": "Sentiment"}
# )
# fig_profile.update_traces(textposition='outside')
# pio.write_image(fig_profile, f"{OUTPUT_DIR}/sentiment_by_profile.pdf", format="pdf")

# print("✅ Tous les résultats ont été exportés dans :", OUTPUT_DIR)

