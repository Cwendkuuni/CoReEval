# # semantic_cluster_labels.py
# import pandas as pd
# from sentence_transformers import SentenceTransformer
# from sklearn.cluster import AgglomerativeClustering
# from sklearn.metrics.pairwise import cosine_similarity
# import numpy as np
# from tqdm import tqdm

# # === Chargement des labels GPT ===
# df = pd.read_csv("/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/clustering_llm_stats.csv")
# labels = df["label"].tolist()
# print(f"📊 Total unique labels: {len(labels)}")

# # === Encodage avec MiniLM ===
# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
# embeddings = model.encode(labels, batch_size=32, show_progress_bar=True)

# # === Distance cosinus inversée ===
# cosine_sim = cosine_similarity(embeddings)
# distance_matrix = 1 - cosine_sim

# # === Clustering sémantique (corrigé avec metric="precomputed") ===
# # clustering = AgglomerativeClustering(
# #     n_clusters=None,
# #     distance_threshold=0.35,  # 👈 Ajuste ici pour + ou - de clusters
# #     metric='precomputed',
# #     linkage='average'
# # )

# clustering = AgglomerativeClustering(
#     n_clusters=100,
#     #distance_threshold=0.35,  # 👈 Ajuste ici pour + ou - de clusters
#     metric='cosine',
#     linkage='average'
# )

# cluster_ids = clustering.fit_predict(distance_matrix)
# df["cluster_id"] = cluster_ids

# print(f"✅ Found {df['cluster_id'].nunique()} semantic clusters")

# # === Générer les noms canoniques (label avec meilleur mean_score) ===
# canonical_names = {}
# for cid in df["cluster_id"].unique():
#     sub = df[df["cluster_id"] == cid]
#     best_row = sub.loc[sub["mean_score"].idxmax()]
#     canonical_names[cid] = best_row["label"]

# df["canonical_name"] = df["cluster_id"].map(canonical_names)

# # === Export final ===
# df.to_csv("/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters.csv", index=False)
# print("📄 Saved to semantic_clusters.csv")


# # Résumé des clusters (agrégés)
# import pandas as pd

# df = pd.read_csv("/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters.csv")
# summary = df.groupby(["cluster_id", "canonical_name"]).size().reset_index(name="count")
# summary = summary.sort_values("count", ascending=False)

# summary.to_csv("/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_cluster_summary.csv", index=False)
# print("📄 Résumé enregistré dans semantic_cluster_summary.csv")


# ###################################################""""""


# import pandas as pd

# # Charger le résultat
# df = pd.read_csv("/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters.csv")

# # Grouper par cluster_id et nom canonique
# cluster_summary = df.groupby(["cluster_id", "canonical_name"]).size().reset_index(name="count")

# # Trier par taille décroissante
# cluster_summary = cluster_summary.sort_values("count", ascending=False)

# # Extraire les 10 plus gros
# top_10 = cluster_summary.head(10)
# print("📊 Top 10 clusters les plus fréquents :")
# print(top_10)

# # Sauvegarde (optionnel)
# top_10.to_csv("/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/top10_semantic_clusters.csv", index=False)


####################################################""""""
#####*******************************************************************************

# ###GODD VERSION HARMONIZE GOOOOOD
import pandas as pd
import plotly.express as px
import plotly.io as pio
from pathlib import Path

# === CONFIGURATION ===
pio.kaleido.scope.mathjax = None  # Désactivation MathJax pour PDF

INPUT_FILE = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters.csv"
OUTPUT_STATS_CSV = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters_summary.csv"
OUTPUT_PLOT_PDF = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/top10_semantic_clusters.pdf"

def analyze_clustering_llm():
    # === Chargement des données ===
    df = pd.read_csv(INPUT_FILE)

    # === Agrégation par cluster canonique ===
    cluster_summary = df.groupby(["cluster_id", "canonical_name"]).size().reset_index(name="count")
    total = cluster_summary["count"].sum()
    cluster_summary["percentage"] = (cluster_summary["count"] / total * 100).round(2)
    cluster_summary = cluster_summary.sort_values("count", ascending=False)
    cluster_summary.to_csv(OUTPUT_STATS_CSV, index=False)
    print(f"✅ Résumé des clusters sauvegardé dans {OUTPUT_STATS_CSV}")

    # === Barplot horizontal (Top 10) ===
    top_10 = cluster_summary.head(10)

    fig = px.bar(
        top_10,
        x="percentage",
        y="canonical_name",
        text=top_10["percentage"].astype(str) + '%',
        orientation="h",
        labels={"canonical_name": "Cluster Name", "percentage": "Percentage"}
    )

    fig.update_traces(
        textposition="auto",  # ✅ pour éviter les textes coupés
        textfont_size=24
    )

    fig.update_layout(
        font=dict(size=22),  # Texte global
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

    fig.write_image(OUTPUT_PLOT_PDF, width=900, height=600, scale=6)
    print(f"📊 Diagramme exporté dans {OUTPUT_PLOT_PDF} (haute résolution)")

# === Lancement principal ===
if __name__ == "__main__":
    analyze_clustering_llm()

# #########GOOD PLOT AFTER ANIL COMMENTS
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# from pathlib import Path

# # Désactiver MathJax pour Kaleido (PDF)
# pio.kaleido.scope.mathjax = None

# # === Chemins ===
# INPUT_FILE = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters.csv"
# OUTPUT_STATS_CSV = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters_summary.csv"
# OUTPUT_PLOT_PDF = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/top10_semantic_clusters.pdf"

# def analyze_clustering_llm():
#     # Chargement
#     df = pd.read_csv(INPUT_FILE)

#     # Grouper par cluster canonique
#     cluster_summary = df.groupby(["cluster_id", "canonical_name"]).size().reset_index(name="count")

#     # Calcul des pourcentages
#     total = cluster_summary["count"].sum()
#     cluster_summary["percentage"] = (cluster_summary["count"] / total * 100).round(2)

#     # Tri décroissant
#     cluster_summary = cluster_summary.sort_values("count", ascending=False)

#     # Sauvegarde CSV
#     cluster_summary.to_csv(OUTPUT_STATS_CSV, index=False)
#     print(f"✅ Résumé des clusters sauvegardé dans {OUTPUT_STATS_CSV}")

#     # === Barplot Plotly (Top 10), barres horizontales pro ===
#     top_10 = cluster_summary.head(10)

#     fig = px.bar(
#         top_10,
#         x="percentage",
#         y="canonical_name",
#         text=top_10["percentage"].astype(str) + '%',
#         labels={"canonical_name": "Cluster Name", "percentage": "Percentage"},
#         title="",
#         orientation="h"  # ✅ Barres horizontales
#     )

#     fig.update_traces(
#         textposition='outside',
#         textfont_size=11.5
#     )

#     fig.update_layout(
#         font=dict(size=18),
#         height=600,
#         width=900,
#         margin=dict(t=60, b=40, l=160, r=40),
#         plot_bgcolor='white',
#         paper_bgcolor='white',
#         xaxis=dict(showgrid=False),
#         yaxis=dict(showgrid=False),
#         title_x=0.5
#     )

#     fig.update_xaxes(title_text="Percentage (%)", tickfont=dict(size=16))
#     fig.update_yaxes(title_text="Cluster Name", tickfont=dict(size=16))

#     fig.write_image(OUTPUT_PLOT_PDF, width=900, height=600, scale=12)
#     print(f"📊 Diagramme exporté dans {OUTPUT_PLOT_PDF} (DPI 300)")

# # Exécution
# if __name__ == "__main__":
#     analyze_clustering_llm()


# #########GOOD PLOT BEFORE ANIL COMMENTS
# import pandas as pd
# import plotly.express as px
# import plotly.io as pio
# from pathlib import Path

# # Désactiver MathJax pour Kaleido (PDF)
# pio.kaleido.scope.mathjax = None

# # === Chemins ===
# INPUT_FILE = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters.csv"
# OUTPUT_STATS_CSV = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters_summary.csv"
# OUTPUT_PLOT_PDF = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/top10_semantic_clusters.pdf"

# def analyze_clustering_llm():
#     # Chargement
#     df = pd.read_csv(INPUT_FILE)

#     # Grouper par cluster canonique
#     cluster_summary = df.groupby(["cluster_id", "canonical_name"]).size().reset_index(name="count")

#     # Calcul des pourcentages
#     total = cluster_summary["count"].sum()
#     cluster_summary["percentage"] = (cluster_summary["count"] / total * 100).round(2)

#     # Tri décroissant
#     cluster_summary = cluster_summary.sort_values("count", ascending=False)

#     # Sauvegarde CSV
#     cluster_summary.to_csv(OUTPUT_STATS_CSV, index=False)
#     print(f"✅ Résumé des clusters sauvegardé dans {OUTPUT_STATS_CSV}")

#     # === Barplot Plotly (Top 10), taille raisonnable, haute lisibilité ===
#     top_10 = cluster_summary.head(10)

#     fig = px.bar(
#         top_10,
#         x="canonical_name",
#         y="percentage",
#         text=top_10["percentage"].astype(str) + '%',
#         labels={"canonical_name": "Cluster Name", "percentage": "Percentage"},
#         title=""
#     )

#     # Traces : position et taille du texte
#     fig.update_traces(
#         textposition='outside',
#         textfont_size=16
#     )

#     # Mise en page : lisibilité optimale
#     fig.update_layout(
#         font=dict(size=18),
#         xaxis_tickangle=-35,
#         height=600,
#         width=800,
#         margin=dict(t=60, b=160, l=80, r=80),
#     )

#     fig.update_xaxes(tickfont=dict(size=16))
#     fig.update_yaxes(tickfont=dict(size=16))

#     # Export avec DPI élevé (300) pour impression / LaTeX
#     fig.write_image(OUTPUT_PLOT_PDF, width=800, height=600, scale=18)
#     print(f"📊 Diagramme exporté dans {OUTPUT_PLOT_PDF} (DPI 300)")

# # Exécution
# if __name__ == "__main__":
#     analyze_clustering_llm()

####################################################################
# # semantic_cluster_labels.py

# import pandas as pd
# from sentence_transformers import SentenceTransformer
# from sklearn.cluster import AgglomerativeClustering
# import numpy as np
# from collections import defaultdict

# # === Config ===
# INPUT_CSV = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/clustering_llm_stats.csv"
# OUTPUT_CSV = "/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/semantic_clusters.csv"
# MODEL_NAME = "all-MiniLM-L6-v2"
# DISTANCE_THRESHOLD = 1.0  # Plus bas = plus de clusters ; adapte si besoin

# # === Étape 1 : Chargement des labels ===
# df = pd.read_csv(INPUT_CSV)
# labels = df["label"].astype(str).tolist()

# # === Étape 2 : Embedding sémantique des labels ===
# model = SentenceTransformer(MODEL_NAME)
# embeddings = model.encode(labels, show_progress_bar=True)

# # === Étape 3 : Clustering Agglomératif ===
# # clustering = AgglomerativeClustering(
# #     n_clusters=None,
# #     distance_threshold=DISTANCE_THRESHOLD,
# #     affinity="cosine",
# #     linkage="average"
# # )
# clustering = AgglomerativeClustering(
#     n_clusters=None,
#     distance_threshold=0.45,  # 👈 ajuste ici pour avoir plus de clusters
#     metric="cosine",
#     linkage="average"
# )



# cluster_ids = clustering.fit_predict(embeddings)

# df["semantic_cluster"] = cluster_ids

# # === Étape 4 : Calcul des noms canoniques ===
# cluster_groups = df.groupby("semantic_cluster")
# cluster_infos = []

# for cluster_id, group in cluster_groups:
#     # Trouver le label avec le meilleur mean_score
#     best_row = group.loc[group["mean_score"].idxmax()]
#     canonical_label = best_row["label"]

#     cluster_infos.append({
#         "cluster_id": cluster_id,
#         "canonical_label": canonical_label,
#         "num_labels": len(group),
#         "mean_score": best_row["mean_score"],
#         "labels_included": "; ".join(group["label"].tolist())
#     })

# # === Étape 5 : Sauvegarde ===
# df.to_csv("/home/e113/Documents/READABILITY-PROJECT/SCRIPTS-FOR-SERVER/reasoning_analysis/reasoning_analysis/aggregated_stats/clustering_llm_stats_with_semantic_clusters.csv", index=False)
# pd.DataFrame(cluster_infos).to_csv(OUTPUT_CSV, index=False)

# print(f"✅ Semantic clustering completed. Output: {OUTPUT_CSV}")
