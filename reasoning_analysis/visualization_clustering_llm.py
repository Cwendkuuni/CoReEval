import pandas as pd
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
import plotly.express as px

# Load the clustering results
df = pd.read_csv("analysis_outputs/clustering/clustering_result_llm.csv")

# Check required columns
required_columns = {"cluster_id", "label", "file_path"}
assert required_columns.issubset(df.columns), "Missing required columns in CSV."

# Generate label embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
label_embeddings = model.encode(df["label"].tolist())

# Apply t-SNE
perplexity = min(30, len(df) - 1)
tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
X_2d = tsne.fit_transform(label_embeddings)

# Add t-SNE coordinates to DataFrame
df["tsne_1"] = X_2d[:, 0]
df["tsne_2"] = X_2d[:, 1]

# Create Plotly figure
fig = px.scatter(
    df,
    x="tsne_1",
    y="tsne_2",
    color=df["cluster_id"].astype(str),
    hover_data=["file_path", "label"],
    title="LLM-based Clustering of Reasonings (t-SNE projection)"
)

# Export to HTML and static PDF
fig.write_html("analysis_outputs/clustering/clustering_llm_tsne_plot.html")
fig.write_image("analysis_outputs/clustering/clustering_llm_tsne_plot.pdf", format="pdf", width=1200, height=800, scale=2)

print("✅ Graphique généré au format HTML et PDF (HD) dans analysis_outputs/clustering/")
