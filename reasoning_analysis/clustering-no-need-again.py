import os
import json
import csv
import re
from pathlib import Path
from tqdm import tqdm
import numpy as np
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer

# === HELPER ===
def collect_result_files(input_dir):
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files

# === LOCAL CLUSTERING ===
def run_local_clustering(input_dir, output_dir, n_clusters=6):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    files = collect_result_files(input_dir)
    embeddings, paths, scores = [], [], []

    for path in tqdm(files, desc="[CLUSTERING] Embedding reasoning"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue
            emb = model.encode(reasoning)
            embeddings.append(emb)
            paths.append(str(path))
            scores.append(score)
        except Exception as e:
            print(f"❌ Error: {path} — {e}")

    if len(embeddings) < n_clusters:
        print(f"⚠️ Not enough samples ({len(embeddings)}) for {n_clusters} clusters — reducing to {len(embeddings)}")
        n_clusters = len(embeddings)

    X = np.vstack(embeddings)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X)
    labels = kmeans.labels_

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_csv = Path(output_dir) / "clustering_result_local.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["file_path", "score", "cluster_id"] + [f"dim_{i}" for i in range(X.shape[1])]
        writer.writerow(header)
        for path, score, label, vec in zip(paths, scores, labels, X):
            writer.writerow([path, score, label] + list(vec))
    print(f"✅ Local clustering result saved to {out_csv}")

# === ENTRYPOINT (optional test use) ===
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_clusters", type=int, default=6)
    args = parser.parse_args()
    run_local_clustering(args.input, args.output, args.n_clusters)
