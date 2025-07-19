# clustering_local.py

import os
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer

def collect_result_files(input_dir):
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files

def run_local_clustering(input_dir, output_dir, n_clusters=6):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    result_files = collect_result_files(input_dir)

    embeddings = []
    rows = []

    for path in tqdm(result_files, desc="[CLUSTERING-LOCAL] Embedding reasoning"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue
            emb = model.encode(reasoning)
            embeddings.append(emb)
            rows.append({
                "file_path": str(path),
                "score": score,
                "embedding": emb
            })
        except Exception as e:
            print(f"❌ Error processing {path}: {e}")

    if len(embeddings) < n_clusters:
        print(f"⚠️ Not enough samples ({len(embeddings)}) for {n_clusters} clusters. Adjusting number of clusters.")
        n_clusters = max(1, len(embeddings))

    X = np.vstack(embeddings)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X)
    labels = kmeans.labels_

    for i, row in enumerate(rows):
        row["cluster_id"] = labels[i]

    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "clustering_result_local.csv"

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file_path", "score", "cluster_id"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "file_path": row["file_path"],
                "score": row["score"],
                "cluster_id": row["cluster_id"]
            })

    print(f"✅ Clustering result saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input directory with reasoning .json files")
    parser.add_argument("--output", required=True, help="Output directory to save clustering results")
    parser.add_argument("--clusters", type=int, default=6, help="Number of clusters to generate")
    args = parser.parse_args()

    run_local_clustering(args.input, args.output, args.clusters)
