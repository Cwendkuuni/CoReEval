# reasoning_analysis/clustering_local.py

import os
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer

from utils import collect_result_files

def load_already_processed(csv_path: Path) -> dict:
    """Load previously processed file paths and their embeddings."""
    processed = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_path = row["file_path"]
                cluster_id = int(row["cluster_id"])
                score = float(row["score"])
                processed[file_path] = {"score": score, "cluster_id": cluster_id}
    return processed

def run_local_clustering(input_dir, output_dir, n_clusters=6, resume=False):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    result_files = collect_result_files(input_dir)
    print(f"📁 Found {len(result_files)} reasoning files in {input_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_csv = Path(output_dir) / "clustering_result_local.csv"
    processed = load_already_processed(output_csv) if resume else {}

    embeddings = []
    index_map = []  # Keep track of index ↔ file

    for path in tqdm(result_files, desc="[CLUSTERING-LOCAL] Encoding"):
        str_path = str(path)
        if str_path in processed:
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reasoning = data.get("reasoning", "")
            score = float(data.get("score", -1))
            if not reasoning or score < 0:
                continue
            emb = model.encode(reasoning)
            embeddings.append(emb)
            index_map.append((str_path, score))
        except Exception as e:
            print(f"❌ Error processing {path}: {e}")

    if len(embeddings) == 0:
        print("⚠️ No new embeddings to cluster.")
        return

    # === Clustering
    if len(embeddings) < n_clusters:
        print(f"⚠️ Not enough samples ({len(embeddings)}) for {n_clusters} clusters. Adjusting.")
        n_clusters = max(1, len(embeddings))

    X = np.vstack(embeddings)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X)
    labels = kmeans.labels_

    # === Write incrementally
    mode = "a" if output_csv.exists() and resume else "w"
    with open(output_csv, mode, newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=["file_path", "score", "cluster_id"])
        if mode == "w":
            writer.writeheader()
        for i, (file_path, score) in enumerate(index_map):
            writer.writerow({
                "file_path": file_path,
                "score": score,
                "cluster_id": int(labels[i])
            })

    print(f"\n✅ Local clustering complete. {len(index_map)} new entries written to {output_csv}")

# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input directory with reasoning .json files")
    parser.add_argument("--output", required=True, help="Output directory to save clustering results")
    parser.add_argument("--clusters", type=int, default=6, help="Number of clusters to generate")
    parser.add_argument("--resume", action="store_true", help="Resume from previous clustering")
    args = parser.parse_args()

    run_local_clustering(args.input, args.output, args.clusters, resume=args.resume)
