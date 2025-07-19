###NEW PARADIGM MORE MODULAR
import os
import json
import csv
import argparse
import time
import re
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv

# Optional imports
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    from sklearn.cluster import KMeans
except ImportError:
    pass

try:
    from transformers import pipeline
except ImportError:
    pass

try:
    from openai import OpenAI
except ImportError:
    pass

# === Setup ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1")) if os.getenv("OPENAI_API_KEY-1") else None

ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]
SENTIMENT_LABELS = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}

# === Helper Functions ===
def collect_result_files(input_dir):
    result_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".json") and "output" in file:
                result_files.append(Path(root) / file)
    return result_files

def extract_json_block(text):
    match = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    try:
        return json.loads(text.strip())
    except Exception:
        raise ValueError("JSON block not found in response")

# === Import Submodules ===
from grid_module import run_grid_mode
from sentiment_module import run_sentiment_mode
from clustering_module import run_clustering_mode

# === ENTRYPOINT ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", required=True, choices=["grid", "sentiment", "clustering"])
    parser.add_argument("--method", default="local", choices=["local", "llm"])
    args = parser.parse_args()

    if args.mode == "grid":
        run_grid_mode(args.input, args.output)
    elif args.mode == "sentiment":
        run_sentiment_mode(args.input, args.output, args.method)
    elif args.mode == "clustering":
        run_clustering_mode(args.input, args.output, args.method)


#####Not totally good 
# import os
# import json
# import csv
# import argparse
# import time
# import re
# from pathlib import Path
# from tqdm import tqdm
# from dotenv import load_dotenv

# # Optional imports
# try:
#     from sentence_transformers import SentenceTransformer
#     import numpy as np
#     from sklearn.cluster import KMeans
# except ImportError:
#     pass

# try:
#     from transformers import pipeline
# except ImportError:
#     pass

# try:
#     from openai import OpenAI
# except ImportError:
#     pass

# # === Setup ===
# load_dotenv()
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1")) if os.getenv("OPENAI_API_KEY-1") else None

# ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]
# SENTIMENT_LABELS = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}

# # === Helper Functions ===
# def collect_result_files(input_dir):
#     result_files = []
#     for root, _, files in os.walk(input_dir):
#         for file in files:
#             if file.endswith(".json") and "output" in file:
#                 result_files.append(Path(root) / file)
#     return result_files

# def extract_json_block(text):
#     # Priorité au bloc Markdown triple backticks
#     match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
#     if match:
#         try:
#             return json.loads(match.group(1))
#         except Exception:
#             pass

#     # Fallback : extraire un dictionnaire JSON brut dans le texte
#     match = re.search(r"\{[\s\S]*\}", text)
#     if match:
#         try:
#             return json.loads(match.group(0))
#         except Exception:
#             pass

#     raise ValueError("No valid JSON block found in LLM response.")

# # === GRID MODE ===
# def build_grid_prompt(reasoning):
#     return f"""
# You are a senior software engineering researcher. 
# Analyze the following readability evaluation and determine whether it addresses each of the following six aspects:
# - naming
# - comments
# - indentation
# - structure
# - complexity
# - clarity

# For each aspect, assign:
# - 0 = not mentioned
# - 1 = mentioned briefly
# - 2 = discussed in depth

# Return ONLY the following JSON format (inside triple backticks):
# {{ "naming": 0-2, "comments": 0-2, "indentation": 0-2, "structure": 0-2, "complexity": 0-2, "clarity": 0-2 }}

# Now evaluate this reasoning:

# {reasoning}

# Provide only the final JSON inside triple backticks.
# """.strip()

# def query_llm_for_grid(prompt):
#     response = client.chat.completions.create(
#         model="gpt-4o",
#         messages=[{"role": "user", "content": prompt}],
#         temperature=0.2,
#         max_tokens=300
#     )
#     return extract_json_block(response.choices[0].message.content)

# def run_grid_mode(input_dir, output_dir):
#     files = collect_result_files(input_dir)
#     rows = []
#     for path in tqdm(files, desc="[GRID] Processing files"):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 data = json.load(f)
#             reasoning = data.get("reasoning", "")
#             score = float(data.get("score", -1))
#             gt = float(data.get("groundtruth_score", -1))
#             if not reasoning or score < 0:
#                 continue
#             prompt = build_grid_prompt(reasoning)
#             grid = query_llm_for_grid(prompt)
#             norm = round((score / 20) * 4 + 1, 2)
#             cat = "readable" if norm >= 3.5 else "neutral" if norm >= 2.5 else "unreadable"
#             row = {"file_path": str(path), "score": score, "groundtruth_score": gt, "normalized_score": norm, "likert_category": cat}
#             row.update({k: grid.get(k, "") for k in ASPECTS})
#             rows.append(row)
#         except Exception as e:
#             print(f"❌ Error: {path} — {e}")

#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     out_csv = Path(output_dir) / "grid_scores.csv"
#     with open(out_csv, "w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
#         writer.writeheader()
#         writer.writerows(rows)
#     print(f"✅ Grid analysis saved to {out_csv}")

# # === SENTIMENT MODE ===
# def build_sentiment_prompt(reasoning):
#     return f"""
# Is the following feedback overall positive, neutral, or negative?

# Return a JSON object with the fields:
# {{"label": "positive|neutral|negative", "justification": "..."}}

# Feedback:
# {reasoning}
# """

# def run_sentiment_mode(input_dir, output_dir, method="local"):
#     files = collect_result_files(input_dir)
#     rows = []
#     if method == "local":
#         classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")
#     for path in tqdm(files, desc="[SENTIMENT] Processing files"):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 data = json.load(f)
#             reasoning = data.get("reasoning", "")
#             score = float(data.get("score", -1))
#             if not reasoning or score < 0:
#                 continue

#             if method == "local":
#                 result = classifier(reasoning)[0]
#                 label = SENTIMENT_LABELS.get(result["label"], result["label"])
#                 justification = "Local model classification"
#             elif method == "llm":
#                 prompt = build_sentiment_prompt(reasoning)
#                 response = client.chat.completions.create(
#                     model="gpt-4o",
#                     messages=[{"role": "user", "content": prompt}],
#                     temperature=0,
#                     max_tokens=300
#                 )
#                 parsed = extract_json_block(response.choices[0].message.content)
#                 label = parsed.get("label", "unknown")
#                 justification = parsed.get("justification", "")
#             else:
#                 raise ValueError("Invalid method")

#             rows.append({"file_path": str(path), "score": score, "sentiment_label": label, "sentiment_justification": justification})
#         except Exception as e:
#             print(f"❌ Error: {path} — {e}")

#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     out_csv = Path(output_dir) / f"sentiment_scores_{method}.csv"
#     with open(out_csv, "w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
#         writer.writeheader()
#         writer.writerows(rows)
#     print(f"✅ Sentiment analysis saved to {out_csv}")

# # === CLUSTERING MODE ===
# def run_clustering_mode(input_dir, output_dir, method="local"):
#     if method != "local":
#         raise NotImplementedError("Clustering with LLM is not yet supported.")

#     model = SentenceTransformer("all-MiniLM-L6-v2")
#     files = collect_result_files(input_dir)
#     embeddings, paths, scores = [], [], []
#     for path in tqdm(files, desc="[CLUSTERING] Embedding reasoning"):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 data = json.load(f)
#             reasoning = data.get("reasoning", "")
#             score = float(data.get("score", -1))
#             if not reasoning or score < 0:
#                 continue
#             emb = model.encode(reasoning)
#             embeddings.append(emb)
#             paths.append(str(path))
#             scores.append(score)
#         except Exception as e:
#             print(f"❌ Error: {path} — {e}")

#     X = np.vstack(embeddings)
#     kmeans = KMeans(n_clusters=6, random_state=42).fit(X)
#     labels = kmeans.labels_

#     out_csv = Path(output_dir) / f"clustering_result_{method}.csv"
#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     with open(out_csv, "w", newline="", encoding="utf-8") as f:
#         writer = csv.writer(f)
#         header = ["file_path", "score", "cluster_id"] + [f"dim_{i}" for i in range(X.shape[1])]
#         writer.writerow(header)
#         for path, score, label, vec in zip(paths, scores, labels, X):
#             writer.writerow([path, score, label] + list(vec))
#     print(f"✅ Clustering result saved to {out_csv}")

# # === ENTRYPOINT ===
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input", required=True)
#     parser.add_argument("--output", required=True)
#     parser.add_argument("--mode", required=True, choices=["grid", "sentiment", "clustering"])
#     parser.add_argument("--method", default="local", choices=["local", "llm"])
#     args = parser.parse_args()

#     if args.mode == "grid":
#         run_grid_mode(args.input, args.output)
#     elif args.mode == "sentiment":
#         run_sentiment_mode(args.input, args.output, args.method)
#     elif args.mode == "clustering":
#         run_clustering_mode(args.input, args.output, args.method)


# #Not totally good
# # # reasoning_analyzer.py (corrected version)
# # import os
# # import json
# # import csv
# # import argparse
# # import re
# # import time
# # from pathlib import Path
# # from dotenv import load_dotenv
# # from tqdm import tqdm

# # # 🧠 Sentiment local
# # from transformers import pipeline
# # from sentence_transformers import SentenceTransformer
# # from sklearn.cluster import KMeans

# # # Load environment variables (for OpenAI)
# # load_dotenv()
# # from openai import OpenAI
# # client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))

# # ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]
# # LABEL_MAP = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"}

# # # -----------------------------
# # # GRID MODE (with GPT-4o)
# # # -----------------------------
# # def extract_json_block(text):
# #     match = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
# #     if match:
# #         return match.group(1)
# #     raise ValueError("No JSON block found")

# # def build_grid_prompt(reasoning):
# #     return f"""
# # You are a senior software engineering researcher. 
# # Analyze the following readability evaluation and determine whether it addresses each of the following six aspects:
# # - naming
# # - comments
# # - indentation
# # - structure
# # - complexity
# # - clarity

# # For each aspect, assign:
# # - 0 = not mentioned
# # - 1 = mentioned briefly
# # - 2 = discussed in depth

# # Return ONLY the following JSON format (inside triple backticks):
# # ```{{ "naming": 0-2, "comments": 0-2, "indentation": 0-2, "structure": 0-2, "complexity": 0-2, "clarity": 0-2 }}```

# # Now evaluate this reasoning:
# # {reasoning}
# # """.strip()

# # def run_grid_mode(input_dir, output_dir):
# #     files = list(Path(input_dir).rglob("*.json"))
# #     output_path = Path(output_dir) / "grid_scores.csv"
# #     rows = []

# #     for f in tqdm(files, desc="[GRID] Processing files"):
# #         try:
# #             data = json.load(open(f))
# #             reasoning = data.get("reasoning", "")
# #             if not reasoning.strip():
# #                 raise ValueError("Empty reasoning")

# #             score = float(data.get("score", -1))
# #             ground = data.get("groundtruth_score", -1)
# #             norm_score = round((score / 20) * 4 + 1, 2)
# #             category = "unreadable" if norm_score < 2.5 else "neutral" if norm_score < 3.5 else "readable"

# #             prompt = build_grid_prompt(reasoning)
# #             response = client.chat.completions.create(
# #                 model="gpt-4o",
# #                 messages=[{"role": "user", "content": prompt}],
# #                 temperature=0,
# #                 max_tokens=300,
# #             )
# #             json_block = extract_json_block(response.choices[0].message.content)
# #             aspect_scores = json.loads(json_block)

# #             row = {
# #                 "file_path": str(f),
# #                 "score": score,
# #                 "groundtruth_score": ground,
# #                 "normalized_score": norm_score,
# #                 "likert_category": category,
# #             }
# #             row.update({a: aspect_scores.get(a, "") for a in ASPECTS})
# #             rows.append(row)

# #         except Exception as e:
# #             print(f"❌ Error: {f} — {e}")

# #     if rows:
# #         with open(output_path, "w", newline="", encoding="utf-8") as out:
# #             writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
# #             writer.writeheader()
# #             writer.writerows(rows)
# #         print(f"✅ Grid analysis saved to {output_path}")

# # # -----------------------------
# # # SENTIMENT MODE (local or LLM)
# # # -----------------------------
# # def run_sentiment_mode(input_dir, output_dir, method):
# #     files = list(Path(input_dir).rglob("*.json"))
# #     out_file = Path(output_dir) / f"sentiment_scores_{method}.csv"
# #     rows = []

# #     if method == "local":
# #         classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")

# #     for f in tqdm(files, desc="[SENTIMENT] Processing files"):
# #         try:
# #             data = json.load(open(f))
# #             reasoning = data.get("reasoning", "")
# #             score = float(data.get("score", -1))
# #             if not reasoning.strip():
# #                 continue

# #             if method == "local":
# #                 result = classifier(reasoning)[0]
# #                 label = LABEL_MAP.get(result["label"], result["label"])
# #                 justification = "Local model classification"

# #             elif method == "llm":
# #                 prompt = f"""
# # You're a code reviewer. Based on this reasoning:

# # {reasoning}

# # What is the overall tone? Return one word: "positive", "neutral", or "negative". Then justify in 2-3 sentences.
# # """.strip()
# #                 response = client.chat.completions.create(
# #                     model="gpt-4o",
# #                     messages=[{"role": "user", "content": prompt}],
# #                     temperature=0.3,
# #                     max_tokens=300,
# #                 )
# #                 content = response.choices[0].message.content
# #                 label = re.search(r"(positive|neutral|negative)", content.lower())
# #                 label = label.group(1) if label else "neutral"
# #                 justification = content.strip()

# #             rows.append({
# #                 "file_path": str(f),
# #                 "score": score,
# #                 "sentiment_label": label,
# #                 "sentiment_justification": justification,
# #             })

# #         except Exception as e:
# #             print(f"❌ Error: {f} — {e}")

# #     if rows:
# #         with open(out_file, "w", newline="", encoding="utf-8") as out:
# #             writer = csv.DictWriter(out, fieldnames=rows[0].keys())
# #             writer.writeheader()
# #             writer.writerows(rows)
# #         print(f"✅ Sentiment analysis saved to {out_file}")

# # # -----------------------------
# # # CLUSTERING MODE
# # # -----------------------------
# # def run_clustering_mode(input_dir, output_dir, method):
# #     files = list(Path(input_dir).rglob("*.json"))
# #     out_file = Path(output_dir) / f"clustering_result_{method}.csv"
# #     rows = []

# #     if method != "local":
# #         raise NotImplementedError("LLM-based clustering not supported yet.")

# #     model = SentenceTransformer("all-MiniLM-L6-v2")
# #     reasonings = []
# #     paths = []
# #     scores = []

# #     for f in files:
# #         try:
# #             data = json.load(open(f))
# #             reasoning = data.get("reasoning", "")
# #             if not reasoning.strip():
# #                 continue
# #             reasonings.append(reasoning)
# #             paths.append(str(f))
# #             scores.append(float(data.get("score", -1)))
# #         except Exception as e:
# #             print(f"❌ Error loading: {f} — {e}")

# #     embeddings = model.encode(reasonings)
# #     n_clusters = min(5, len(embeddings))
# #     kmeans = KMeans(n_clusters=n_clusters, random_state=42)
# #     labels = kmeans.fit_predict(embeddings)

# #     for path, score, label in zip(paths, scores, labels):
# #         rows.append({"file_path": path, "score": score, "cluster": label})

# #     if rows:
# #         with open(out_file, "w", newline="", encoding="utf-8") as out:
# #             writer = csv.DictWriter(out, fieldnames=rows[0].keys())
# #             writer.writeheader()
# #             writer.writerows(rows)
# #         print(f"✅ Clustering results saved to {out_file}")

# # # -----------------------------
# # # MAIN DISPATCHER
# # # -----------------------------
# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--input", required=True)
# #     parser.add_argument("--output", required=True)
# #     parser.add_argument("--mode", choices=["grid", "sentiment", "clustering"], required=True)
# #     parser.add_argument("--method", choices=["local", "llm"], required=False)
# #     args = parser.parse_args()

# #     os.makedirs(args.output, exist_ok=True)

# #     if args.mode == "grid":
# #         run_grid_mode(args.input, args.output)
# #     elif args.mode == "sentiment":
# #         run_sentiment_mode(args.input, args.output, args.method)
# #     elif args.mode == "clustering":
# #         run_clustering_mode(args.input, args.output, args.method)


# #Not totally GOOOD!!!!!
# # # reasoning_analyzer.py - Multi-mode reasoning analysis
# # import os
# # import re
# # import json
# # import csv
# # import argparse
# # from pathlib import Path
# # from tqdm import tqdm
# # from dotenv import load_dotenv

# # load_dotenv()

# # # Optional: load OpenAI client only if needed
# # try:
# #     from openai import OpenAI
# #     openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))
# # except ImportError:
# #     openai_client = None

# # # Optional: load transformers for local methods
# # try:
# #     from transformers import AutoTokenizer, AutoModelForSequenceClassification
# #     from transformers import pipeline
# #     from sentence_transformers import SentenceTransformer
# #     from sklearn.cluster import KMeans
# # except ImportError:
# #     pass

# # ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# # # === Utilities ===
# # def collect_result_files(input_dir):
# #     result_files = []
# #     for root, _, files in os.walk(input_dir):
# #         for file in files:
# #             if file.endswith(".json") and "output" in file:
# #                 result_files.append(Path(root) / file)
# #     return result_files


# # def load_reasoning(file_path):
# #     with open(file_path, "r", encoding="utf-8") as f:
# #         data = json.load(f)
# #     return data.get("reasoning", ""), float(data.get("score", -1))


# # # === Mode: grid ===
# # def build_grid_prompt(reasoning):
# #     return f"""
# # You are a senior software engineering researcher. 
# # Analyze the following readability evaluation and determine whether it addresses each of the following six aspects:
# # - naming
# # - comments
# # - indentation
# # - structure
# # - complexity
# # - clarity

# # For each aspect, assign:
# # - 0 = not mentioned
# # - 1 = mentioned briefly
# # - 2 = discussed in depth

# # Return ONLY the following JSON format (inside triple backticks):
# # ```{{ "naming": 0-2, "comments": 0-2, "indentation": 0-2, "structure": 0-2, "complexity": 0-2, "clarity": 0-2 }}```

# # Now evaluate this reasoning:

# # {reasoning}
# # """.strip()

# # def extract_json_block(text):
# #     match = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
# #     if match:
# #         return json.loads(match.group(1))
# #     raise ValueError("No JSON block found")

# # def run_grid_mode(input_dir, output_dir):
# #     result_files = collect_result_files(input_dir)
# #     rows = []
# #     for file_path in tqdm(result_files, desc="[GRID] Processing files"):
# #         try:
# #             reasoning, score = load_reasoning(file_path)
# #             if score < 0 or not reasoning:
# #                 continue
# #             prompt = build_grid_prompt(reasoning)
# #             response = openai_client.chat.completions.create(
# #                 model="gpt-4o",
# #                 messages=[{"role": "user", "content": prompt}],
# #                 temperature=0.2, max_tokens=300
# #             )
# #             grid_scores = extract_json_block(response.choices[0].message.content)
# #             row = {"file_path": str(file_path), "score": score}
# #             row.update(grid_scores)
# #             rows.append(row)
# #         except Exception as e:
# #             print(f"❌ Error: {file_path} — {e}")

# #     output_path = Path(output_dir) / "grid_scores.csv"
# #     os.makedirs(output_path.parent, exist_ok=True)
# #     with open(output_path, "w", newline="", encoding="utf-8") as f:
# #         writer = csv.DictWriter(f, fieldnames=["file_path", "score"] + ASPECTS)
# #         writer.writeheader()
# #         writer.writerows(rows)
# #     print(f"✅ Grid analysis saved to {output_path}")


# # # === Mode: sentiment ===
# # def run_sentiment_mode(input_dir, output_dir, method):
# #     result_files = collect_result_files(input_dir)
# #     rows = []

# #     if method == "local":
# #         classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")
    
# #     for file_path in tqdm(result_files, desc="[SENTIMENT] Processing files"):
# #         try:
# #             reasoning, score = load_reasoning(file_path)
# #             if score < 0 or not reasoning:
# #                 continue
# #             if method == "local":
# #                 label = classifier(reasoning)[0]["label"].lower()
# #             else:
# #                 prompt = f"Is this reasoning overall positive, neutral, or negative in tone?\n\n{reasoning}"
# #                 response = openai_client.chat.completions.create(
# #                     model="gpt-4o",
# #                     messages=[{"role": "user", "content": prompt}],
# #                     temperature=0.2, max_tokens=10
# #                 )
# #                 label = response.choices[0].message.content.strip().lower()
# #             rows.append({"file_path": str(file_path), "score": score, "sentiment": label})
# #         except Exception as e:
# #             print(f"❌ Error: {file_path} — {e}")

# #     output_path = Path(output_dir) / "sentiment_scores.csv"
# #     os.makedirs(output_path.parent, exist_ok=True)
# #     with open(output_path, "w", newline="", encoding="utf-8") as f:
# #         writer = csv.DictWriter(f, fieldnames=["file_path", "score", "sentiment"])
# #         writer.writeheader()
# #         writer.writerows(rows)
# #     print(f"✅ Sentiment analysis saved to {output_path}")


# # # === Mode: clustering ===
# # def run_clustering_mode(input_dir, output_dir, method):
# #     result_files = collect_result_files(input_dir)
# #     reasonings = []
# #     file_paths = []

# #     for file_path in result_files:
# #         reasoning, score = load_reasoning(file_path)
# #         if score >= 0 and reasoning:
# #             reasonings.append(reasoning)
# #             file_paths.append(str(file_path))

# #     if method == "local":
# #         model = SentenceTransformer("all-MiniLM-L6-v2")
# #         embeddings = model.encode(reasonings)
# #         kmeans = KMeans(n_clusters=6, random_state=42).fit(embeddings)
# #         clusters = kmeans.labels_
# #     else:
# #         raise NotImplementedError("Clustering with LLM is not yet supported.")

# #     output_path = Path(output_dir) / "clustering_results.csv"
# #     os.makedirs(output_path.parent, exist_ok=True)
# #     with open(output_path, "w", newline="", encoding="utf-8") as f:
# #         writer = csv.DictWriter(f, fieldnames=["file_path", "cluster"])
# #         writer.writeheader()
# #         for fp, label in zip(file_paths, clusters):
# #             writer.writerow({"file_path": fp, "cluster": label})
# #     print(f"✅ Clustering results saved to {output_path}")


# # # === Mode: extraction ===
# # def run_extraction_mode(input_dir, output_dir):
# #     result_files = collect_result_files(input_dir)
# #     rows = []
# #     for file_path in tqdm(result_files, desc="[EXTRACTION] Processing files"):
# #         try:
# #             reasoning, score = load_reasoning(file_path)
# #             if score < 0 or not reasoning:
# #                 continue
# #             prompt = f"""
# # Extract the aspects mentioned in the reasoning. Possible aspects include:
# # - naming
# # - comments
# # - indentation
# # - structure
# # - complexity
# # - clarity

# # Return the list of mentioned aspects in JSON: {{ "aspects": [ ... ] }}

# # Reasoning:
# # {reasoning}
# # """.strip()
# #             response = openai_client.chat.completions.create(
# #                 model="gpt-4o",
# #                 messages=[{"role": "user", "content": prompt}],
# #                 temperature=0.2, max_tokens=100
# #             )
# #             result = extract_json_block(response.choices[0].message.content)
# #             rows.append({"file_path": str(file_path), "score": score, "aspects": ",".join(result.get("aspects", []))})
# #         except Exception as e:
# #             print(f"❌ Error: {file_path} — {e}")

# #     output_path = Path(output_dir) / "aspect_extraction.csv"
# #     os.makedirs(output_path.parent, exist_ok=True)
# #     with open(output_path, "w", newline="", encoding="utf-8") as f:
# #         writer = csv.DictWriter(f, fieldnames=["file_path", "score", "aspects"])
# #         writer.writeheader()
# #         writer.writerows(rows)
# #     print(f"✅ Aspect extraction saved to {output_path}")


# # # === Entry point ===
# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser(description="Analyze reasoning fields with multiple modes")
# #     parser.add_argument("--input", required=True, help="Directory with LLM JSON outputs")
# #     parser.add_argument("--output", required=True, help="Directory to save analysis results")
# #     parser.add_argument("--mode", required=True, choices=["grid", "sentiment", "clustering", "extraction"], help="Analysis mode")
# #     parser.add_argument("--method", choices=["local", "llm"], default="llm", help="Method to use (if applicable)")
# #     args = parser.parse_args()

# #     if args.mode == "grid":
# #         run_grid_mode(args.input, args.output)
# #     elif args.mode == "sentiment":
# #         run_sentiment_mode(args.input, args.output, args.method)
# #     elif args.mode == "clustering":
# #         run_clustering_mode(args.input, args.output, args.method)
# #     elif args.mode == "extraction":
# #         run_extraction_mode(args.input, args.output)



# ########Good with only grid
# # import os
# # import json
# # import csv
# # import argparse
# # import time
# # import re
# # from pathlib import Path
# # from openai import OpenAI
# # from dotenv import load_dotenv
# # from tqdm import tqdm

# # # Load environment variables
# # load_dotenv()
# # client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))

# # # Constants
# # MAX_RETRIES = 5
# # WAIT_SECONDS = 5
# # ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# # # Build prompt to analyze reasoning
# # def build_grid_prompt(reasoning_text):
# #     return f"""
# # You are a senior software engineering researcher. 
# # Analyze the following readability evaluation and determine whether it addresses each of the following six aspects:
# # - naming
# # - comments
# # - indentation
# # - structure
# # - complexity
# # - clarity

# # For each aspect, assign:
# # - 0 = not mentioned
# # - 1 = mentioned briefly
# # - 2 = discussed in depth

# # Return ONLY the following JSON format (inside triple backticks):
# # {{ "naming": 0-2, "comments": 0-2, "indentation": 0-2, "structure": 0-2, "complexity": 0-2, "clarity": 0-2 }}


# # Now evaluate this reasoning:

# # {reasoning_text}

# # Provide only the final JSON inside triple backticks.
# # """.strip()

# # # Extract JSON from triple backticks
# # def extract_json_block(text):
# #     match = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
# #     if match:
# #         return match.group(1)
# #     raise ValueError("JSON block not found in response")

# # # Call LLM to get aspect analysis
# # def query_llm_for_grid(prompt, retries=MAX_RETRIES):
# #     for attempt in range(retries):
# #         try:
# #             response = client.chat.completions.create(
# #                 model="gpt-4o",
# #                 messages=[{"role": "user", "content": prompt}],
# #                 temperature=0.2,
# #                 max_tokens=300
# #             )
# #             text = response.choices[0].message.content
# #             return json.loads(extract_json_block(text))
# #         except Exception as e:
# #             if attempt < retries - 1:
# #                 time.sleep(WAIT_SECONDS)
# #             else:
# #                 raise e

# # # Recursively collect JSON result files
# # def collect_result_files(input_dir):
# #     result_files = []
# #     for root, _, files in os.walk(input_dir):
# #         for file in files:
# #             if file.endswith(".json") and "output" in file:
# #                 result_files.append(Path(root) / file)
# #     return result_files

# # # Main logic
# # def process_grid_analysis(input_dir, output_dir):
# #     input_dir = Path(input_dir)
# #     output_dir = Path(output_dir)
# #     output_path = output_dir / "grid_scores.csv"
# #     os.makedirs(output_path.parent, exist_ok=True)

# #     result_files = collect_result_files(input_dir)
# #     rows = []

# #     for file_path in tqdm(result_files, desc="Processing reasoning evaluations"):
# #         try:
# #             with open(file_path, "r", encoding="utf-8") as f:
# #                 data = json.load(f)

# #             score = float(data.get("score", -1))
# #             reasoning = data.get("reasoning", "")
# #             groundtruth = data.get("groundtruth_score", "N/A")

# #             if score < 0 or not reasoning:
# #                 continue

# #             # Normalize LLM score from 0–20 → 1–5
# #             normalized = round((score / 20) * 4 + 1, 2)
# #             if normalized < 2.5:
# #                 category = "unreadable"
# #             elif normalized < 3.5:
# #                 category = "neutral"
# #             else:
# #                 category = "readable"

# #             # Get aspect breakdown from LLM
# #             prompt = build_grid_prompt(reasoning)
# #             grid_scores = query_llm_for_grid(prompt)

# #             row = {
# #                 "file_path": str(file_path),
# #                 "score": score,
# #                 "groundtruth_score": groundtruth,
# #                 "normalized_score": normalized,
# #                 "likert_category": category
# #             }
# #             row.update({aspect: grid_scores.get(aspect, "") for aspect in ASPECTS})
# #             rows.append(row)

# #         except Exception as e:
# #             print(f"❌ Error processing {file_path}: {e}")

# #     # Write results
# #     if rows:
# #         with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
# #             fieldnames = ["file_path", "score", "groundtruth_score", "normalized_score", "likert_category"] + ASPECTS
# #             writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
# #             writer.writeheader()
# #             writer.writerows(rows)
# #         print(f"\n✅ Grid analysis complete. Output saved to: {output_path}")
# #     else:
# #         print("\n⚠️ No valid results found.")

# # # CLI
# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser(description="Analyze LLM reasoning fields into aspect grids.")
# #     parser.add_argument("--input", type=str, required=True, help="Directory containing LLM JSON outputs")
# #     parser.add_argument("--output", type=str, required=True, help="Directory to save the CSV results")
# #     args = parser.parse_args()

# #     process_grid_analysis(args.input, args.output)





































# # # import os
# # # import json
# # # import csv
# # # import argparse
# # # from pathlib import Path
# # # from openai import OpenAI
# # # from dotenv import load_dotenv
# # # from tqdm import tqdm

# # # # Load environment variables
# # # load_dotenv()
# # # client = OpenAI(api_key=os.getenv("OPENAI_API_KEY-1"))

# # # # Constants
# # # MAX_RETRIES = 5
# # # WAIT_SECONDS = 5
# # # ASPECTS = ["naming", "comments", "indentation", "structure", "complexity", "clarity"]

# # # # Build prompt for one reasoning string
# # # def build_grid_prompt(reasoning_text):
# # #     prompt = f"""
# # # 	You are a senior software engineering researcher. 
# # # 	Analyze the following readability evaluation and determine whether it addresses each of the following six aspects:
# # # 	- naming
# # # 	- comments
# # # 	- indentation
# # # 	- structure
# # # 	- complexity
# # # 	- clarity

# # # 	For each aspect, assign:
# # # 	- 0 = not mentioned
# # # 	- 1 = mentioned briefly
# # # 	- 2 = discussed in depth

# # # 	Return ONLY the following JSON format (inside triple backticks):
# # # 	```
# # # 	{{
# # # 	  "naming": 0-2,
# # # 	  "comments": 0-2,
# # # 	  "indentation": 0-2,
# # # 	  "structure": 0-2,
# # # 	  "complexity": 0-2,
# # # 	  "clarity": 0-2
# # # 	}}
# # #     ```

# # # 	Now evaluate this reasoning:
	
# # # 	{reasoning_text}
	
# # # 	Provide only the final JSON inside triple backticks.
# # # 	"""
# # #     return prompt.strip()

# # # # Call OpenAI API to extract aspect grid
# # # def query_llm_for_grid(prompt, retries=MAX_RETRIES):
# # #     for attempt in range(retries):
# # #         try:
# # #             response = client.chat.completions.create(
# # #                 model="gpt-4o",
# # #                 messages=[{"role": "user", "content": prompt}],
# # #                 temperature=0.2,
# # #                 max_tokens=300
# # #             )
# # #             text = response.choices[0].message.content
# # #             extracted = extract_json_block(text)
# # #             return json.loads(extracted)
# # #         except Exception as e:
# # #             if attempt < retries - 1:
# # #                 import time
# # #                 time.sleep(WAIT_SECONDS)
# # #             else:
# # #                 raise e

# # # # Extract JSON block from triple backticks
# # # def extract_json_block(text):
# # #     import re
# # #     match = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
# # #     if match:
# # #         return match.group(1)
# # #     raise ValueError("JSON block not found in response")

# # # # Recursively find JSON files with reasoning
# # # def collect_result_files(input_dir):
# # #     result_files = []
# # #     for root, _, files in os.walk(input_dir):
# # #         for file in files:
# # #             if file.endswith(".json") and "output" in file:
# # #                 result_files.append(Path(root) / file)
# # #     return result_files

# # # # Main processing loop

# # # def process_grid_analysis(input_dir, output_dir):
# # #     input_dir = Path(input_dir)
# # #     output_dir = Path(output_dir)
# # #     files = collect_result_files(input_dir)

# # #     rows = []
# # #     for file_path in tqdm(files, desc="Processing snippets for grid analysis"):
# # #         try:
# # #             with open(file_path, "r", encoding="utf-8") as f:
# # #                 data = json.load(f)

# # #             if "reasoning" not in data:
# # #                 continue

# # #             prompt = build_grid_prompt(data["reasoning"])
# # #             grid_scores = query_llm_for_grid(prompt)

# # #             groundtruth = data.get("groundtruth_score", None)
# # #             normalized = None
# # #             likert = None

# # #             if groundtruth is not None:
# # #                 groundtruth = float(groundtruth)
# # #                 normalized = round((groundtruth / 20) * 4 + 1, 2)  # 1.00 to 5.00 scale
# # #                 if normalized < 2.5:
# # #                     likert = "unreadable"
# # #                 elif normalized < 3.5:
# # #                     likert = "neutral"
# # #                 else:
# # #                     likert = "readable"

# # #             row = {
# # #                 "file_path": str(file_path),
# # #                 "score": data.get("score", ""),
# # #                 "groundtruth_score": groundtruth,
# # #                 "normalized_score": round(normalized, 2) if normalized else "",
# # #                 "likert_category": likert if likert else ""
# # #             }
# # #             row.update({aspect: grid_scores.get(aspect, "") for aspect in ASPECTS})
# # #             rows.append(row)
# # #         except Exception as e:
# # #             print(f"Error in file {file_path}: {e}")

# # #     if rows:
# # #         output_path = output_dir / "grid_scores.csv"
# # #         os.makedirs(output_path.parent, exist_ok=True)
# # #         fieldnames = [
# # #             "file_path", "score", "groundtruth_score", "normalized_score", "likert_category"
# # #         ] + ASPECTS

# # #         with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
# # #             writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
# # #             writer.writeheader()
# # #             writer.writerows(rows)

# # #         print(f"\n✅ Grid analysis complete. Output saved to {output_path}")
# # #     else:
# # #         print("\n⚠️ No results were processed.")

# # # # CLI
# # # if __name__ == "__main__":
# # #     parser = argparse.ArgumentParser(description="Analyze reasoning fields into structured aspect grid")
# # #     parser.add_argument("--input", type=str, required=True, help="Input directory with LLM outputs")
# # #     parser.add_argument("--output", type=str, required=True, help="Output directory for grid CSV")
# # #     args = parser.parse_args()

# # #     process_grid_analysis(args.input, args.output)

