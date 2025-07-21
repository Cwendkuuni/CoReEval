import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# === CONFIGURATION ===
RESULTS_ROOT = "/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs"
SCALABRINO_DIR = os.path.join(RESULTS_ROOT, "scalabrino_direct")
OUTPUT_CSV = "aggregated_stats/all_readability_scores.csv"
Path("aggregated_stats").mkdir(exist_ok=True)

BLOCKED_MODELS = {"GEMINI", "LLAMA", "LLAMA3-LOCAL"}

def classify_likert(score_float):
    if not (1 <= score_float <= 5):
        return "unknown"
    if score_float < 2.5:
        return "unreadable"
    elif score_float < 3.5:
        return "neutral"
    else:
        return "readable"

def extract_info_from_path(path):
    parts = Path(path).parts
    try:
        group_idx = parts.index("Results_Outputs") + 1
        group = parts[group_idx]
        persona = parts[group_idx + 1]
        dataset = parts[group_idx + 2]
        language = parts[group_idx + 3]
        code_type = parts[group_idx + 4]
        model = parts[group_idx + 5].upper()
        prompt = parts[group_idx + 6]
        top_p = float(parts[group_idx + 7])
        temperature = float(parts[group_idx + 8])
        return group, persona, dataset, language, code_type, model, prompt, top_p, temperature
    except Exception:
        return "unknown", "unknown", "unknown", "unknown", "unknown", "unknown", "unknown", -1, -1

def process_json(path, source, model, code_type, language, meta, rows):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ Failed to load {path}: {e}")
        return

    snippet_id = Path(path).stem.replace("_output-it-", "-")

    # === HUMAN ===
    if "groundtruth_score" in data:
        score = data["groundtruth_score"]
        if score not in [None, "N/A"]:
            score_float = float(score)
            likert = classify_likert(score_float)
            rows.append({
                "snippet_id": snippet_id,
                "score": score_float,
                "normalized_score": score_float,
                "likert": likert,
                "source": "HUMAN",
                "model": "HUMAN",
                "code_type": code_type,
                "language": language,
                **meta
            })

    # === LLM ou SCALABRINO ===
    if "normalized_score" in data:
        score = data["normalized_score"]
        if score not in [None, "N/A"]:
            score_float = float(score)
            likert = data.get("likert_category", classify_likert(score_float))
            rows.append({
                "snippet_id": snippet_id,
                "score": score_float,
                "normalized_score": score_float,
                "likert": likert,
                "source": source,
                "model": model,
                "code_type": code_type,
                "language": language,
                **meta
            })

def load_all_entries():
    rows = []

    for group in ["templates", "templates-2"]:
        root = os.path.join(RESULTS_ROOT, group)
        for dirpath, _, filenames in os.walk(root):
            for f in filenames:
                if not f.endswith(".json"):
                    continue
                full_path = os.path.join(dirpath, f)
                group, persona, dataset, language, code_type, model, prompt, top_p, temperature = extract_info_from_path(full_path)
                if model in BLOCKED_MODELS:
                    continue
                source = "LLM" if "output-it-" in f else "HUMAN"
                meta = {
                    "group": group,
                    "persona": persona,
                    "dataset": dataset,
                    "prompt": prompt,
                    "top_p": top_p,
                    "temperature": temperature
                }
                process_json(full_path, source, model, code_type, language, meta, rows)

    # === SCALABRINO ===
    for dataset in os.listdir(SCALABRINO_DIR):
        for language in os.listdir(os.path.join(SCALABRINO_DIR, dataset)):
            for code_type in os.listdir(os.path.join(SCALABRINO_DIR, dataset, language)):
                base_path = os.path.join(SCALABRINO_DIR, dataset, language, code_type, "SCALABRINO", "Iteration-1")
                if not os.path.exists(base_path):
                    continue
                for f in os.listdir(base_path):
                    if not f.endswith(".json"):
                        continue
                    full_path = os.path.join(base_path, f)
                    meta = {
                        "group": "scalabrino_direct",
                        "persona": "unknown",
                        "dataset": dataset,
                        "prompt": "none",
                        "top_p": -1,
                        "temperature": -1
                    }
                    process_json(full_path, "SCALABRINO", "SCALABRINO", code_type, language, meta, rows)

    return rows

def main():
    print("🔎 Extracting all scores with metadata...")
    rows = load_all_entries()
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"✅ Scores extracted: {len(df)}")
    print(f"📄 Output saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()


# # ########################GOOD WITH LIKERT FOR HUMAN ENRICHIE FOR RQ2 BUT PROBLEM WITH HUMAN CATEGORI LIKERT

# # extract_all_scores.py

# import os
# import json
# import pandas as pd
# from pathlib import Path
# from tqdm import tqdm

# # === CONFIGURATION ===
# RESULTS_ROOT = "/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs"
# SCALABRINO_DIR = os.path.join(RESULTS_ROOT, "scalabrino_direct")
# OUTPUT_CSV = "aggregated_stats/all_readability_scores.csv"
# Path("aggregated_stats").mkdir(exist_ok=True)

# BLOCKED_MODELS = {"GEMINI", "LLAMA", "LLAMA3-LOCAL"}

# def classify_likert(score_float):
#     if 0 <= score_float <= 20:
#         normalized_score = round((score_float / 20) * 4 + 1, 2)
#         if normalized_score < 2.5:
#             return "unreadable"
#         elif normalized_score < 3.5:
#             return "neutral"
#         else:
#             return "readable"
#     else:
#         return "unknown"

# def extract_info_from_path(path):
#     parts = Path(path).parts
#     try:
#         group_idx = parts.index("Results_Outputs") + 1
#         group = parts[group_idx]
#         persona = parts[group_idx + 1]
#         dataset = parts[group_idx + 2]
#         language = parts[group_idx + 3]
#         code_type = parts[group_idx + 4]
#         model = parts[group_idx + 5].upper()
#         prompt = parts[group_idx + 6]
#         top_p = float(parts[group_idx + 7])
#         temperature = float(parts[group_idx + 8])
#         return group, persona, dataset, language, code_type, model, prompt, top_p, temperature
#     except Exception:
#         return "unknown", "unknown", "unknown", "unknown", "unknown", "unknown", "unknown", -1, -1

# def process_json(path, source, model, code_type, language, meta, rows):
#     try:
#         with open(path, encoding="utf-8") as f:
#             data = json.load(f)
#     except Exception as e:
#         print(f"❌ Failed to load {path}: {e}")
#         return

#     snippet_id = Path(path).stem.replace("_output-it-", "-")

#     # === HUMAN ===
#     if "groundtruth_score" in data:
#         score = data["groundtruth_score"]
#         if score not in [None, "N/A"]:
#             score_float = float(score)
#             likert = classify_likert(score_float)
#             rows.append({
#                 "snippet_id": snippet_id,
#                 "score": score_float,
#                 "likert": likert,
#                 "source": "HUMAN",
#                 "model": "HUMAN",
#                 "code_type": code_type,
#                 "language": language,
#                 **meta
#             })

#     # === LLM ou SCALABRINO ===
#     if "normalized_score" in data:
#         score = data["normalized_score"]
#         if score not in [None, "N/A"]:
#             rows.append({
#                 "snippet_id": snippet_id,
#                 "score": float(score),
#                 "likert": data.get("likert_category", "unknown"),
#                 "source": source,
#                 "model": model,
#                 "code_type": code_type,
#                 "language": language,
#                 **meta
#             })

# def load_all_entries():
#     rows = []

#     for group in ["templates", "templates-2"]:
#         root = os.path.join(RESULTS_ROOT, group)
#         for dirpath, _, filenames in os.walk(root):
#             for f in filenames:
#                 if not f.endswith(".json"):
#                     continue
#                 full_path = os.path.join(dirpath, f)
#                 group, persona, dataset, language, code_type, model, prompt, top_p, temperature = extract_info_from_path(full_path)
#                 if model in BLOCKED_MODELS:
#                     continue
#                 source = "LLM" if "output-it-" in f else "HUMAN"
#                 meta = {
#                     "group": group,
#                     "persona": persona,
#                     "dataset": dataset,
#                     "prompt": prompt,
#                     "top_p": top_p,
#                     "temperature": temperature
#                 }
#                 process_json(full_path, source, model, code_type, language, meta, rows)

#     # === SCALABRINO ===
#     for dataset in os.listdir(SCALABRINO_DIR):
#         for language in os.listdir(os.path.join(SCALABRINO_DIR, dataset)):
#             for code_type in os.listdir(os.path.join(SCALABRINO_DIR, dataset, language)):
#                 base_path = os.path.join(SCALABRINO_DIR, dataset, language, code_type, "SCALABRINO", "Iteration-1")
#                 if not os.path.exists(base_path):
#                     continue
#                 for f in os.listdir(base_path):
#                     if not f.endswith(".json"):
#                         continue
#                     full_path = os.path.join(base_path, f)
#                     meta = {
#                         "group": "scalabrino_direct",
#                         "persona": "unknown",
#                         "dataset": dataset,
#                         "prompt": "none",
#                         "top_p": -1,
#                         "temperature": -1
#                     }
#                     process_json(full_path, "SCALABRINO", "SCALABRINO", code_type, language, meta, rows)

#     return rows

# def main():
#     print("🔎 Extracting all scores with metadata...")
#     rows = load_all_entries()
#     df = pd.DataFrame(rows)
#     df.to_csv(OUTPUT_CSV, index=False)
#     print(f"✅ Scores extracted: {len(df)}")
#     print(f"📄 Output saved to: {OUTPUT_CSV}")

# if __name__ == "__main__":
#     main()


# ########################GOOD WITH LIKERT FOR HUMAN BUT NOT ENRICHIE FOR RQ2

# extract_all_scores.py

# import os
# import json
# import pandas as pd
# from pathlib import Path
# from tqdm import tqdm

# # === CONFIGURATION ===
# RESULTS_ROOT = "/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs"
# SCALABRINO_DIR = os.path.join(RESULTS_ROOT, "scalabrino_direct")
# OUTPUT_CSV = "aggregated_stats/all_readability_scores.csv"
# Path("aggregated_stats").mkdir(exist_ok=True)

# # === FILTRES MODELES INTERDITS ===
# BLOCKED_MODELS = {"GEMINI", "LLAMA", "LLAMA3-LOCAL"}

# def classify_likert(score_float):
#     """Classify directly a score between 1 and 5 into a Likert category"""
#     if score_float < 2.5:
#         return "unreadable"
#     elif score_float < 3.5:
#         return "neutral"
#     else:
#         return "readable"

# def extract_info_from_path(path):
#     parts = Path(path).parts
#     try:
#         group_idx = parts.index("Results_Outputs") + 1
#         group = parts[group_idx]
#         profile = parts[group_idx + 1]
#         dataset = parts[group_idx + 2]
#         language = parts[group_idx + 3]
#         code_type = parts[group_idx + 4]
#         model = parts[group_idx + 5].upper()
#         return group, profile, dataset, language, code_type, model
#     except Exception:
#         return None, None, None, "unknown", "unknown", "unknown"

# def process_json(path, source, model, code_type, language, rows):
#     try:
#         with open(path, encoding="utf-8") as f:
#             data = json.load(f)
#     except Exception as e:
#         print(f"❌ Failed to load {path}: {e}")
#         return

#     snippet_id = Path(path).stem.replace("_output-it-", "-")

#     # === HUMAN ===
#     if "groundtruth_score" in data:
#         score = data["groundtruth_score"]
#         if score not in [None, "N/A"]:
#             score_float = float(score)
#             likert = classify_likert(score_float)
#             rows.append({
#                 "snippet_id": snippet_id,
#                 "score": score_float,
#                 "likert": likert,
#                 "source": "HUMAN",
#                 "model": "HUMAN",
#                 "code_type": code_type,
#                 "language": language
#             })

#     # === LLM ou SCALABRINO ===
#     if "normalized_score" in data:
#         score = data["normalized_score"]
#         if score not in [None, "N/A"]:
#             rows.append({
#                 "snippet_id": snippet_id,
#                 "score": float(score),
#                 "likert": data.get("likert_category", "unknown"),
#                 "source": source,
#                 "model": model,
#                 "code_type": code_type,
#                 "language": language
#             })

# def load_all_entries():
#     rows = []

#     # === LLM et HUMAN depuis templates et templates-2 ===
#     for group in ["templates", "templates-2"]:
#         root = os.path.join(RESULTS_ROOT, group)
#         for dirpath, _, filenames in os.walk(root):
#             for f in filenames:
#                 if not f.endswith(".json"):
#                     continue
#                 full_path = os.path.join(dirpath, f)
#                 group, profile, dataset, language, code_type, model = extract_info_from_path(full_path)
#                 if model in BLOCKED_MODELS:
#                     continue
#                 source = "LLM" if "output-it-" in f else "HUMAN"
#                 process_json(full_path, source, model, code_type, language, rows)

#     # === SCALABRINO ===
#     for dataset in os.listdir(SCALABRINO_DIR):
#         for language in os.listdir(os.path.join(SCALABRINO_DIR, dataset)):
#             for code_type in os.listdir(os.path.join(SCALABRINO_DIR, dataset, language)):
#                 base_path = os.path.join(SCALABRINO_DIR, dataset, language, code_type, "SCALABRINO", "Iteration-1")
#                 if not os.path.exists(base_path):
#                     continue
#                 for f in os.listdir(base_path):
#                     if not f.endswith(".json"):
#                         continue
#                     full_path = os.path.join(base_path, f)
#                     process_json(full_path, "SCALABRINO", "SCALABRINO", code_type, language, rows)

#     return rows

# def main():
#     print("🔎 Extracting all scores...")
#     rows = load_all_entries()
#     df = pd.DataFrame(rows)
#     df.to_csv(OUTPUT_CSV, index=False)
#     print(f"✅ Scores extracted: {len(df)}")
#     print(f"📄 Output saved to: {OUTPUT_CSV}")

# if __name__ == "__main__":
#     main()



########################GOOD WITHOUT LIKERT FOR HUMAN
# # extract_all_scores.py

# import os
# import json
# import pandas as pd
# from pathlib import Path
# from tqdm import tqdm

# # === CONFIGURATION ===
# RESULTS_ROOT = "/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs"
# SCALABRINO_DIR = os.path.join(RESULTS_ROOT, "scalabrino_direct")
# OUTPUT_CSV = "aggregated_stats/all_readability_scores.csv"
# Path("aggregated_stats").mkdir(exist_ok=True)

# # === FILTRES MODELES INTERDITS ===
# BLOCKED_MODELS = {"GEMINI", "LLAMA", "LLAMA3-LOCAL"}

# def extract_info_from_path(path):
#     parts = Path(path).parts
#     try:
#         group_idx = parts.index("Results_Outputs") + 1
#         group = parts[group_idx]
#         profile = parts[group_idx + 1]
#         dataset = parts[group_idx + 2]
#         language = parts[group_idx + 3]
#         code_type = parts[group_idx + 4]
#         model = parts[group_idx + 5].upper()
#         return group, profile, dataset, language, code_type, model
#     except Exception:
#         return None, None, None, "unknown", "unknown", "unknown"

# def process_json(path, source, model, code_type, language, rows):
#     try:
#         with open(path, encoding="utf-8") as f:
#             data = json.load(f)
#     except Exception as e:
#         print(f"❌ Failed to load {path}: {e}")
#         return

#     snippet_id = Path(path).stem.replace("_output-it-", "-")

#     # === HUMAN ===
#     if "groundtruth_score" in data:
#         score = data["groundtruth_score"]
#         if score not in [None, "N/A"]:
#             rows.append({
#                 "snippet_id": snippet_id,
#                 "score": float(score),
#                 "likert": "",
#                 "source": "HUMAN",
#                 "model": "HUMAN",
#                 "code_type": code_type,
#                 "language": language
#             })

#     # === LLM ou SCALABRINO ===
#     if "normalized_score" in data:
#         score = data["normalized_score"]
#         if score not in [None, "N/A"]:
#             rows.append({
#                 "snippet_id": snippet_id,
#                 "score": float(score),
#                 "likert": data.get("likert_category", "unknown"),
#                 "source": source,
#                 "model": model,
#                 "code_type": code_type,
#                 "language": language
#             })

# def load_all_entries():
#     rows = []

#     # === LLM et HUMAN depuis templates et templates-2 ===
#     for group in ["templates", "templates-2"]:
#         root = os.path.join(RESULTS_ROOT, group)
#         for dirpath, _, filenames in os.walk(root):
#             for f in filenames:
#                 if not f.endswith(".json"):
#                     continue
#                 full_path = os.path.join(dirpath, f)
#                 group, profile, dataset, language, code_type, model = extract_info_from_path(full_path)
#                 if model in BLOCKED_MODELS:
#                     continue
#                 source = "LLM" if "output-it-" in f else "HUMAN"
#                 process_json(full_path, source, model, code_type, language, rows)

#     # === SCALABRINO ===
#     for dataset in os.listdir(SCALABRINO_DIR):
#         for language in os.listdir(os.path.join(SCALABRINO_DIR, dataset)):
#             for code_type in os.listdir(os.path.join(SCALABRINO_DIR, dataset, language)):
#                 base_path = os.path.join(SCALABRINO_DIR, dataset, language, code_type, "SCALABRINO", "Iteration-1")
#                 for f in os.listdir(base_path):
#                     if not f.endswith(".json"):
#                         continue
#                     full_path = os.path.join(base_path, f)
#                     process_json(full_path, "SCALABRINO", "SCALABRINO", code_type, language, rows)

#     return rows

# def main():
#     print("🔎 Extracting all scores...")
#     rows = load_all_entries()
#     df = pd.DataFrame(rows)
#     df.to_csv(OUTPUT_CSV, index=False)
#     print(f"✅ Scores extracted: {len(df)}")
#     print(f"📄 Output saved to: {OUTPUT_CSV}")

# if __name__ == "__main__":
#     main()
