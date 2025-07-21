# reasoning_analysis/sentiment.py
# reasoning_analysis/sentiment.py

import os
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm

from utils import collect_result_files, extract_metadata, build_sentiment_prompt
from llm_interface import get_llm_client

def load_already_processed(csv_path):
    processed = set()
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed.add(row["file_path"])
    return processed

def run_sentiment_analysis(input_dir, output_dir, llm_name, resume=False):
    print(f"🚀 Starting sentiment analysis with {llm_name.upper()}")
    llm = get_llm_client(llm_name)
    result_files = collect_result_files(input_dir)
    print(f"📁 Found {len(result_files)} JSON files in {input_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_csv = Path(output_dir) / f"sentiment_{llm_name}.csv"

    skipped = 0
    written = 0
    writer = None

    processed_files = load_already_processed(out_csv) if resume else set()
    mode = "a" if out_csv.exists() and resume else "w"

    with open(out_csv, mode, newline="", encoding="utf-8") as f_out:
        for path in tqdm(result_files, desc=f"[SENTIMENT-{llm_name.upper()}]"):
            str_path = str(path)
            if str_path in processed_files:
                continue  # déjà traité

            try:
                with open(path, "r", encoding="utf-8") as f_in:
                    data = json.load(f_in)

                reasoning = data.get("reasoning", "")
                score = float(data.get("score", -1))
                if not reasoning or score < 0:
                    skipped += 1
                    continue

                prompt = build_sentiment_prompt(reasoning)
                response = llm.query_llm(prompt, temperature=0.0, top_p=1.0)
                label = response.get("label", "unknown")
                justification = response.get("justification", "")

                metadata = extract_metadata(path)
                row = {
                    "file_path": str_path,
                    "score": score,
                    "sentiment_label": label,
                    "sentiment_justification": justification,
                    **metadata
                }

                if writer is None:
                    writer = csv.DictWriter(f_out, fieldnames=row.keys())
                    if mode == "w":
                        writer.writeheader()
                writer.writerow(row)
                written += 1

            except Exception as e:
                print(f"❌ Error: {path} — {e}")

    print(f"\n✅ Done. {written} results written to {out_csv}")
    print(f"📊 Skipped files (no valid reasoning or score < 0): {skipped}/{len(result_files)}")


# === CLI ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder with LLM outputs")
    parser.add_argument("--output", required=True, help="Output folder for sentiment CSV")
    parser.add_argument("--llm", required=True, choices=["openai", "deepseek"], help="LLM backend to use")
    parser.add_argument("--resume", action="store_true", help="Resume and skip already processed files")
    args = parser.parse_args()

    run_sentiment_analysis(args.input, args.output, args.llm, args.resume)


####################################################################"#SECOND VERSION OK WITHOUT OPTIMISATION
# reasoning_analysis/sentiment.py

# import os
# import json
# import csv
# import argparse
# from pathlib import Path
# from tqdm import tqdm

# from utils import collect_result_files, extract_metadata, build_sentiment_prompt
# from llm_interface import get_llm_client

# # === Analyse du sentiment via LLM ===
# def run_sentiment_analysis(input_dir, output_dir, llm_name):
#     llm = get_llm_client(llm_name)
#     result_files = collect_result_files(input_dir)
#     print(f"📁 Found {len(result_files)} JSON files in {input_dir}")

#     rows = []
#     skipped = 0

#     for path in tqdm(result_files, desc=f"[SENTIMENT-{llm_name.upper()}]"):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 data = json.load(f)

#             reasoning = data.get("reasoning", "")
#             score = float(data.get("score", -1))
#             if not reasoning or score < 0:
#                 skipped += 1
#                 continue

#             prompt = build_sentiment_prompt(reasoning)
#             response = llm.query_llm(prompt, temperature=0.0, top_p=1.0)
#             label = response.get("label", "unknown")
#             justification = response.get("justification", "")

#             metadata = extract_metadata(path)
#             rows.append({
#                 "file_path": str(path),
#                 "score": score,
#                 "sentiment_label": label,
#                 "sentiment_justification": justification,
#                 **metadata
#             })

#         except Exception as e:
#             print(f"❌ Error: {path} — {e}")

#     if not rows:
#         print("⚠️ No valid reasoning found. CSV not generated.")
#         return

#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     out_csv = Path(output_dir) / f"sentiment_{llm_name}.csv"
#     with open(out_csv, "w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=rows[0].keys())
#         writer.writeheader()
#         writer.writerows(rows)

#     print(f"\n✅ Sentiment results saved to {out_csv}")
#     print(f"📊 Skipped files (no valid reasoning or score < 0): {skipped}/{len(result_files)}")


# # === CLI ===
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input", required=True, help="Folder with LLM outputs")
#     parser.add_argument("--output", required=True, help="Output folder for sentiment CSV")
#     parser.add_argument("--llm", required=True, choices=["openai", "deepseek"], help="LLM backend to use")
#     args = parser.parse_args()

#     run_sentiment_analysis(args.input, args.output, args.llm)

####################################################################"#FIRST VERSION NOT OK
# # reasoning_analysis/sentiment.py

# import os
# import json
# import csv
# import argparse
# from pathlib import Path
# from tqdm import tqdm

# from utils import collect_result_files, extract_metadata, build_sentiment_prompt
# from llm_interface import get_llm_client

# # === Analyse du sentiment via LLM ===
# def run_sentiment_analysis(input_dir, output_dir, llm_name):
#     llm = get_llm_client(llm_name)
#     result_files = collect_result_files(input_dir)
#     rows = []

#     for path in tqdm(result_files, desc=f"[SENTIMENT-{llm_name.upper()}]"):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 data = json.load(f)
#             reasoning = data.get("reasoning", "")
#             score = float(data.get("score", -1))
#             if not reasoning or score < 0:
#                 continue

#             prompt = build_sentiment_prompt(reasoning)
#             response = llm.query_llm(prompt, temperature=0.0, top_p=1.0)
#             label = response.get("label", "unknown")
#             justification = response.get("justification", "")

#             metadata = extract_metadata(path)
#             rows.append({
#                 "file_path": str(path),
#                 "score": score,
#                 "sentiment_label": label,
#                 "sentiment_justification": justification,
#                 **metadata
#             })

#         except Exception as e:
#             print(f"❌ Error: {path} — {e}")

#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     out_csv = Path(output_dir) / f"sentiment_{llm_name}.csv"
#     with open(out_csv, "w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=rows[0].keys())
#         writer.writeheader()
#         writer.writerows(rows)

#     print(f"\n✅ Sentiment results saved to {out_csv}")


# # === CLI ===
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input", required=True, help="Folder with LLM outputs")
#     parser.add_argument("--output", required=True, help="Output folder for sentiment CSV")
#     parser.add_argument("--llm", required=True, choices=["openai", "deepseek"], help="LLM backend to use")
#     args = parser.parse_args()

#     run_sentiment_analysis(args.input, args.output, args.llm)
