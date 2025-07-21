# main.py - Entry point for the readability evaluation pipeline
# main.py - Entry point for the readability evaluation pipeline
import argparse
import json
from pathlib import Path
from tqdm import tqdm

from prompt_manager.prompt_loader import load_prompt_template
from llm_manager.llm_selector import query_llm_model

# ==== Utility Functions ====

def load_dataset(dataset_path: Path) -> list:
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_response(output_dir: Path, snippet_id: int, iteration: int, response: dict, groundtruth_score: float):
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"snippet_id-{snippet_id}_output-it-{iteration}.json"

    try:
        score_float = float(response.get("score", -1))
    except Exception:
        score_float = -1.0

    if 0 <= score_float <= 20:
        normalized_score = round((score_float / 20) * 4 + 1, 2)
        if normalized_score < 2.5:
            likert_category = "unreadable"
        elif normalized_score < 3.5:
            likert_category = "neutral"
        else:
            likert_category = "readable"
    else:
        normalized_score = "N/A"
        likert_category = "invalid"

    data = {
        "score": response.get("score", "N/A"),
        "reasoning": response.get("reasoning", "N/A"),
        "groundtruth_score": groundtruth_score,
        "normalized_score": normalized_score,
        "likert_category": likert_category
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

# ==== Main Execution ====

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)          # e.g., Buse
    parser.add_argument("--language", required=True)         # e.g., java
    parser.add_argument("--code_type", required=True)        # e.g., Code or Test
    parser.add_argument("--llm", required=True)              # e.g., gpt-4o
    parser.add_argument("--prompt", required=True)           # e.g., zsl, fsl, cot, tot
    parser.add_argument("--experience", required=True)       # junior or senior
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--input_dir", default="datasets")
    parser.add_argument("--output_dir", default="Results_Outputs")
    parser.add_argument("--prompt_group", default="templates")  # ✅ Ajout du groupe de prompts

    args = parser.parse_args()

    dataset_file = f"{args.dataset}_{args.language}_{args.code_type.capitalize()}.json"
    dataset_path = Path(args.input_dir) / dataset_file
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

    snippets = load_dataset(dataset_path)

    # ✅ Support du groupe de templates
    prompt_template = load_prompt_template(
        args.experience, args.prompt, args.language, args.code_type, prompt_group=args.prompt_group
    )

    print(f"\n>>> Starting Evaluation")
    print(f"Dataset: {args.dataset} | Language: {args.language} | Code Type: {args.code_type}")
    print(f"LLM: {args.llm} | Prompt: {args.prompt.upper()} | Experience: {args.experience.upper()}")
    print(f"Prompt Group: {args.prompt_group}")
    print(f"Temperature: {args.temperature} | Top-p: {args.top_p} | Iterations: {args.iterations}")
    print("-" * 80)

    for iteration in range(1, args.iterations + 1):
        desc = f"[{args.dataset}/{args.language}/{args.code_type}] Iteration {iteration}"
        for snippet in tqdm(snippets, desc=desc):
            snippet_id = snippet["snippet_id"]
            code = snippet["code_snippet"]
            groundtruth = snippet.get("mean_score", -1)

            prompt = prompt_template.replace("SOURCE_CODE", code).replace("TEST_CODE", code)

            # Without run all script 
            #output_path = Path(args.output_dir) / args.prompt_group / args.experience.upper() / args.dataset / args.language / args.code_type / args.llm.upper() / args.prompt.upper() / str(args.top_p) / str(args.temperature) / f"Iteration-{iteration}"

            # With run all script 
            output_path = Path(args.output_dir) / args.experience.upper() / args.dataset / args.language / args.code_type / args.llm.upper() / args.prompt.upper() / str(args.top_p) / str(args.temperature) / f"Iteration-{iteration}"
            

            output_file = output_path / f"snippet_id-{snippet_id}_output-it-{iteration}.json"

            if output_file.exists():
                continue

            try:
                response = query_llm_model(
                    model=args.llm,
                    prompt=prompt,
                    temperature=args.temperature,
                    top_p=args.top_p
                )
                save_response(output_path, snippet_id, iteration, response, groundtruth)
            except Exception as e:
                print(f"Error with snippet_id {snippet_id} (iteration {iteration}): {e}")

    print("\n✅ All evaluations completed.")

if __name__ == "__main__":
    main()






##########################GOOD GOOD BEFORE TEMPLATE 2 ADDING
# # main.py - Entry point for the readability evaluation pipeline
# import argparse
# import json
# from pathlib import Path
# from tqdm import tqdm

# from prompt_manager.prompt_loader import load_prompt_template
# from llm_manager.llm_selector import query_llm_model

# # ==== Utility Functions ====

# def load_dataset(dataset_path: Path) -> list:
#     with open(dataset_path, "r", encoding="utf-8") as f:
#         return json.load(f)

# def save_response(output_dir: Path, snippet_id: int, iteration: int, response: dict, groundtruth_score: float):
#     output_dir.mkdir(parents=True, exist_ok=True)
#     output_path = output_dir / f"snippet_id-{snippet_id}_output-it-{iteration}.json"

#     try:
#         score_float = float(response.get("score", -1))
#     except Exception:
#         score_float = -1.0

#     if 0 <= score_float <= 20:
#         normalized_score = round((score_float / 20) * 4 + 1, 2)
#         if normalized_score < 2.5:
#             likert_category = "unreadable"
#         elif normalized_score < 3.5:
#             likert_category = "neutral"
#         else:
#             likert_category = "readable"
#     else:
#         normalized_score = "N/A"
#         likert_category = "invalid"

#     data = {
#         "score": response.get("score", "N/A"),
#         "reasoning": response.get("reasoning", "N/A"),
#         "groundtruth_score": groundtruth_score,
#         "normalized_score": normalized_score,
#         "likert_category": likert_category
#     }

#     with open(output_path, "w", encoding="utf-8") as f:
#         json.dump(data, f, indent=2)

# # ==== Main Execution ====

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--dataset", required=True)          # e.g., Buse
#     parser.add_argument("--language", required=True)         # e.g., java
#     parser.add_argument("--code_type", required=True)        # e.g., Code or Test
#     parser.add_argument("--llm", required=True)              # e.g., gpt-4o
#     parser.add_argument("--prompt", required=True)           # e.g., zsl, fsl, cot, tot
#     parser.add_argument("--experience", required=True)       # junior or senior
#     parser.add_argument("--temperature", type=float, default=0.5)
#     parser.add_argument("--top_p", type=float, default=0.9)
#     parser.add_argument("--iterations", type=int, default=5)
#     parser.add_argument("--input_dir", default="datasets")
#     parser.add_argument("--output_dir", default="Results_Outputs")

#     args = parser.parse_args()

#     #dataset_file = f"{args.dataset}_{args.language}_{args.code_type}.json"
#     dataset_file = f"{args.dataset}_{args.language}_{args.code_type.capitalize()}.json"
#     dataset_path = Path(args.input_dir) / dataset_file
#     if not dataset_path.exists():
#         raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

#     snippets = load_dataset(dataset_path)
#     prompt_template = load_prompt_template(args.experience, args.prompt, args.language, args.code_type)

#     print(f"\n>>> Starting Evaluation")
#     print(f"Dataset: {args.dataset} | Language: {args.language} | Code Type: {args.code_type}")
#     print(f"LLM: {args.llm} | Prompt: {args.prompt.upper()} | Experience: {args.experience.upper()}")
#     print(f"Temperature: {args.temperature} | Top-p: {args.top_p} | Iterations: {args.iterations}")
#     print("-" * 80)

#     for iteration in range(1, args.iterations + 1):
#         desc = f"[{args.dataset}/{args.language}/{args.code_type}] Iteration {iteration}"
#         for snippet in tqdm(snippets, desc=desc):
#             snippet_id = snippet["snippet_id"]
#             code = snippet["code_snippet"]
#             groundtruth = snippet.get("mean_score", -1)

#             prompt = prompt_template.replace("SOURCE_CODE", code).replace("TEST_CODE", code)

#             output_path = Path(args.output_dir) / args.experience.upper() / args.dataset / args.language / args.code_type / args.llm.upper() / args.prompt.upper() / str(args.top_p) / str(args.temperature) / f"Iteration-{iteration}"
#             output_file = output_path / f"snippet_id-{snippet_id}_output-it-{iteration}.json"

#             # ✅ Skip if already evaluated
#             if output_file.exists():
#                 continue

#             try:
#                 response = query_llm_model(
#                     model=args.llm,
#                     prompt=prompt,
#                     temperature=args.temperature,
#                     top_p=args.top_p
#                 )
#                 save_response(output_path, snippet_id, iteration, response, groundtruth)
#             except Exception as e:
#                 print(f"Error with snippet_id {snippet_id} (iteration {iteration}): {e}")

#     print("\n✅ All evaluations completed.")

# if __name__ == "__main__":
#     main()





# ######################GOOOD PROPRE SANS VERIFICATION ET SKIPPING
# import argparse
# import json
# import os
# from pathlib import Path
# from tqdm import tqdm

# from prompt_manager.prompt_loader import load_prompt_template
# from llm_manager.llm_selector import query_llm_model

# # ==== Utility Functions ====

# def load_dataset(dataset_path: Path) -> list:
#     with open(dataset_path, "r", encoding="utf-8") as f:
#         return json.load(f)

# def save_response(output_dir: Path, snippet_id: int, iteration: int, response: dict, groundtruth_score: float):
#     output_dir.mkdir(parents=True, exist_ok=True)
#     output_path = output_dir / f"snippet_id-{snippet_id}_output-it-{iteration}.json"

#     # Raw score (0–20) → float
#     try:
#         score_float = float(response.get("score", -1))
#     except Exception:
#         score_float = -1.0

#     # Normalisation vers Likert 1–5
#     if 0 <= score_float <= 20:
#         normalized_score = round((score_float / 20) * 4 + 1, 2)  # 1.00 à 5.00
#         if normalized_score < 2.5:
#             likert_category = "unreadable"
#         elif normalized_score < 3.5:
#             likert_category = "neutral"
#         else:
#             likert_category = "readable"
#     else:
#         normalized_score = "N/A"
#         likert_category = "invalid"

#     data = {
#         "score": response.get("score", "N/A"),
#         "reasoning": response.get("reasoning", "N/A"),
#         "groundtruth_score": groundtruth_score,
#         "normalized_score": normalized_score,
#         "likert_category": likert_category
#     }

#     with open(output_path, "w", encoding="utf-8") as f:
#         json.dump(data, f, indent=2)


# # ==== Main Execution ====

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--dataset", required=True)          # e.g., Buse
#     parser.add_argument("--language", required=True)         # e.g., java
#     parser.add_argument("--code_type", required=True)        # e.g., Code or Test
#     parser.add_argument("--llm", required=True)              # e.g., gpt-4o
#     parser.add_argument("--prompt", required=True)           # e.g., zsl, fsl, cot, tot
#     parser.add_argument("--experience", required=True)       # junior or senior
#     parser.add_argument("--temperature", type=float, default=0.5)
#     parser.add_argument("--top_p", type=float, default=0.9)
#     parser.add_argument("--iterations", type=int, default=5)
#     parser.add_argument("--input_dir", default="datasets")
#     parser.add_argument("--output_dir", default="Results_Outputs")

#     args = parser.parse_args()

#     dataset_file = f"{args.dataset}_{args.language}_{args.code_type}.json"
#     dataset_path = Path(args.input_dir) / dataset_file

#     if not dataset_path.exists():
#         raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

#     snippets = load_dataset(dataset_path)
#     prompt_template = load_prompt_template(args.experience, args.prompt, args.language, args.code_type)

#     print(f"\n>>> Starting Evaluation")
#     print(f"Dataset: {args.dataset} | Language: {args.language} | Code Type: {args.code_type}")
#     print(f"LLM: {args.llm} | Prompt: {args.prompt.upper()} | Experience: {args.experience.upper()}")
#     print(f"Temperature: {args.temperature} | Top-p: {args.top_p} | Iterations: {args.iterations}")
#     print("-" * 80)

#     for iteration in range(1, args.iterations + 1):
#         desc = f"[{args.dataset}/{args.language}/{args.code_type}] Iteration {iteration}"
#         for snippet in tqdm(snippets, desc=desc):
#             snippet_id = snippet["snippet_id"]
#             code = snippet["code_snippet"]
#             groundtruth = snippet.get("mean_score", -1)

#             prompt = prompt_template.replace("SOURCE_CODE", code).replace("TEST_CODE", code)

#             try:
#                 response = query_llm_model(
#                     model=args.llm,
#                     prompt=prompt,
#                     temperature=args.temperature,
#                     top_p=args.top_p
#                 )
#                 output_path = Path(args.output_dir) / args.experience.upper() / args.dataset / args.language / args.code_type / args.llm.upper() / args.prompt.upper() / str(args.top_p) / str(args.temperature) / f"Iteration-{iteration}"
#                 save_response(output_path, snippet_id, iteration, response, groundtruth)
#             except Exception as e:
#                 print(f"Error with snippet_id {snippet_id} (iteration {iteration}): {e}")

#     print("\n✅ All evaluations completed.")

# if __name__ == "__main__":
#     main()

