# main.py – Entry point for the readability evaluation pipeline (LOCAL or HPC)

import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm

from prompt_manager.prompt_loader import load_prompt_template
from llm_manager.llm_selector import query_llm_model

def load_dataset(dataset_path: Path) -> list:
    """Load the input dataset from a JSON file."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_response(output_dir: Path, snippet_id: int, iteration: int, response: dict, groundtruth_score: float):
    """Save the LLM's response along with computed readability metrics."""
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

    result = {
        "score": response.get("score", "N/A"),
        "reasoning": response.get("reasoning", "N/A"),
        "groundtruth_score": groundtruth_score,
        "normalized_score": normalized_score,
        "likert_category": likert_category
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Run readability evaluation using an LLM.")
    parser.add_argument("--dataset", required=True, help="Name of the dataset (e.g., Dorn, Buse).")
    parser.add_argument("--language", required=True, help="Programming language (e.g., java, python).")
    parser.add_argument("--code_type", required=True, help="Code type: 'code' or 'test'.")
    parser.add_argument("--llm", required=True, help="Name of the LLM to use.")
    parser.add_argument("--prompt", required=True, help="Prompt identifier.")
    parser.add_argument("--experience", required=True, help="Annotator profile (e.g., junior, senior).")
    parser.add_argument("--temperature", type=float, default=0.5, help="Sampling temperature.")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p nucleus sampling parameter.")
    parser.add_argument("--iterations", type=int, default=5, help="Number of times each snippet is evaluated.")
    parser.add_argument("--input_dir", default="datasets", help="Path to dataset directory.")
    parser.add_argument("--output_dir", default="Results_Outputs", help="Path to output directory.")
    parser.add_argument("--prompt_group", default="templates", help="Prompt group identifier.")

    args = parser.parse_args()

    dataset_file = f"{args.dataset}_{args.language}_{args.code_type.capitalize()}.json"
    dataset_path = Path(args.input_dir) / dataset_file
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    snippets = load_dataset(dataset_path)

    prompt_template = load_prompt_template(
        args.experience,
        args.prompt,
        args.language,
        args.code_type,
        prompt_group=args.prompt_group
    )

    print(f"\nStarting evaluation")
    print(f"Dataset: {args.dataset} | LLM: {args.llm} | Prompt: {args.prompt.upper()} | Experience: {args.experience.upper()}")
    print(f"Top-p: {args.top_p} | Temperature: {args.temperature} | Iterations: {args.iterations}")
    print("-" * 80)

    # Dynamic CURRENT_ITERATION support (used for batch processing)
    current_iteration = int(os.environ.get("CURRENT_ITERATION", "0"))
    if current_iteration > 0:
        iteration_range = [current_iteration]
    else:
        iteration_range = list(range(1, args.iterations + 1))

    for iteration in iteration_range:
        desc = f"[{args.dataset}/{args.language}/{args.code_type}] Iteration {iteration}"
        for snippet in tqdm(snippets, desc=desc):
            snippet_id = snippet["snippet_id"]
            code = snippet["code_snippet"]
            groundtruth = snippet.get("mean_score", -1)

            # Format the prompt with the current snippet
            prompt = prompt_template.replace("SOURCE_CODE", code).replace("TEST_CODE", code)

            output_path = (
                Path(args.output_dir)
                / args.experience.upper()
                / args.dataset
                / args.language
                / args.code_type
                / args.llm.upper()
                / args.prompt.upper()
                / str(args.top_p)
                / str(args.temperature)
                / f"Iteration-{iteration}"
            )
            output_file = output_path / f"snippet_id-{snippet_id}_output-it-{iteration}.json"

            # Skip if output already exists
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
                print(f"Error while processing snippet {snippet_id} (iteration {iteration}): {e}")

    print("\nEvaluation completed.")

if __name__ == "__main__":
    main()

