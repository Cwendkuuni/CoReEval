# launcher_gemini_clean.py – Automated evaluation launcher for GEMINI (prompt group: templates)

import os
import subprocess
import json
from pathlib import Path
from itertools import product

# === Paramètres globaux ===
DATASETS_DIR = "datasets"
OUTPUT_DIR = "Results_Outputs"
LOGS_DIR = "logs"
LLM = "gemini"
PROMPTS = ["zsl", "fsl", "cot", "tot"]
EXPERIENCES = ["junior", "senior"]
TOP_P_VALUES = [0.5, 0.75, 1.0]
TEMPERATURE_VALUES = [0.1, 0.5, 1.0]
ITERATIONS = 5

# === Préparation ===
os.makedirs(LOGS_DIR, exist_ok=True)

def get_metadata(filename):
    parts = filename.stem.split("_")
    return parts[0], parts[1].lower(), parts[2].lower()

def get_total_snippets(dataset_path):
    with open(dataset_path, "r", encoding="utf-8") as f:
        return len(json.load(f))

def build_output_dir(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration):
    return Path(OUTPUT_DIR) / experience.upper() / dataset / language / code_type / llm.upper() / prompt.upper() / str(top_p) / str(temperature) / f"Iteration-{iteration}"

def build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p, iteration):
    return f"""CURRENT_ITERATION={iteration} python3 main.py \
  --dataset {dataset} \
  --language {language} \
  --code_type {code_type} \
  --llm {llm} \
  --prompt {prompt} \
  --experience {experience} \
  --temperature {temperature} \
  --top_p {top_p} \
  --iterations {ITERATIONS} \
  --input_dir {DATASETS_DIR} \
  --output_dir {OUTPUT_DIR}"""

def build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration):
    return os.path.join(LOGS_DIR, f"{llm}_{dataset}_{language}_{code_type}_{prompt}_{experience}_p{top_p}_t{temperature}_it{iteration}.log")

# === Script principal ===
def main():
    json_files = list(Path(DATASETS_DIR).glob("*.json"))
    total_runs = 0

    for file in json_files:
        dataset, language, code_type = get_metadata(file)
        dataset_path = Path(DATASETS_DIR) / file.name
        expected_snippets = get_total_snippets(dataset_path)

        for prompt, experience, top_p, temperature in product(PROMPTS, EXPERIENCES, TOP_P_VALUES, TEMPERATURE_VALUES):
            for iteration in range(1, ITERATIONS + 1):
                output_dir = build_output_dir(dataset, language, code_type, LLM, prompt, experience, top_p, temperature, iteration)
                existing_files = list(output_dir.glob(f"snippet_id-*_output-it-{iteration}.json"))

                if len(existing_files) >= expected_snippets:
                    print(f"[[SKIPPED]] Skipping {dataset}/{prompt}/{experience} Iteration {iteration} → {len(existing_files)} files found")
                    continue

                log_file = build_logfile(LLM, dataset, language, code_type, prompt, experience, top_p, temperature, iteration)
                cmd = build_command(LLM, dataset, language, code_type, prompt, experience, temperature, top_p, iteration)

                print(f"[[LAUNCH]] {LLM} | {dataset} | {language} | {code_type} | {prompt} | {experience} | top_p={top_p} | temp={temperature} | it={iteration}")
                with open(log_file, "w") as logf:
                    result = subprocess.run(cmd, shell=True, stdout=logf, stderr=logf)
                    if result.returncode != 0:
                        print(f"[ERROR] Error: see {log_file}")
                    else:
                        print(f"[DONE] Completed: {log_file}")

                total_runs += 1

    print(f"\n[SUMMARY] Done! Total runs completed: {total_runs}")

if __name__ == "__main__":
    main()
