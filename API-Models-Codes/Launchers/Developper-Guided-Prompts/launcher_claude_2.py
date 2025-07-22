# launcher_claude_2_clean.py – Automated evaluation launcher for CLAUDE (prompt group: templates-2)

import os
import json
import subprocess
from pathlib import Path
from itertools import product

# === Paramètres globaux ===
DATASETS_DIR = "datasets"
PROMPT_GROUP = "templates-2"
#OUTPUT_DIR = f"Results_Outputs/{PROMPT_GROUP}"
OUTPUT_DIR = Path("Results_Outputs") / PROMPT_GROUP
LOGS_DIR = f"Logs-API/{PROMPT_GROUP}"
LLM = "claude"

PROMPTS = ["zsl", "fsl", "cot", "tot"]
EXPERIENCES = ["junior", "senior"]
TOP_P_VALUES = [0.5, 0.75, 1.0]
TEMPERATURE_VALUES = [0.1, 0.5, 1.0]
ITERATIONS = 5

os.makedirs(LOGS_DIR, exist_ok=True)

# === Fonctions auxiliaires ===

def get_metadata(filename):
    parts = filename.stem.split("_")
    return parts[0], parts[1].lower(), parts[2].lower()

def get_expected_count(dataset, language, code_type):
    dataset_file = Path(DATASETS_DIR) / f"{dataset}_{language}_{code_type.capitalize()}.json"
    with open(dataset_file, "r", encoding="utf-8") as f:
        return len(json.load(f))

def build_output_dir(dataset, language, code_type, prompt, experience, top_p, temperature, iteration):
    return Path(OUTPUT_DIR) / experience.upper() / dataset / language / code_type / LLM.upper() / prompt.upper() / str(top_p) / str(temperature) / f"Iteration-{iteration}"

def build_command(dataset, language, code_type, prompt, experience, temperature, top_p, iteration):
    return f"""CURRENT_ITERATION={iteration} python3 main.py \
  --dataset {dataset} \
  --language {language} \
  --code_type {code_type} \
  --llm {LLM} \
  --prompt {prompt} \
  --experience {experience} \
  --temperature {temperature} \
  --top_p {top_p} \
  --iterations {ITERATIONS} \
  --input_dir {DATASETS_DIR} \
  --output_dir {OUTPUT_DIR} \
  --prompt_group {PROMPT_GROUP}"""

def build_logfile(dataset, language, code_type, prompt, experience, top_p, temperature, iteration):
    return os.path.join(LOGS_DIR, f"{LLM}_{dataset}_{language}_{code_type}_{prompt}_{experience}_p{top_p}_t{temperature}_it{iteration}.log")

# === Script principal ===
def main():
    json_files = list(Path(DATASETS_DIR).glob("*.json"))
    total_runs = 0

    for file in json_files:
        dataset, language, code_type = get_metadata(file)
        expected_count = get_expected_count(dataset, language, code_type)

        for prompt, experience, top_p, temperature in product(PROMPTS, EXPERIENCES, TOP_P_VALUES, TEMPERATURE_VALUES):
            for iteration in range(1, ITERATIONS + 1):
                output_dir = build_output_dir(dataset, language, code_type, prompt, experience, top_p, temperature, iteration)
                json_files = list(output_dir.glob(f"snippet_id-*output-it-{iteration}.json"))

                if len(json_files) >= expected_count:
                    #print(f"[[SKIPPED]] Skipping {dataset}/{prompt}/{experience} Iteration {iteration} → already {len(json_files)} files")
                    print(f"[[SKIPPED]] Skipping: {LLM} | {dataset} | {language} | {code_type} | {prompt} | {experience} | top_p={top_p} | temp={temperature} | it={iteration} → already {len(json_files)} files")
                    continue

                log_file = build_logfile(dataset, language, code_type, prompt, experience, top_p, temperature, iteration)
                cmd = build_command(dataset, language, code_type, prompt, experience, temperature, top_p, iteration)

                print(f"[[LAUNCH]] {LLM} | {dataset} | {language} | {code_type} | {prompt} | {experience} | top_p={top_p} | temp={temperature} | it={iteration}")
                with open(log_file, "w") as logf:
                    result = subprocess.run(cmd, shell=True, stdout=logf, stderr=logf)
                    if result.returncode != 0:
                        print(f"[ERROR] Error: see {log_file}")
                    else:
                        print(f"[DONE] Completed: {log_file}")

                total_runs += 1

    print(f"\n[SUMMARY] All evaluations completed → {total_runs} total runs.")

if __name__ == "__main__":
    main()
