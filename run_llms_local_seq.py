# run_llms_local_seq.py — Lancer les LLMs locaux séquentiellement par configuration

import os
import subprocess
from pathlib import Path
from itertools import product

# === Paramètres ===
DATASETS_DIR = "datasets"
OUTPUT_BASE = "Results_Outputs"
LOGS_BASE = "Logs-Local"
TEMPLATE_GROUP = "templates"  # à changer si besoin (ex: "templates")

LLMS = [
    "deepseek-local", "llama3-local", "mistral-local", "qwen-local",
    "phi-local", "gemma-local", "falcon-local"
]
PROMPTS = ["zsl", "fsl", "cot", "tot"]
EXPERIENCES = ["junior", "senior"]
TOP_P_VALUES = [0.5, 0.75, 1.0]
TEMPERATURE_VALUES = [0.1, 0.5, 1.0]
ITERATIONS = 5

# === Dossiers ===
LOGS_DIR = os.path.join(LOGS_BASE, TEMPLATE_GROUP)
OUTPUT_DIR = os.path.join(OUTPUT_BASE, TEMPLATE_GROUP)
os.makedirs(LOGS_DIR, exist_ok=True)

def get_metadata(filename):
    parts = filename.stem.split("_")
    return parts[0], parts[1].lower(), parts[2].lower()

def build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration):
    return Path(OUTPUT_DIR) / experience.upper() / dataset / language / code_type / llm.upper() / prompt.upper() / str(top_p) / str(temperature) / f"Iteration-{iteration}" / f"snippet_id-0_output-it-{iteration}.json"

def build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p):
    return f"""python3 main.py \
  --dataset {dataset} \
  --language {language} \
  --code_type {code_type} \
  --llm {llm} \
  --prompt {prompt} \
  --experience {experience} \
  --temperature {temperature} \
  --top_p {top_p} \
  --iterations 1 \
  --input_dir {DATASETS_DIR} \
  --output_dir {OUTPUT_DIR} \
  --prompt_group {TEMPLATE_GROUP}"""

def build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration):
    return os.path.join(LOGS_DIR, f"{llm}_{dataset}_{language}_{code_type}_{prompt}_{experience}_p{top_p}_t{temperature}_it{iteration}.log")

# === Script principal ===
def main():
    json_files = list(Path(DATASETS_DIR).glob("*.json"))
    total_runs = 0

    for file in json_files:
        dataset, language, code_type = get_metadata(file)

        for prompt, experience, top_p, temperature, iteration in product(
            PROMPTS, EXPERIENCES, TOP_P_VALUES, TEMPERATURE_VALUES, range(1, ITERATIONS + 1)
        ):
            for llm in LLMS:
                output_path = build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration)
                if output_path.exists():
                    continue

                log_file = build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration)
                cmd = build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p)

                print(f"[\u23f3] {llm} | {dataset} | {language} | {code_type} | {prompt} | {experience} | top_p={top_p} | temperature={temperature} | it={iteration}")

                with open(log_file, "w") as logf:
                    result = subprocess.run(cmd, shell=True, stdout=logf, stderr=logf)
                    if result.returncode != 0:
                        print(f"❌ Échec pour {llm} — voir {log_file}")
                    else:
                        print(f"✅ Terminé : {llm} (itération {iteration})")

                total_runs += 1

    print(f"\n🎉 Exécution terminée pour {total_runs} runs.")

if __name__ == "__main__":
    main()




# # ##########################GOOD GOOD BEFORE TEMPLATE 2 ADDING
# # run_llms_local_seq.py — Lancer les LLMs locaux séquentiellement par configuration

# import os
# import subprocess
# from pathlib import Path
# from itertools import product

# # === Paramètres ===
# DATASETS_DIR = "datasets"
# OUTPUT_DIR = "Results_Outputs"
# LOGS_DIR = "Logs-Local"
# LLMS = ["deepseek-local", "llama3-local", "mistral-local", "qwen-local", "phi-local", "gemma-local", "falcon-local"]
# PROMPTS = ["zsl", "fsl", "cot", "tot"]
# EXPERIENCES = ["junior", "senior"]
# TOP_P_VALUES = [0.5, 0.75, 1.0]
# TEMPERATURE_VALUES = [0.1, 0.5, 1.0]
# ITERATIONS = 5  # Nombre d’itérations par configuration



# # === Préparation ===
# os.makedirs(LOGS_DIR, exist_ok=True)

# def get_metadata(filename):
#     parts = filename.stem.split("_")
#     return parts[0], parts[1].lower(), parts[2].lower()

# def build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration):
#     return Path(OUTPUT_DIR) / experience.upper() / dataset / language / code_type / llm.upper() / prompt.upper() / str(top_p) / str(temperature) / f"Iteration-{iteration}" / f"snippet_id-0_output-it-{iteration}.json"

# def build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p):
#     return f"""python3 main.py \
#   --dataset {dataset} \
#   --language {language} \
#   --code_type {code_type} \
#   --llm {llm} \
#   --prompt {prompt} \
#   --experience {experience} \
#   --temperature {temperature} \
#   --top_p {top_p} \
#   --iterations 1 \
#   --input_dir {DATASETS_DIR} \
#   --output_dir {OUTPUT_DIR}"""

# def build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration):
#     return os.path.join(LOGS_DIR, f"{llm}_{dataset}_{language}_{code_type}_{prompt}_{experience}_p{top_p}_t{temperature}_it{iteration}.log")

# # === Script principal ===
# def main():
#     json_files = list(Path(DATASETS_DIR).glob("*.json"))
#     total_runs = 0

#     for file in json_files:
#         dataset, language, code_type = get_metadata(file)

#         for prompt, experience, top_p, temperature, iteration in product(
#             PROMPTS, EXPERIENCES, TOP_P_VALUES, TEMPERATURE_VALUES, range(1, ITERATIONS + 1)
#         ):
#             for llm in LLMS:
#                 output_path = build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration)
#                 if output_path.exists():
#                     continue

#                 log_file = build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration)
#                 cmd = build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p)

#                 print(f"[⏳] {llm} | {dataset} | {language} | {code_type} | {prompt} | {experience} | top_p={top_p} | temperature={temperature} | it={iteration}")

#                 with open(log_file, "w") as logf:
#                     result = subprocess.run(cmd, shell=True, stdout=logf, stderr=logf)
#                     if result.returncode != 0:
#                         print(f"❌ Échec pour {llm} — voir {log_file}")
#                     else:
#                         print(f"✅ Terminé : {llm} (itération {iteration})")

#                 total_runs += 1

#     print(f"\n🎉 Exécution terminée pour {total_runs} runs.")

# if __name__ == "__main__":
#     main()
