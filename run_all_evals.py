# run_all_evals.py - Lancer les LLMs API avec prise en compte de prompt_group
import os
import subprocess
from pathlib import Path
from itertools import product
from tqdm import tqdm

# === Paramètres ===
DATASETS_DIR = "datasets"
PROMPT_GROUP = "templates"  # <--- Modifier ici pour changer le groupe
OUTPUT_DIR = f"Results_Outputs/{PROMPT_GROUP}"
LOGS_DIR = f"Logs-API/{PROMPT_GROUP}"

LLMS = ["gpt-4o", "mistral", "claude", "gemini", "deepseek", "llama"]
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

def build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration):
    return Path(OUTPUT_DIR) / experience.upper() / dataset / language / code_type / llm.upper() / prompt.upper() / str(top_p) / str(temperature) / f"Iteration-{iteration}" / f"snippet_id-0_output-it-{iteration}.json"

def build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p, iteration):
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
  --prompt_group {PROMPT_GROUP}"""

def build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration):
    return os.path.join(LOGS_DIR, f"{llm}_{dataset}_{language}_{code_type}_{prompt}_{experience}_p{top_p}_t{temperature}_it{iteration}.log")

# === Lancement principal ===
def main():
    json_files = list(Path(DATASETS_DIR).glob("*.json"))
    total_tasks = 0

    for file in json_files:
        dataset, language, code_type = get_metadata(file)

        for prompt, experience, top_p, temperature, iteration in product(
            PROMPTS, EXPERIENCES, TOP_P_VALUES, TEMPERATURE_VALUES, range(1, ITERATIONS + 1)
        ):
            processes = []

            for llm in LLMS:
                output_path = build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration)
                if output_path.exists():
                    continue

                log_file = build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration)
                cmd = build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p, iteration)

                logf = open(log_file, "w")
                p = subprocess.Popen(cmd, shell=True, stdout=logf, stderr=logf)
                processes.append((p, logf))
                print(f"[+] {llm} | {dataset} | {language} | {code_type} | {prompt} | {experience} | top_p={top_p} | temperature={temperature} | it={iteration}")

            for p, logf in processes:
                p.wait()
                logf.close()
                if p.returncode != 0:
                    print(f"\u274c Erreur dans l'un des modèles, voir le log.")

            total_tasks += 1

    print(f"\n✅ Évaluations terminées pour {total_tasks} combinaisons.")

if __name__ == "__main__":
    main()








# ##########################GOOD GOOD BEFORE TEMPLATE 2 ADDING
# # run_all_evals.py - Lancer les 5 LLMs en parallèle pour chaque configuration
# import os
# import subprocess
# from pathlib import Path
# from itertools import product
# from tqdm import tqdm

# # Constantes
# DATASETS_DIR = "datasets"
# OUTPUT_DIR = "Results_Outputs"
# LOGS_DIR = "Logs-API"
# LLMS = ["gpt-4o", "mistral", "claude", "gemini", "deepseek", "llama"]
# PROMPTS = ["zsl", "fsl", "cot", "tot"]
# EXPERIENCES = ["junior", "senior"]
# TOP_P_VALUES = [0.5, 0.75, 1.0]
# TEMPERATURE_VALUES = [0.1, 0.5, 1.0]
# ITERATIONS = 5

# # Créer le dossier logs s’il n’existe pas
# os.makedirs(LOGS_DIR, exist_ok=True)

# # Fonction utilitaire
# def get_metadata(filename):
#     parts = filename.stem.split("_")
#     return parts[0], parts[1].lower(), parts[2].lower()

# def build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration):
#     return Path(OUTPUT_DIR) / experience.upper() / dataset / language / code_type / llm.upper() / prompt.upper() / str(top_p) / str(temperature) / f"Iteration-{iteration}" / f"snippet_id-0_output-it-{iteration}.json"

# def build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p, iteration):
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

# # Script principal
# def main():
#     json_files = list(Path(DATASETS_DIR).glob("*.json"))
#     total_tasks = 0

#     for file in json_files:
#         dataset, language, code_type = get_metadata(file)

#         for prompt, experience, top_p, temperature, iteration in product(
#             PROMPTS, EXPERIENCES, TOP_P_VALUES, TEMPERATURE_VALUES, range(1, ITERATIONS + 1)
#         ):
#             processes = []

#             for llm in LLMS:
#                 output_path = build_output_path(dataset, language, code_type, llm, prompt, experience, top_p, temperature, iteration)
#                 if output_path.exists():
#                     continue

#                 log_file = build_logfile(llm, dataset, language, code_type, prompt, experience, top_p, temperature, iteration)
#                 cmd = build_command(llm, dataset, language, code_type, prompt, experience, temperature, top_p, iteration)

#                 logf = open(log_file, "w")
#                 p = subprocess.Popen(cmd, shell=True, stdout=logf, stderr=logf)
#                 processes.append((p, logf))
#                 print(f"[+] {llm} | {dataset} | {language} | {code_type} | {prompt} | {experience} | top_p={top_p} | temperature={temperature} | it={iteration}")

#             # Attente de tous les modèles pour cette config
#             for p, logf in processes:
#                 p.wait()
#                 logf.close()
#                 if p.returncode != 0:
#                     print(f"❌ Erreur dans l’un des modèles, voir le log.")

#             total_tasks += 1

#     print(f"\n✅ Évaluations terminées pour {total_tasks} combinaisons.")

# if __name__ == "__main__":
#     main()

