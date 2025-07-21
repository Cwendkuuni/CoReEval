#!/bin/bash -l
#SBATCH --job-name=mistral-local_run
#SBATCH --output=Logs-Local/Amistral-local_run_%j.out
#SBATCH --error=Logs-Local/Amistral-local_run_%j.err
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28
#SBATCH --gpus-per-task=4
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=START,END,FAIL
#SBATCH --mail-user=

print_error_and_exit() { echo "***ERROR*** $*"; exit 1; }

# === Modules ===
module purge || print_error_and_exit "module purge failed"
module load lang/Python || print_error_and_exit "Python module not loaded"

# === Env virtuel ===
ENV_DIR="${HOME}/environments/llm_hpc_env"
if [ ! -d "$ENV_DIR" ]; then
    python3 -m venv "$ENV_DIR" || print_error_and_exit "venv creation failed"
    source "$ENV_DIR/bin/activate"
    pip install --upgrade pip
    echo "[📦] Installing dependencies from requirements.txt one by one"
    while IFS= read -r line || [[ -n "$line" ]]; do
        pip install "$line" || { echo "❌ Failed to install $line" >&2; exit 1; }
    done < requirements.txt
else
    source "$ENV_DIR/bin/activate"
fi

# === Paramètres ===
DATASETS_DIR="datasets"
OUTPUT_DIR="Results_Outputs"
LLM="mistral-local"
PROMPTS=("zsl" "fsl" "cot" "tot")
EXPERIENCES=("junior" "senior")
TOP_P_VALUES=(0.5 0.75 1.0)
TEMPERATURE_VALUES=(0.1 0.5 1.0)
#ITERATIONS=5

ITERATIONS=1

mkdir -p Logs-Local

# === Script principal ===
for dataset_path in ${DATASETS_DIR}/*.json; do
    filename=$(basename "$dataset_path")
    IFS='_' read -r dataset language code_type_ext <<< "$filename"
    code_type="${code_type_ext%.*}"
    dataset="${dataset}"
    language="${language,,}"
    code_type="${code_type,,}"

    for prompt in "${PROMPTS[@]}"; do
        for exp in "${EXPERIENCES[@]}"; do
            for temp in "${TEMPERATURE_VALUES[@]}"; do
                for topp in "${TOP_P_VALUES[@]}"; do
                    for it in $(seq 1 $ITERATIONS); do

                        output_dir_iter="${OUTPUT_DIR}/${exp^^}/${dataset}/${language}/${code_type}/${LLM^^}/${prompt^^}/${topp}/${temp}/Iteration-${it}"
                        file_count=$(find "$output_dir_iter" -type f -name "snippet_id-*"_output-it-"${it}.json" 2>/dev/null | wc -l)

                        # Si tous les snippets sont déjà traités
                        total_snippets=$(jq length "${dataset_path}")
                        if [ "$file_count" -ge "$total_snippets" ]; then
                            echo "[✔️] Iteration $it already has $file_count outputs → skipping."
                            continue
                        fi

                        echo "[🚀] Running: $dataset $language $code_type $prompt $exp temp=$temp top_p=$topp it=$it"
                        LOGFILE="Logs-Local/${LLM}_${dataset}_${language}_${code_type}_${prompt}_${exp}_p${topp}_t${temp}_it${it}.log"
                        # LOGFILE="/mnt/lscratch/wouedraogo/Logs-API/Logs-Local-1/${LLM}_${dataset}_${language}_${code_type}_${prompt}_${exp}_p${topp}_t${temp}_it${it}.log"


                        CURRENT_ITERATION=$it python3 main.py \
                            --dataset "$dataset" \
                            --language "$language" \
                            --code_type "$code_type" \
                            --llm "$LLM" \
                            --prompt "$prompt" \
                            --experience "$exp" \
                            --temperature "$temp" \
                            --top_p "$topp" \
                            --iterations "$ITERATIONS" \
                            --input_dir "$DATASETS_DIR" \
                            --output_dir "$OUTPUT_DIR" \
#                            >> "$LOGFILE" 2>&1
                    done
                done
            done
        done
    done
done

echo "✅ mistral-local run completed."















