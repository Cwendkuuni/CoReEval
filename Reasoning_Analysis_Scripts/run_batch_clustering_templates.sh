#!/bin/bash
set -e

ROOT_DIR="Results_Outputs/templates"
SCRIPT_PATH="clustering_llm.py"
OUTPUT_DIR="clustering_results"
LLM_BACKEND="openai"  # or "deepseek"
ITERATIONS=("Iteration-1" "Iteration-2" "Iteration-3")
EXCLUDED_MODELS=("GEMINI" "LLAMA" "LLAMA3-LOCAL")

echo "=== LLM-Based Clustering (templates group) ==="

for profile in JUNIOR SENIOR; do
  for dataset in Buse Dorn Scalabrino; do
    DATASET_PATH="$ROOT_DIR/$profile/$dataset"
    [ -d "$DATASET_PATH" ] || continue

    for language in "$DATASET_PATH"/*; do
      [ -d "$language" ] || continue
      for code_type in "$language"/*; do
        [ -d "$code_type" ] || continue
        for model_dir in "$code_type"/*; do
          model=$(basename "$model_dir")
          if [[ " ${EXCLUDED_MODELS[@]} " =~ " ${model} " ]]; then
            echo "Skipping excluded model: $model"
            continue
          fi

          for prompt in "$model_dir"/*; do
            for top_p in "$prompt"/*; do
              for temperature in "$top_p"/*; do
                for iteration in "${ITERATIONS[@]}"; do
                  INPUT_PATH="$temperature/$iteration"
                  if [ -d "$INPUT_PATH" ] && compgen -G "$INPUT_PATH/*.json" > /dev/null; then
                    echo "Processing: $INPUT_PATH"
                    python3 "$SCRIPT_PATH" \
                      --input "$INPUT_PATH" \
                      --output "$OUTPUT_DIR" \
                      --llm "$LLM_BACKEND" \
                      --resume
                  else
                    echo "No JSON files found in: $INPUT_PATH"
                  fi
                done
              done
            done
          done
        done
      done
    done
  done
done

echo "=== Clustering completed ==="

