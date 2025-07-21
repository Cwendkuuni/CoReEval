#!/bin/bash

set -e

ROOT_DIR="/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs/templates"
SCRIPT_PATH="clustering_local.py"
OUTPUT_BASE="clustering_results"
ITER_DIR="Iteration-1"
N_CLUSTERS=6

EXCLUDED_MODELS=("GEMINI" "LLAMA" "LLAMA3-LOCAL")

echo "🔎 Running Local Clustering on group: templates (JUNIOR + SENIOR)"

for profile in JUNIOR SENIOR; do
  for dataset in Buse Dorn Scalabrino; do
    dataset_path="$ROOT_DIR/$profile/$dataset"
    if [ ! -d "$dataset_path" ]; then
      continue
    fi

    for language in $(ls "$dataset_path"); do
      for code_type in $(ls "$dataset_path/$language"); do
        for model in $(ls "$dataset_path/$language/$code_type"); do

          # Skip excluded models
          if [[ " ${EXCLUDED_MODELS[@]} " =~ " ${model} " ]]; then
            echo "⏭️ Skipping excluded model: $model"
            continue
          fi

          for prompt in $(ls "$dataset_path/$language/$code_type/$model"); do
            for top_p in $(ls "$dataset_path/$language/$code_type/$model/$prompt"); do
              for temperature in $(ls "$dataset_path/$language/$code_type/$model/$prompt/$top_p"); do
                INPUT_PATH="$dataset_path/$language/$code_type/$model/$prompt/$top_p/$temperature/$ITER_DIR"

                if [ -d "$INPUT_PATH" ] && compgen -G "$INPUT_PATH/*.json" > /dev/null; then
                  echo "📊 Processing (CLUSTER-LOCAL): $INPUT_PATH"
                  python3 "$SCRIPT_PATH" \
                    --input "$INPUT_PATH" \
                    --output "$OUTPUT_BASE" \
                    --clusters "$N_CLUSTERS"
                else
                  echo "⚠️ No valid JSON files in: $INPUT_PATH"
                fi

              done
            done
          done
        done
      done
    done
  done
done

echo "✅ Local Clustering completed."

