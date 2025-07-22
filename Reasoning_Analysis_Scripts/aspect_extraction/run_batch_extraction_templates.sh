#!/bin/bash
set -e

ROOT_DIR="../Results_Outputs/templates"
SCRIPT_PATH="reasoning_analysis/aspect_extraction/extraction_templates.py"
OUTPUT_BASE="../aspect_results"
LLM_BACKEND="openai"

EXCLUDED_MODELS=("GEMINI" "LLAMA" "LLAMA3-LOCAL")
ITERATIONS=("Iteration-1" "Iteration-2" "Iteration-3")

echo "Running Extraction (LLM-only) on group: templates (JUNIOR + SENIOR)"

for profile in JUNIOR SENIOR; do
  for dataset in Buse Dorn Scalabrino; do
    dataset_path="$ROOT_DIR/$profile/$dataset"
    [ -d "$dataset_path" ] || continue

    for language in $(ls "$dataset_path"); do
      for code_type in $(ls "$dataset_path/$language"); do
        for model in $(ls "$dataset_path/$language/$code_type"); do

          # Skip excluded models
          if [[ " ${EXCLUDED_MODELS[@]} " =~ " ${model} " ]]; then
            echo "Skipping excluded model: $model"
            continue
          fi

          for prompt in $(ls "$dataset_path/$language/$code_type/$model"); do
            for top_p in $(ls "$dataset_path/$language/$code_type/$model/$prompt"); do
              for temperature in $(ls "$dataset_path/$language/$code_type/$model/$prompt/$top_p"); do
                for iteration in "${ITERATIONS[@]}"; do
                  INPUT_PATH="$dataset_path/$language/$code_type/$model/$prompt/$top_p/$temperature/$iteration"

                  if [ -d "$INPUT_PATH" ] && compgen -G "$INPUT_PATH/*.json" > /dev/null; then
                    echo "Processing: $INPUT_PATH"
                    python3 "$SCRIPT_PATH" \
                      --input "$INPUT_PATH" \
                      --output "$OUTPUT_BASE" \
                      --llm "$LLM_BACKEND" \
                      --resume
                  else
                    echo "No valid JSON files in: $INPUT_PATH"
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

echo "Batch extraction completed."

