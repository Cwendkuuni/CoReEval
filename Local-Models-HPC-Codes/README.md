# CoReEval – HPC Variant for Local Models

**From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators**

This folder provides a high-performance implementation of our readability evaluation pipeline using **open-source LLMs deployed locally on a computing cluster (HPC)** with SLURM scheduling.

---

## Datasets

We use the same human-annotated datasets as in the main project:

- **Buse and Weimer (2009)** 
  _Learning a Metric for Code Readability_ 
  ➤ Java code snippets with readability scores 
  _IEEE TSE_

- **Dorn (2012)** 
  _A General Software Readability Model_ 
  ➤ Code snippets in Java, Python, and CUDA 
  _MCS Thesis_

- **Scalabrino et al. (2018)** 
  _A Comprehensive Model for Code Readability_ 
  ➤ Java production and test code with extended features 
  _Journal of Software: Evolution and Process (JSEP)_

All `.csv` and `.json` versions are provided in [`datasets/`](./datasets/).

---

## Prompt System

Prompt templates are grouped as follows:

- `templates` → generic prompting
- `templates-2` → developer-guided prompting

Each contains prompts tailored for `junior` and `senior` personas.

---

## Supported Local Models

All models are integrated via Hugging Face `transformers` and run locally on multi-GPU nodes:

- `Deepseek LLM 7B Chat`
- `Falcon 3 7B Instruct`
- `Gemma 7B IT`
- `Mistral 7B Instruct (v0.3)`
- `Phi-3 Mini`
- `Qwen2.5 7B Instruct`

Each model is configured in [`llm_manager/`](./llm_manager) and selected via `llm_selector.py`.

---

## Cluster Usage (SLURM)

Batch runs are orchestrated through bash launchers under [`Launchers/`](./Launchers), specifically tailored for SLURM-based clusters.

### Launcher folders:

- `Generic-Prompts/launcher_<model>-local.sh` 
  → For standard prompts (`templates`)

- `Developper-Guided-Prompts/launcher_2_<model>-local.sh` 
  → For human-centric prompts (`templates-2`)

---

## Example: SLURM Job (Generic Prompt)

```bash
#!/bin/bash -l
#SBATCH --job-name=deepseek-local_t1
#SBATCH --output=Logs-Local/templates/deepseek-local_run_%j.out
#SBATCH --error=Logs-Local/templates/deepseek-local_run_%j.err
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=28
#SBATCH --gpus-per-task=4
#SBATCH --time=2-00:00:00

python3 main.py \
  --dataset Dorn \
  --language python \
  --code_type Code \
  --llm deepseek-local \
  --prompt cot \
  --experience junior \
  --temperature 0.5 \
  --top_p 0.75 \
  --iterations 3
```

Each launcher loops over all dataset files, decoder settings, prompts, personas, and iterations.
Completed outputs are skipped based on file presence in `Results_Outputs/`.

---

## Installation

Each script assumes a virtual environment is configured:

```bash
python3 -m venv ~/environments/llm_hpc_env
source ~/environments/llm_hpc_env/bin/activate
pip install -r requirements.txt
```

Make sure the `transformers` cache and model weights are locally available on the HPC node.

---

## Output Format

Each run produces structured `.json` files in:

```
Results_Outputs/templates[2]/{PROFILE}/{DATASET}/{LANGUAGE}/{CODE_TYPE}/{LLM}/{PROMPT}/{TOP_P}/{TEMP}/Iteration-{k}/snippet_id-xxx_output-it-k.json
```

Each file contains:

```json
{
  "score": "14",
  "reasoning": "...",
  "groundtruth_score": 2.7649,
  "normalized_score": 3.5,
  "likert_category": "neutral"
}
```

---

