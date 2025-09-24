# From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators

Welcome to **CoReEval** – _Code Readability Evaluation Framework_, a comprehensive and reproducible benchmark introduced in our ICSE submission:

> **From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators**
> _(Anonymous authors – under review)_

This repository provides all artifacts necessary to **evaluate, reproduce and extend** our large-scale study on **code readability using LLMs**, comparing models' judgments to those of humans and existing models.

---

## Datasets

We rely on **three publicly available datasets** from prior work on code readability:

- **Buse and Weimer (2009)**
Learning a Metric for Code Readability, 
➤ Java snippets rated by human annotators.
IEEE Transactions on Software Engineering, vol. 36(4), pp. 546–558.


- **Dorn (2012)**
A General Software Readability Model, 
➤ Multi-language code snippets (Java, Python, CUDA) with human ratings.
MCS Thesis, University of Virginia.

- **Scalabrino et al. (2018)**
A Comprehensive Model for Code Readability, 
➤ Java production and test code with extended readability features.
Journal of Software: Evolution and Process, vol. 30(6), e1958.


All `.csv` and `.json` files are available under:

```
Datasets/
├── Buse_java_Code.csv / .json
├── Dorn_{java,python,cuda}_{Code,Test}.csv / .json
├── Scalabrino_java_{Code,Test}.csv / .json
```

---
## Download the Full CoReEval Dataset (Zenodo)

The full, structured dataset used in our study is publicly available on Zenodo:

**https://doi.org/10.5281/zenodo.17194685**

This dataset includes over **1.4 million readability judgments** from:
- Large Language Models (LLMs)
- Human annotators
- The deep learning model by Scalabrino et al.

It is available in three formats for ease of use:
- `readability_results.csv` (≈789MB)
- `readability_results.json` (≈1.4GB)
- `readability_results_part[1–9].xlsx` (Excel split into 9 files)

Each row contains structured metadata (model, prompt, decoding parameters, snippet ID, human score, LLM score, reasoning, etc.), enabling direct reuse, analysis, and extension.

You can use this dataset to:
- Benchmark new LLMs on readability tasks
- Train or fine-tune models aligned with human readability judgments
- Reproduce or extend our experimental setup

---

## Project Overview

We explore how Large Language Models (LLMs) assess code readability across three languages (Java, Python, CUDA) and two code types (test and production). Our study compares:
- **LLMs' self-assigned scores**
- **Human annotations**
- **An automated readability model (Scalabrino et al.)**

We further analyze **reasoning patterns**, **sentiment**, and **semantic clusters** to better understand how LLMs judge code.

<p align="center">
  <img src="approach_overview.png" alt="Approach Overview" width="700"/>
</p>

---

## Repository Structure

```
CoReEval/
├── API-Models-Codes/           # Inference with Claude, GPT-4o, Mistral, Deepseek (via API)
├── Local-Models-Codes/         # Inference with HuggingFace models locally (PC)
├── Local-Models-HPC-Codes/     # Same as above, adapted for HPC clusters
├── Datasets/                   # Clean readability datasets used in all evaluations (Snippet + Human evaluation)
├── Prompts_Used/               # All prompts used (code readability evaluation, sentiment, aspect, clustering)
├── Reasoning_Analysis_Scripts/ # Scripts for analysis: RQ1–RQ3
├── Results/                    # CSV and figures used in the paper (RQ1, RQ2, RQ3)
├── Results_Outputs/            # Raw outputs of LLMs (organized by prompt group, model, etc.)
├── approach_overview.pdf/png   # Paper illustration of our pipeline
├── README.md                   # (this file)
├── requirements.txt            # Global dependencies (additional per variant)
```

---

## Available Variants

Each code variant is self-contained, with its own `main.py`, launcher scripts, and environment file.

| Directory                  | Models Supported                                           | Execution     |
|---------------------------|------------------------------------------------------------|----------------|
| `API-Models-Codes/`       | GPT-4o, Claude, Gemini, Deepseek, Mistral (via API)        | Standard PC    |
| `Local-Models-Codes/`     | Deepseek, Falcon, Gemma, Mistral, Phi, Qwen (HuggingFace) | Standard PC    |
| `Local-Models-HPC-Codes/` | Same as above                                              | HPC Cluster    |

Each variant supports:
- 2 developer profiles (junior, senior)
- 4 prompting strategies (ZSL, FSL, CoT, ToT)
- 3 languages × 2 code types
- 3 top-p × 3 temperature × 3 iterations

---

## Installation

```bash
# Create and activate a virtual environment (optional)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Each subdirectory also includes its own `requirements.txt` file with specific dependencies.

---

## Quick Start (API models)

```bash
cd API-Models-Codes
python main.py \
  --dataset Dorn \
  --language java \
  --code_type code \
  --llm gpt-4o \
  --prompt cot \
  --experience senior \
  --temperature 0.5 \
  --top_p 0.75
```

Batch launchers are available under:
- `Launchers/Generic-Prompts/`
- `Launchers/Developper-Guided-Prompts/`

---

## Results and Reproducibility

- All evaluation results (LLM, human, Scalabrino) are stored under `Results_Outputs/`
- Aggregated metrics and visualizations are in `Results/`
- Detailed reasoning analyses are in `Reasoning_Analysis_Scripts/`

---

## 📄 Citation

> **From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators**
> _Anonymous authors (ICSE submission 2025)_

---

Feel free to open an issue if you encounter any problem or wish to contribute.
