# From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators

Welcome to **CoReEval** – _Code Readability Evaluation Framework_, a comprehensive and reproducible benchmark introduced in our ICSE submission:

> **From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators**
> _(Anonymous authors – under review)_

This repository provides all artifacts necessary to **evaluate, reproduce and extend** our large-scale study on **code readability using LLMs**, comparing models' judgments to those of humans and existing tools.

---

## Datasets

We rely on **three publicly available datasets** from prior work on code readability:

- **Buse and Weimer (2009)**: Java snippets with human readability scores
  _[IEEE TSE]_ 
  `@article{buse2009learning, title={Learning a metric for code readability}, author={Buse, Raymond PL and Weimer, Westley R}, journal={IEEE Transactions on software engineering}, volume={36}, number={4}, pages={546--558}, year={2009}}`

- **Dorn et al. (2012)**: Multi-language code snippets (Java, Python, CUDA)
  _[MCS Thesis]_
  `@article{dorn2012general, title={A general software readability model}, author={Dorn, Jonathan}, journal={MCS Thesis}, volume={5}, pages={11--14}, year={2012}}`

- **Scalabrino et al. (2018)**: Java production and test code with extended readability features
  _[JSEP]_
  `@article{scalabrino2018comprehensive, title={A comprehensive model for code readability}, author={Scalabrino, Simone et al.}, journal={Journal of Software: Evolution and Process}, volume={30}, number={6}, pages={e1958}, year={2018}}`

All `.csv` and `.json` files are available under:

```
Datasets/
├── Buse_java_Code.csv / .json
├── Dorn_{java,python,cuda}_{Code,Test}.csv / .json
├── Scalabrino_java_{Code,Test}.csv / .json
```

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
├── Datasets/                   # Raw readability datasets used in all evaluations
├── Prompts_Used/               # All prompts used (readability, sentiment, aspect, clustering)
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
- 3 top-p × 3 temperature × 5 iterations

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
