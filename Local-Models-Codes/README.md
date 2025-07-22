# CoReEval – Local Models Variant

**From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators**

This folder provides the implementation of our readability evaluation pipeline using **open-source LLMs running locally**.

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

All `.csv` and `.json` versions are available in [`datasets/`](./datasets/).

---

## Prompt System

Prompt templates are organized into two groups:

- `templates`: generic prompting
- `templates-2`: developer-guided prompting

Each group has subfolders for `junior` and `senior` personas.


---

## Supported Local Models

All local models are integrated via Hugging Face using `transformers`:

- `Deepseek LLM 7B Chat`
- `Falcon 3 7B Instruct`
- `Gemma 7B IT`
- `Mistral 7B Instruct (v0.3)`
- `Phi-3 Mini `
- `Qwen2.5 7B Instruct`

Each model wrapper is defined in [`llm_manager/`](./llm_manager) and selected dynamically through `llm_selector.py`.

---

## Evaluation Pipeline

Main script: [`main.py`](./main.py)

Basic usage:

```bash
python3 main.py \\
  --dataset Dorn \\
  --language python \\
  --code_type Code \\
  --llm mistral-local \\
  --prompt cot \\
  --experience junior \\
  --temperature 0.5 \\
  --top_p 0.75 \\
  --iterations 3
```

- Loads code snippets from datasets/

- Applies prompting templates dynamically

- Sends requests to the selected local LLM

- Stores structured results in Results_Outputs/


---

## Launchers

Batch execution is handled by:

- `Launchers/Generic-Prompts/launcher_<llm>_local_pc.py`
  → for prompts from `templates/`

- `Launchers/Developper-Guided-Prompts/launcher_<llm>_2_local_pc.py`
  → for prompts from `templates-2/`

Each launcher executes the main script with different parameters and checks for existing outputs.

---

## Main Script

The core execution logic is in [`main.py`](./main.py), which handles:

- Dataset loading
- Prompt template selection
- LLM query execution
- Output storage

---

## Installation

```bash
pip install -r requirements.txt
```

Ensure you have a compatible GPU environment and have downloaded the Hugging Face model weights locally.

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
