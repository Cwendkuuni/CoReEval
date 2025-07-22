# CoReEval – LLM-based Code Readability Evaluation

**From Metrics to Models: Large Language Models as Human-Aligned Code Readability Evaluators**

---

## Datasets

This evaluation framework relies on three human-annotated datasets:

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

Prompt templates are organized into two categories in [`prompt_manager/`](./prompt_manager):

- `templates`: generic LLM prompting (`zsl`, `fsl`, `cot`, `tot`)
- `templates-2`: developer-guided prompting per user profile

Each contains subfolders for `junior` and `senior` experiences.
Prompts are dynamically loaded via `prompt_loader.py`.

---

## Supported API Models

The following API-accessible LLMs are supported:

- `GPT-4o` (OpenAI)
- `claude 3 Sonnet` (Anthropic)
- `Mistral Large (v2407)` (Google)
- `Deepseek Chat` (DeepSeek)


Each model has a dedicated wrapper in [`llm_manager/`](./llm_manager), and all routing is handled via `llm_selector.py`.

---

## Evaluation Pipeline

Main script: [`main.py`](./main.py)

Basic usage:

```bash
python3 main.py \
  --dataset Dorn \
  --language python \
  --code_type Code \
  --llm gpt-4o \
  --prompt cot \
  --experience junior \
  --temperature 0.5 \
  --top_p 0.75 \
  --iterations 3
```

- Loads code snippets from `datasets/`
- Applies prompting templates dynamically
- Sends requests to the selected LLM
- Stores structured results in `Results_Outputs/`

---

## Launchers

Automated runs are managed via:

- `Launchers/Generic-Prompts/launcher_<llm>.py`
  → For prompts from `templates/`

- `Launchers/Developper-Guided-Prompts/launcher_<llm>_2.py`
  → For developer-guided prompts (`templates-2/`)

Each launcher handles multiple combinations and prevents recomputation if output already exists.

---

## Main Script

The core execution logic is in [`main.py`](./main.py), which handles:

- Dataset loading
- Prompt template selection
- LLM query execution
- Output storage

---

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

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
