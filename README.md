# CoReEval

Replication package for *From Scores to Semantics: Human-Aligned Code Readability Evaluation with Large Language Models*.

CoReEval compares readability scores from ten large language models (LLMs) with human ratings for 656 code snippets. It also examines how evaluation settings affect the scores and which readability criteria the models discuss in their written explanations.

**Start here** · [Study overview](#how-to-read-the-study-overview) · [Results by research question](#results-by-research-question) · [Repository guide](#repository-guide) · [Worked example](#trace-one-evaluation) · [Running the code](#running-the-code)

## How to read the study overview

![CoReEval study design. A snippet and a configured prompt produce a score and a written explanation. Scores are compared with human ratings and a Java baseline. Explanations are analyzed for sentiment, aspect mentions and recurring themes.](./approach_overview.png)

[Open the figure as a PDF](./approach_overview.pdf)

Read Figure 1 from left to right. The circles show which research questions (RQs) each step addresses.

1. **Start with a snippet on the left.** Each snippet in `Datasets/` has a reference score equal to the mean of its available human ratings. The benchmark includes Java, Python and CUDA functional code and Java unit tests. The lower path through the Scalabrino readability model provides a separate baseline for Java.
2. **Build the prompt in the center.** The templates in `Prompts_Used/` combine a junior or senior persona (RQ2.1) with a prompting strategy (RQ2.2). Generic prompts provide broad readability guidance. Developer-guided prompts also use the “Human-Centric Readability Criteria” input. Table 3 lists separate criteria for functional code and unit tests.
3. **Run an evaluator.** Select the decoding parameters (temperature and top-p, RQ2.3) and model (RQ2.4). The “LLM Response” step produces a numerical `score` and a written rationale in the `reasoning` field. Look in `Results_Outputs/` for the individual responses.
4. **Follow the score downward.** The analysis converts each raw 0–20 score to the 1–5 scale using `1 + score / 5` and averages valid repetitions within each configuration. RQ1.1 compares score distributions, error and bias against the human reference. RQ1.2 examines correlations with human ratings.
5. **Follow the rationale to the right.** GPT-4o and RoBERTa-TweetEval classify sentiment (RQ1.3). RQ1.4 examines aspect mentions and recurring themes. A single rationale can mention several aspects. For the theme analysis, GPT-4o assigns a short semantic label to each rationale. The analysis then embeds the distinct labels with `all-MiniLM-L6-v2` and groups them using agglomerative clustering.

The purple circles mark **RQ3**. They connect developer guidance to score alignment (RQ3.1), dispersion across configurations (RQ3.2) and criterion mentions (RQ3.3). The bottom arrow marks **RQ4**, which brings the findings together to examine adaptability and personalization.

## Results by research question

To inspect saved results without running a model, start in [Results/](./Results/). The table below maps the result directories to the corresponding sections, tables and figures in the paper.

Table 7 in Section 4.1 reports the percentage of experimental conditions with at least one valid score and the distribution of valid repetitions among those conditions. This overview covers both prompt families and both personas. RQ1.1–RQ1.4 use generic prompts.

| Research question | What to look for | Paper |
| --- | --- | --- |
| [RQ1.1–RQ1.2](./Results/RQ1/) | Score distributions, error, signed bias, and Pearson and Spearman correlations under generic prompting. The Java analyses include the Scalabrino baseline. | Section 4.1, Tables 8–12, Figures 2–5 |
| [RQ1.3–RQ1.4](./Results/RQ1/) | Sentiment, explicit mentions of readability aspects and clusters of recurring themes. | Section 4.1, Tables 13–14, Figures 6–7 |
| [RQ2.1–RQ2.4](./Results/RQ2/) | Persona (RQ2.1), strategy (RQ2.2), decoding and repeatability within a fixed configuration (RQ2.3), and model choice (RQ2.4). | Section 4.2, Tables 15–17 |
| [RQ3.1–RQ3.3](./Results/RQ3/) | Compare prompt families on alignment with human scores (RQ3.1), dispersion across matched configurations (RQ3.2) and criterion mentions (RQ3.3). | Section 4.3, Tables 18–21 |
| RQ4 | Synthesis of RQ1–RQ3. This step uses the preceding analyses and requires no separate inference run. | Section 4.4 |

## Repository guide

**`Results_Outputs/` stores individual evaluation outputs. `Results/` contains summaries and plots.** The analysis scripts connect the two.

| Directory | Contents and purpose |
| --- | --- |
| [Datasets/](./Datasets/) | CSV and JSON files pairing snippets with human rating summaries. Use `snippet_id` together with the dataset, language and code type to identify a snippet. |
| [Prompts_Used/](./Prompts_Used/) | `Code-Readability/` contains the evaluation templates. `Aspect-Detection/`, `Sentiment-Analysis/` and `Clustering/` contain prompts for analyzing the generated explanations. |
| [API-Models-Codes/](./API-Models-Codes/) | Entry point and launchers for evaluations through model provider APIs. |
| [Local-Models-Codes/](./Local-Models-Codes/) | Code for loading model weights and running inference on a local machine. |
| [Local-Models-HPC-Codes/](./Local-Models-HPC-Codes/) | Inference scripts and launchers adapted for a high-performance computing cluster. |
| [Results_Outputs/](./Results_Outputs/) | Individual responses grouped by prompt family and run settings. `scalabrino_direct/` holds the Java baseline outputs. |
| [Reasoning_Analysis_Scripts/](./Reasoning_Analysis_Scripts/) | `score_extraction/` reads numerical results. `aspect_extraction/` identifies mentions in rationales. `aggregators/` and `stats/` combine records and compute summaries. |
| [Results/](./Results/) | Saved tables, data summaries and figures grouped under `RQ1/`, `RQ2/` and `RQ3/`. |

## Trace one evaluation

Consider snippet `19` in [Buse_java_Code.csv](./Datasets/Buse_java_Code.csv). Its `code_snippet` field contains the input and `mean_score` contains the human reference. To follow the same example through the figure, use the generic prompt for a junior evaluator, Java functional code and chain-of-thought prompting.

The two prompt families use different names in the prompt and output directories. Both template folders contain `junior/` and `senior/` subfolders.

| Prompt family | Under `Prompts_Used/Code-Readability/` | Under `Results_Outputs/` |
| --- | --- | --- |
| Generic | [Generic-Prompts/](./Prompts_Used/Code-Readability/Generic-Prompts/) | `templates/` |
| Developer-guided | [Developper-Guided-Prompts/](./Prompts_Used/Code-Readability/Developper-Guided-Prompts/) | `templates-2/` |

The [archived response](./Results_Outputs/templates/JUNIOR/Buse/java/code/CLAUDE/COT/0.5/0.1/Iteration-1/snippet_id-19_output-it-1.json) shows how the run settings appear in the file path.

```text
Results_Outputs/templates/JUNIOR/Buse/java/code/CLAUDE/COT/0.5/0.1/Iteration-1/snippet_id-19_output-it-1.json
```

Read `0.5/0.1` as **top-p followed by temperature**. `Iteration-1` identifies the first repetition. For RQ1.1–RQ1.2, the score extraction script reads `normalized_score` and `groundtruth_score` on the same 1–5 scale. For RQ1.3–RQ1.4, the input is the written rationale.

This example belongs to the Java functional code subset. In Figures 4 and 5 of the paper, follow the “Claude” row to the “Java” column. The two cells report Pearson and Spearman correlations, respectively, across Java snippets after aggregation.

For RQ3.2, the [developer-guided response](./Results_Outputs/templates-2/JUNIOR/Buse/java/code/CLAUDE/COT/0.5/0.1/Iteration-1/snippet_id-19_output-it-1.json) under `templates-2/` uses the same snippet, persona, model, strategy and decoding settings. Average valid repetitions within each configuration. Then compare the dispersion of these averages across matched configurations for each prompt family.

### Check the inputs without running inference

Run this check from the repository root with Python 3. It uses only the standard library. It counts the CSV rows once because the JSON files represent the same inputs.

```bash
python3 - <<'PY'
import csv
from pathlib import Path

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

data = Path("Datasets")
files = sorted(data.glob("*_*_Code.csv")) + sorted(data.glob("*_*_Test.csv"))
print("Snippets", sum(len(read_rows(path)) for path in files))
rows = read_rows(data / "Buse_java_Code.csv")
sample = next(row for row in rows if row["snippet_id"] == "19")
print("Buse 19 mean", round(float(sample["mean_score"]), 4))
PY
```

The total matches Table 6. The second line comes from the example row in the CSV.

```text
Snippets 656
Buse 19 mean 3.5537
```

## Running the code

### Study inputs and archived evaluations

The retained inputs come from Buse and Weimer (100 snippets), Dorn (356) and Scalabrino et al. (200). The **Scalabrino dataset** supplies human-rated Java snippets. The **Scalabrino model** provides a separate automated score for the Java comparison.

The [CoReEval dataset on Zenodo](https://doi.org/10.5281/zenodo.17194685) provides a versioned export in CSV, JSON and split Excel formats. See the record for its field definitions and iteration coverage. The paper describes the study protocol in Sections 3.5–3.8.

### Evaluation settings

Each experimental condition fixes the snippet, model, prompt family, prompting strategy, persona, temperature and top-p.

| Setting | Values used in the paper |
| --- | --- |
| Evaluators | Four API-based and six locally deployed models (Table 1) |
| Code contexts | Java functional code, Java unit tests, Python functional code, CUDA functional code |
| Prompt design | Two families × two personas × four strategies × four code contexts = 64 prompt configurations |
| Strategies | Zero-shot (ZSL), few-shot (FSL), chain-of-thought (CoT), tree-of-thought (ToT) |
| Decoding | Temperature {0.1, 0.5, 1.0} and top-p {0.5, 0.75, 1.0}, giving nine combinations |
| Repetitions | The study targeted five runs per condition. Score comparisons average the available valid scores within each condition. RQ2.3 requires at least two valid scores to assess repeatability. |

### Setup and API example

Start at the repository root. Use [requirements.txt](./requirements.txt) for the shared dependencies and check the selected execution directory for model-specific requirements.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For API inference, configure the provider credentials for the selected model and check the input and output paths in the launcher. The following example submits a new evaluation and may incur API charges. Inspecting the saved outputs requires no API calls.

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

For batch evaluations, select the launcher for the desired prompt family under `Launchers/Generic-Prompts/` or `Launchers/Developper-Guided-Prompts/`. For local or cluster inference, use the corresponding directory in the [repository guide](#repository-guide).

## Citation

> **From Scores to Semantics: Human-Aligned Code Readability Evaluation with Large Language Models**


---

Feel free to open an issue if you encounter any problem or wish to contribute.
